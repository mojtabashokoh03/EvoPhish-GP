import os
import sys
import json
import random
import logging
import warnings
import operator
import numpy as np
import pandas as pd
import warnings
import sys
from dataset_loader import load_and_prepare_dataset
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from deap import base, creator, tools, gp
import operator, random, logging
from datetime import datetime
from scipy.stats import wilcoxon, ttest_rel

# =========================================================
# CONFIG
# =========================================================
DATASET_NAME = "PWD2021"
DATASET_PATH = "PWD2021.csv"
TARGET_COLUMN = "isphish"

POP_SIZE = 120
GENERATIONS = 80
MAX_TREE_HEIGHT = 10

# Seed list for statistical validation
SEEDS = [42, 123, 456, 789, 1011, 2022, 3033, 4044, 5055, 6066]
N_SEEDS = len(SEEDS)

if len(sys.argv) > 1:
    # optional: custom seed list from CLI
    SEEDS = [int(s) for s in sys.argv[1].split(",")]
    N_SEEDS = len(SEEDS)
if len(sys.argv) > 2:
    GENERATIONS = int(sys.argv[2])

METRICS = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'MCC']

# =========================================================
# LOGGING (global file)
# =========================================================
now = datetime.now()
logfile = f"GP_MultiSeed_{N_SEEDS}seeds_gen{GENERATIONS}_{now.strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(filename=logfile, level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

def print_log(msg):
    print(msg)
    logger.info(msg)


# =========================================================
# GP PRIMITIVES (global, stateless)
# =========================================================
def protected_div(x, y):
    return np.divide(x, y, out=np.ones_like(x), where=np.abs(y) > 1e-6)

def protected_sqrt(x):
    return np.sqrt(np.maximum(x, 0))

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -10, 10)))

def safe_log(x):
    return np.log(np.abs(x) + 1e-6)

def custom_aggregate(x, y):
    return (x + y + np.abs(x - y)) / 2


def create_meta_features(meta):
    features = [meta]
    pairwise = [meta[:, i] * meta[:, j]
                for i in range(meta.shape[1])
                for j in range(i + 1, meta.shape[1])]
    features.append(np.column_stack(pairwise))

    weighted_avg = (0.30 * meta[:, 0] + 0.20 * meta[:, 1]
                    + 0.20 * meta[:, 2] + 0.30 * meta[:, 3])
    stats = np.column_stack([
        weighted_avg,
        np.max(meta, axis=1),
        np.min(meta, axis=1),
        np.median(meta, axis=1),
        np.std(meta, axis=1),
    ])
    features.append(stats)
    return np.column_stack(features)


# =========================================================
# SINGLE EXPERIMENT (one seed)
# =========================================================
def run_experiment(RANDOM_STATE):
    print_log("\n" + "=" * 80)
    print_log(f"RUNNING EXPERIMENT WITH SEED = {RANDOM_STATE}")
    print_log("=" * 80)
    print_log("\nLoading dataset...")
    X, y, feature_names = load_and_prepare_dataset(
        dataset_name=DATASET_NAME,
        file_path=DATASET_PATH if os.path.exists(DATASET_PATH) else None,
        target_column=TARGET_COLUMN
    )


    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=RANDOM_STATE)

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)

    # ---------- Base models ----------
    base_models = {
        'rf': RandomForestClassifier(
            n_estimators=400, max_depth=18, min_samples_split=5,
            min_samples_leaf=2, class_weight='balanced_subsample',
            random_state=RANDOM_STATE, n_jobs=-1),
        'dt': DecisionTreeClassifier(
            max_depth=12, min_samples_split=5, min_samples_leaf=2,
            class_weight='balanced', random_state=RANDOM_STATE),
        'gb': GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.04, max_depth=5,
            subsample=0.8, random_state=RANDOM_STATE),
        'xgb': XGBClassifier(
            n_estimators=500, learning_rate=0.02, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
            random_state=RANDOM_STATE, use_label_encoder=False, verbosity=0),
    }

    # ---------- OOF stacking ----------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_meta = np.zeros((len(X_train_scaled), len(base_models)))
    val_meta   = np.zeros((len(X_val_scaled),   len(base_models)))
    test_meta  = np.zeros((len(X_test_scaled),  len(base_models)))

    for mi, (name, model) in enumerate(base_models.items()):
        val_fold_preds, test_fold_preds = [], []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_scaled, y_train)):
            model.fit(X_train_scaled[tr_idx], y_train.iloc[tr_idx])
            train_meta[va_idx, mi] = model.predict_proba(X_train_scaled[va_idx])[:, 1]
            val_fold_preds.append(model.predict_proba(X_val_scaled)[:, 1])
            test_fold_preds.append(model.predict_proba(X_test_scaled)[:, 1])
        val_meta[:, mi]  = np.mean(val_fold_preds,  axis=0)
        test_meta[:, mi] = np.mean(test_fold_preds, axis=0)

    # ---------- Meta features + weighting ----------
    train_meta = create_meta_features(train_meta)
    val_meta   = create_meta_features(val_meta)
    test_meta  = create_meta_features(test_meta)

    corrs = [abs(np.corrcoef(train_meta[:, i], y_train)[0, 1])
             if not np.isnan(np.corrcoef(train_meta[:, i], y_train)[0, 1]) else 0
             for i in range(train_meta.shape[1])]
    weights = np.array(corrs)
    weights = weights / (weights.sum() + 1e-8)
    train_meta *= weights
    val_meta   *= weights
    test_meta  *= weights

    # ---------- GP setup (fresh per seed to avoid state leakage) ----------
    if 'FitnessMax' not in creator.__dict__:
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if 'Individual' not in creator.__dict__:
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    pset = gp.PrimitiveSet("MAIN", train_meta.shape[1])
    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(protected_div, 2)
    pset.addPrimitive(np.maximum, 2)
    pset.addPrimitive(np.minimum, 2)
    #pset.addPrimitive(custom_aggregate, 2)
    pset.addPrimitive(sigmoid, 1)
    pset.addPrimitive(protected_sqrt, 1)
    pset.addPrimitive(safe_log, 1)
    pset.addPrimitive(np.abs, 1)
    pset.addEphemeralConstant("rand101", lambda: random.uniform(-1, 1))
    for i in range(train_meta.shape[1]):
        pset.renameArguments(**{f'ARG{i}': f'M{i}'})

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=4)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)


    def evaluate_individual(individual, toolbox, train_meta, val_meta, y_train, y_val):
      try:
        func = toolbox.compile(expr=individual)
        
        train_outputs = np.array([func(*row) for row in train_meta])
        val_outputs = np.array([func(*row) for row in val_meta])
        
        train_outputs = np.clip(train_outputs, -10, 10)
        val_outputs = np.clip(val_outputs, -10, 10)
        
        # Threshold search on validation only
        thresholds = np.linspace(-2, 2, 120)
        best_f1 = 0
        best_mcc = 0
        
        for t in thresholds:
            preds = (val_outputs > t).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            mcc = matthews_corrcoef(y_val, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_mcc = mcc
        
        auc = roc_auc_score(y_val, val_outputs)
        
        # Complexity penalty (Reviewer Comment #2 - formula documented)
        tree_size = len(individual)
        tree_height = individual.height
        complexity_penalty = max(0, tree_size - 45) * 0.001 + max(0, tree_height - 8) * 0.003
        
        # Diversity bonus
        output_std = np.std(val_outputs)
        diversity_bonus = min(0.02, output_std * 0.01)
        
        # Final fitness
        fitness = (0.45 * best_f1 + 0.30 * auc + 0.20 * best_mcc + 
                   diversity_bonus - complexity_penalty)
        
        if np.isnan(fitness):
            return (0.0,)
        return (fitness,)
      except:
        return (0.0,)

    def evaluate(ind):
        return evaluate_individual(ind, toolbox, train_meta, val_meta, y_train, y_val)
    toolbox.register("evaluate",  evaluate)
    toolbox.register("select", tools.selTournament, tournsize=5)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=MAX_TREE_HEIGHT))
    toolbox.decorate("mutate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=MAX_TREE_HEIGHT))

    # ---------- Evolve ----------
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    population = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(5)

    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)

    for gen in range(GENERATIONS):
        offspring = list(map(toolbox.clone, toolbox.select(population, len(population))))
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.75:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        for m in offspring:
            if random.random() < 0.25:
                toolbox.mutate(m)
                del m.fitness.values
        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)
        population[:] = offspring
        hof.update(population)

        if (gen + 1) % 10 == 0:
            fits = [ind.fitness.values[0] for ind in population]
            print_log(f"  [seed={RANDOM_STATE}] Gen {gen+1} | "
                      f"Avg={np.mean(fits):.4f} | Max={np.max(fits):.4f}")

    best_individual = hof[0]
    best_function = toolbox.compile(expr=best_individual)
    print_log(f"  [seed={RANDOM_STATE}] Best GP fitness: "
              f"{best_individual.fitness.values[0]:.4f}, "
              f"size={len(best_individual)}, height={best_individual.height}")

    # ---------- Threshold on validation ----------
    val_out = np.clip(np.array([best_function(*row) for row in val_meta]), -10, 10)
    best_thr, best_f1_val = 0.0, 0.0
    for t in np.linspace(-2, 2, 200):
        f1 = f1_score(y_val, (val_out > t).astype(int), zero_division=0)
        if f1 > best_f1_val:
            best_f1_val, best_thr = f1, t

    # ---------- Retrain base models on train+val ----------
    X_final = np.vstack([X_train_scaled, X_val_scaled])
    y_final = pd.concat([y_train, y_val])

    result = {}
    for name, model in base_models.items():
        model.fit(X_final, y_final)
        preds = model.predict(X_test_scaled)
        proba = model.predict_proba(X_test_scaled)[:, 1]
        result[name] = {
            'Accuracy':  accuracy_score(y_test, preds),
            'Precision': precision_score(y_test, preds),
            'Recall':    recall_score(y_test, preds),
            'F1':        f1_score(y_test, preds),
            'AUC':       roc_auc_score(y_test, proba),
            'MCC':       matthews_corrcoef(y_test, preds),
        }

    # ---------- GP ensemble on test ----------
    final_test_meta = np.zeros((len(X_test_scaled), len(base_models)))
    for mi, (name, model) in enumerate(base_models.items()):
        final_test_meta[:, mi] = model.predict_proba(X_test_scaled)[:, 1]
    final_test_meta = create_meta_features(final_test_meta) * weights

    test_out = np.clip(np.array([best_function(*row) for row in final_test_meta]), -10, 10)
    gp_preds = (test_out > best_thr).astype(int)

    result['GP-Ensemble-Ours'] = {
        'Accuracy':  accuracy_score(y_test, gp_preds),
        'Precision': precision_score(y_test, gp_preds),
        'Recall':    recall_score(y_test, gp_preds),
        'F1':        f1_score(y_test, gp_preds),
        'AUC':       roc_auc_score(y_test, test_out),
        'MCC':       matthews_corrcoef(y_test, gp_preds),
    }

    print_log(f"  [seed={RANDOM_STATE}] GP F1: {result['GP-Ensemble-Ours']['F1']:.4f}")
    return result


# =========================================================
# STATISTICAL ANALYSIS (p-value across seeds)
# =========================================================
def statistical_analysis(all_results, our_key='GP-Ensemble-Ours'):
    """
    all_results: list of dicts, one per seed, each containing per-model metrics.
    Produces mean +- std per model, and p-values of GP vs each baseline
    using paired Wilcoxon signed-rank test (robust, non-parametric) and
    paired t-test for reference.
    """
    models = list(all_results[0].keys())
    metrics = METRICS

    # ----- mean +- std table -----
    rows = []
    for m in models:
        row = {'Model': m}
        for met in metrics:
            vals = np.array([r[m][met] for r in all_results])
            row[f'{met}_mean'] = vals.mean()
            row[f'{met}_std']  = vals.std(ddof=1)
        rows.append(row)
    summary = pd.DataFrame(rows).set_index('Model')

    # ----- p-values -----
    p_rows = []
    for baseline in models:
        if baseline == our_key:
            continue
        row = {'Baseline': baseline}
        for met in metrics:
            gp = np.array([r[our_key][met] for r in all_results])
            bl = np.array([r[baseline][met] for r in all_results])
            diff = gp - bl

            # skip if identical (degenerate)
            if np.all(diff == 0):
                p_wil, p_tt = 1.0, 1.0
            else:
                try:
                    _, p_wil = wilcoxon(gp, bl, alternative='two-sided')
                except ValueError:
                    p_wil = 1.0
                try:
                    _, p_tt = ttest_rel(gp, bl)
                except Exception:
                    p_tt = 1.0
            row[f'{met}_p_wilcoxon'] = p_wil
            row[f'{met}_p_ttest']    = p_tt
            row[f'{met}_mean_diff']  = diff.mean()
        p_rows.append(row)
    pvalues = pd.DataFrame(p_rows).set_index('Baseline')

    return summary, pvalues


# =========================================================
# MAIN
# =========================================================
def main():
    print_log("=" * 80)
    print_log(f"MULTI-SEED GP ENSEMBLE - {N_SEEDS} SEEDS, {GENERATIONS} GENERATIONS")
    print_log(f"Seeds: {SEEDS}")
    print_log("=" * 80)

    all_results = []
    for seed in SEEDS:
        all_results.append(run_experiment(seed))

    # Persist raw per-seed results
    raw_rows = []
    for seed, res in zip(SEEDS, all_results):
        for model, mets in res.items():
            row = {'seed': seed, 'model': model}
            row.update(mets)
            raw_rows.append(row)
    raw_df = pd.DataFrame(raw_rows)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    raw_df.to_csv(f"raw_multiseed_results_{timestamp}.csv", index=False)

    # Stats
    summary, pvalues = statistical_analysis(all_results)

    print_log("\n" + "=" * 80)
    print_log("PER-MODEL SUMMARY (mean +- std across seeds)")
    print_log("=" * 80)
    for m in summary.index:
        line = f"{m:22s} | "
        for met in METRICS:
            line += f"{met}: {summary.loc[m, met+'_mean']:.4f} +- "
            line += f"{summary.loc[m, met+'_std']:.4f} | "
        print_log(line)

    print_log("\n" + "=" * 80)
    print_log("PAIRED TESTS: GP-Ensemble-Ours vs each baseline")
    print_log("(Wilcoxon signed-rank test, two-sided)")
    print_log("=" * 80)
    for baseline in pvalues.index:
        line = f"vs {baseline:22s} | "
        for met in METRICS:
            p = pvalues.loc[baseline, met+'_p_wilcoxon']
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            line += f"{met}: p={p:.3e} ({sig}) | "
        print_log(line)

    print_log("\n" + "=" * 80)
    print_log("PAIRED TESTS: GP-Ensemble-Ours vs each baseline (paired t-test)")
    print_log("=" * 80)
    for baseline in pvalues.index:
        line = f"vs {baseline:22s} | "
        for met in METRICS:
            p = pvalues.loc[baseline, met+'_p_ttest']
            line += f"{met}: p={p:.3e} | "
        print_log(line)

    # Save summary & p-values
    summary.to_csv(f"summary_multiseed_{timestamp}.csv")
    pvalues.to_csv(f"pvalues_multiseed_{timestamp}.csv")

    print_log("\nSaved: raw results, summary, p-values.")
    print_log("=" * 80)


if __name__ == "__main__":
    main()

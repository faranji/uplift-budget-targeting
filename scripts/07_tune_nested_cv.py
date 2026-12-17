"""
Step 07: Tune every uplift method and compare them with nested cross-validation (thesis Section 2.6).

WHY NESTED CROSS-VALIDATION
  Every method has settings (for example the number of trees). If we pick the best settings and then
  report the score they reached on the same customers, the score is too optimistic: the settings
  were chosen BECAUSE they looked good there. Nested cross-validation avoids this with two loops:
    OUTER loop  (5 folds)  Each fold is held out once as the "outer validation" customers.
    INNER loop  (3 folds)  Inside the remaining customers, Optuna tries many settings and keeps the
                           ones with the highest Qini coefficient on the inner validation customers.
  The best settings are then used to fit the method on all the remaining customers and the method is
  scored once on the outer validation customers, which played no role in choosing the settings.
  The outer scores are the honest performance of "method + tuning". Only TRAINING customers are
  used; the test customers are not touched.

WHAT IT PRODUCES
  reports/tables/nested_cv_results.csv       one row per (repeat, outer fold, method) with the scores
                                             and the chosen settings (saved after every method, so a
                                             stopped run continues where it ended when started again)
  reports/figures/qini_tuned.png             Qini curves of the tuned methods (not produced in a quick run)
  printed: comparison table, tuned minus untuned (step 06) fold by fold, typical settings

HOW TO RUN (from the repository root, after step 06):
    pip install optuna                       (already in requirements.txt)
    python scripts/07_tune_nested_cv.py quick      a few minutes, 3 settings per method: only to check that it runs
    python scripts/07_tune_nested_cv.py            the real run: one to two hours, you can leave it
  Change N_REPEATS to 2 or 3 at the top to repeat the whole procedure with new folds (slower).
"""

import json
import os
import sys
import time

import matplotlib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import uplift_methods
from uplift_utils import GRID, SEED, cv_folds, load_training_data, qini_coefficient, qini_on_grid, uplift_at

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
N_REPEATS = 1                      # how many times the whole procedure is repeated with new folds
INNER_FOLDS = 3
N_TRIALS = {"linear": 20, "boosting": 12, "forest": 6}  # settings tried per method and outer fold
if QUICK:
    N_TRIALS = {"linear": 3, "boosting": 3, "forest": 2}
RESULTS_FILE = "reports/tables/nested_cv_results_quick.csv" if QUICK else "reports/tables/nested_cv_results.csv"
UNTUNED_FILE = "reports/tables/qini_cv_results.csv"  # written by step 06
FIGURE_FILE = "reports/figures/qini_tuned.png"

optuna.logging.set_verbosity(optuna.logging.WARNING)
train, feature_columns, log_positions = load_training_data()
x_all = train[feature_columns].to_numpy(dtype=float)
y_all = train["target"].to_numpy()
t_all = train["treatment_flg"].to_numpy()
methods = uplift_methods.ALL_METHODS
print(f"Training customers: {len(train):,}   methods: {len(methods)}   repeats: {N_REPEATS}   quick run: {QUICK}")
if uplift_methods.UpliftRandomForestClassifier is None:
    print(f"uplift_forest is skipped: causalml could not be imported ({type(uplift_methods.CAUSALML_ERROR).__name__}: {uplift_methods.CAUSALML_ERROR}).")


def tune(name, x_fit, y_fit, t_fit, seed):
    """Inner loop: let Optuna try settings and return the best ones and their inner Qini coefficient."""
    inner = list(StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
                 .split(x_fit, t_fit * 2 + y_fit))

    def objective(trial):
        settings = uplift_methods.suggest(trial, name)
        run = uplift_methods.build(name, settings, log_positions)
        values = []
        for a, b in inner:
            score = run(x_fit[a], y_fit[a], t_fit[a], x_fit[b])
            values.append(qini_coefficient(qini_on_grid(y_fit[b], t_fit[b], score)))
        return float(np.mean(values))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=N_TRIALS[uplift_methods.family(name)])
    return study.best_params, study.best_value


# ----------------------------------------------------------------------------------------
# Nested cross-validation (continues a stopped run)
# ----------------------------------------------------------------------------------------
os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
results = pd.read_csv(RESULTS_FILE) if os.path.exists(RESULTS_FILE) else pd.DataFrame()
curves = {}  # (method) -> list of outer-fold curves of this run (for the figure)
for repeat in range(N_REPEATS):
    outer = cv_folds(train, seed=SEED + repeat)
    for name in methods:
        finished = len(results) and ((results["repeat"] == repeat) & (results["method"] == name)).sum() == len(outer)
        if finished:
            print(f"repeat {repeat + 1}  {name}: already finished, skipped")
            continue
        started, rows = time.time(), []
        for fold, (fit_idx, val_idx) in enumerate(outer, start=1):
            settings, inner_value = tune(name, x_all[fit_idx], y_all[fit_idx], t_all[fit_idx], seed=SEED + 100 * repeat + fold)
            score = uplift_methods.build(name, settings, log_positions)(x_all[fit_idx], y_all[fit_idx], t_all[fit_idx], x_all[val_idx])
            curve = qini_on_grid(y_all[val_idx], t_all[val_idx], score)
            curves.setdefault(name, []).append(curve)
            rows.append({"repeat": repeat, "fold": fold, "method": name, "qini": qini_coefficient(curve),
                         "uplift_top10": uplift_at(y_all[val_idx], t_all[val_idx], score, 0.10),
                         "uplift_top20": uplift_at(y_all[val_idx], t_all[val_idx], score, 0.20),
                         "inner_qini": inner_value, "settings": json.dumps(settings)})
            print(f"repeat {repeat + 1}  {name:<20s} fold {fold}/{len(outer)}  outer qini = {rows[-1]['qini']:6.2f}"
                  f"  (inner best {inner_value:5.2f})   {time.time() - started:5.0f} s so far", flush=True)
        results = pd.concat([results, pd.DataFrame(rows)], ignore_index=True)
        results.to_csv(RESULTS_FILE, index=False)  # saved after every method

# ----------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------
# HOW TO READ:
#   qini            Qini coefficient on the OUTER validation customers, which were not used to choose
#                   the settings: extra purchases per 1,000 customers above random order.
#   uplift_top10/20 purchase-rate difference (treated - control) among the 10% / 20% highest-scored
#                   customers, in percentage points. The overall effect is about +3.3.
#   Mean +- standard deviation over the outer folds (and repeats). Differences smaller than about one
#   standard deviation are not evidence that one method is better.
print("\n=== Tuned methods, nested cross-validation on the training customers (mean +- sd) ===")
table = []
for name in results["method"].unique():
    r = results[results["method"] == name]
    table.append({"method": name, "qini": f"{r['qini'].mean():6.2f} +- {r['qini'].std():.2f}",
                  "uplift_top10_pp": f"{r['uplift_top10'].mean():5.2f} +- {r['uplift_top10'].std():.2f}",
                  "uplift_top20_pp": f"{r['uplift_top20'].mean():5.2f} +- {r['uplift_top20'].std():.2f}",
                  "_sort": r["qini"].mean()})
print(pd.DataFrame(table).sort_values("_sort", ascending=False).drop(columns="_sort").to_string(index=False))

# Did tuning help?  Same outer folds as step 06 (repeat 0), so the comparison is fold by fold.
# HOW TO READ: positive = the tuned method is better than the same method with default settings.
# Values near zero mean that tuning changed little; the big gains are usually in boosting.
if os.path.exists(UNTUNED_FILE):
    untuned = pd.read_csv(UNTUNED_FILE)
    tuned = results[results["repeat"] == 0].pivot(index="fold", columns="method", values="qini")
    default = untuned.pivot(index="fold", columns="method", values="qini")
    common = [m for m in tuned.columns if m in default.columns]
    print("\n=== Tuned Qini minus default-settings Qini (step 06), per outer fold ===")
    gain = (tuned[common] - default[common])
    print(gain.round(2).to_string())
    print("mean:", gain.mean().round(2).to_dict())

# HOW TO READ: the settings chosen in every outer fold. If they differ a lot between folds, the
# data do not pin the settings down and the exact values should not be over-interpreted.
print("\n=== Settings chosen in the outer folds ===")
for name in results["method"].unique():
    print(f"\n{name}")
    print(pd.DataFrame([json.loads(s) for s in results.loc[results["method"] == name, "settings"]]).round(4).to_string(index=False))

# ----------------------------------------------------------------------------------------
# Figure (only for methods run in this session)
# ----------------------------------------------------------------------------------------
if curves and not QUICK:
    fig, axis = plt.subplots(figsize=(8, 5.2))
    end = float(np.mean([c[-1] for c in next(iter(curves.values()))]))
    axis.plot(GRID * 100, GRID * end, color="#52514e", linestyle="--", linewidth=1, label="random order")
    for name, per_fold in curves.items():
        axis.plot(GRID * 100, np.mean(per_fold, axis=0), linewidth=1.8, label=name)
    axis.set_xlabel("Share of customers contacted, highest score first (%)")
    axis.set_ylabel("Extra purchases per 1,000 customers")
    axis.set_title("Qini curves of the tuned methods (outer folds)", loc="left", fontweight="bold", fontsize=10)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    axis.yaxis.grid(True, color="#e6e5e1")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIGURE_FILE), exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=200)
    print(f"\nFigure saved to {FIGURE_FILE}")
print(f"Results of every fold saved to {RESULTS_FILE}")

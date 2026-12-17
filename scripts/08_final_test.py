"""
Step 08: Final evaluation on the held-out TEST customers (thesis Section 3.1).

RUN THIS ONCE, AFTER STEP 07. The test customers (the 20% set aside in step 05) have not been used
for anything so far. Looking at them again and again, and changing the models after every look,
would turn them into a second validation set and the final numbers would be too optimistic.

WHAT THE SCRIPT DOES
  1. Reads the nested cross-validation of step 07 and picks the PRIMARY method: the one with the
     highest mean Qini coefficient over the outer folds. This choice is made before the test
     customers are looked at. (To force another method: python scripts/08_final_test.py x_learner_lr)
  2. For every method it repeats the tuning of step 07 on ALL training customers (inner 3-fold
     cross-validation, Optuna, same number of trials). It is the same procedure that step 07 evaluated,
     now applied to the whole training set, so the cross-validation estimate and the final model match.
  3. Fits every tuned method on all training customers and gives every test customer a score.
  4. Evaluates the scores on the test customers: Qini coefficient, uplift in the top 10% and 20%,
     each with a 95% bootstrap interval (the test customers are resampled 1,000 times).
  5. Saves the scores of the test customers, which the optimization steps (09 and later) use.

WHAT IT PRODUCES
  reports/tables/final_settings.json   the settings chosen for every method on the whole training set
  reports/tables/test_results.csv      Qini and uplift in the top 10% / 20% with 95% intervals
  reports/figures/qini_test.png        Qini curves on the test customers
  data/test_scores.csv.gz              one row per test customer: treatment, purchase and the score of every method

HOW TO RUN (from the repository root, about 20-40 minutes; leave it running):
    caffeinate -i python scripts/08_final_test.py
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
from uplift_utils import GRID, SEED, load_all_data, logistic, qini_coefficient, qini_on_grid, uplift_at

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"  # only to check that the script runs: do not use these numbers
FORCED = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "quick" else None
INNER_FOLDS = 3                                       # same as step 07
N_TRIALS = {"linear": 20, "boosting": 12, "forest": 6}  # same as step 07
N_BOOTSTRAP = 1000
if QUICK:
    N_TRIALS, N_BOOTSTRAP = {"linear": 3, "boosting": 3, "forest": 2}, 100
CV_FILE = "reports/tables/nested_cv_results_quick.csv" if QUICK else "reports/tables/nested_cv_results.csv"
SUFFIX = "_quick" if QUICK else ""
SETTINGS_FILE = f"reports/tables/final_settings{SUFFIX}.json"
RESULTS_FILE = f"reports/tables/test_results{SUFFIX}.csv"
FIGURE_FILE = f"reports/figures/qini_test{SUFFIX}.png"
SCORES_FILE = f"data/test_scores{SUFFIX}.csv.gz"

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ----------------------------------------------------------------------------------------
# 1. The primary method, chosen from the cross-validation only
# ----------------------------------------------------------------------------------------
if not os.path.exists(CV_FILE):
    raise SystemExit(f"{CV_FILE} not found: run step 07 first.")
cv = pd.read_csv(CV_FILE)
cv_means = cv.groupby("method")["qini"].mean().sort_values(ascending=False)
primary = FORCED or cv_means.index[0]
methods = [m for m in cv_means.index if m in uplift_methods.ALL_METHODS]
print("Mean outer-fold Qini of step 07 (extra purchases per 1,000 customers):")
print(cv_means.round(2).to_string())
print(f"\nPrimary method (chosen from the cross-validation, before the test customers are scored): {primary}\n")

# ----------------------------------------------------------------------------------------
# 2. Data: all training customers for fitting, the test customers for evaluation only
# ----------------------------------------------------------------------------------------
df, feature_columns, log_positions = load_all_data()
train, test = df[df["is_test"] == 0].reset_index(drop=True), df[df["is_test"] == 1].reset_index(drop=True)
x_train, y_train, t_train = train[feature_columns].to_numpy(float), train["target"].to_numpy(), train["treatment_flg"].to_numpy()
x_test, y_test, t_test = test[feature_columns].to_numpy(float), test["target"].to_numpy(), test["treatment_flg"].to_numpy()
print(f"Training customers: {len(train):,}   test customers: {len(test):,}   methods: {len(methods)}")
print(f"Overall effect on the test customers: {(y_test[t_test == 1].mean() - y_test[t_test == 0].mean()) * 100:.2f} points "
      f"(= {(y_test[t_test == 1].mean() - y_test[t_test == 0].mean()) * 1000:.1f} extra purchases per 1,000 customers: "
      "the end of every Qini curve below)\n")


def tune(name):
    """Optuna on the whole training set: inner cross-validation, objective = Qini coefficient (as in step 07)."""
    inner = list(StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
                 .split(x_train, t_train * 2 + y_train))

    def objective(trial):
        settings = uplift_methods.suggest(trial, name)
        run = uplift_methods.build(name, settings, log_positions)
        return float(np.mean([qini_coefficient(qini_on_grid(y_train[b], t_train[b], run(x_train[a], y_train[a], t_train[a], x_train[b])))
                              for a, b in inner]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS[uplift_methods.family(name)])
    return study.best_params, study.best_value


# ----------------------------------------------------------------------------------------
# 3. Tune on all training customers, fit, score the test customers
# ----------------------------------------------------------------------------------------
scores, settings_chosen = {}, {}
for name in methods:
    started = time.time()
    settings, inner_value = tune(name)
    settings_chosen[name] = settings
    scores[name] = uplift_methods.build(name, settings, log_positions)(x_train, y_train, t_train, x_test)
    print(f"{name:<20s} tuned and fitted   inner cross-validation Qini = {inner_value:5.2f}   {time.time() - started:5.0f} s", flush=True)
    json.dump(settings_chosen, open(SETTINGS_FILE, "w"), indent=2)

# Two reference "methods" that are not uplift models:
#   random    a random order: what contacting customers without any model would give
#   response  a purchase-probability model (logistic regression on all training customers, ignoring the
#             treatment): ranks customers by how likely they are to buy, not by how much the contact helps
rng = np.random.default_rng(SEED)
scores["random"] = rng.random(len(test))
scores["response"] = logistic(log_positions).fit(x_train, y_train).predict_proba(x_test)[:, 1]
all_names = methods + ["random", "response"]

# ----------------------------------------------------------------------------------------
# 4. Evaluation on the test customers, with bootstrap intervals
# ----------------------------------------------------------------------------------------
def metrics(index):
    """Qini coefficient and uplift in the top 10% / 20% of a (re)sample of the test customers."""
    y, t = y_test[index], t_test[index]
    return {name: (qini_coefficient(qini_on_grid(y, t, scores[name][index])),
                   uplift_at(y, t, scores[name][index], 0.10), uplift_at(y, t, scores[name][index], 0.20))
            for name in all_names}


everyone = np.arange(len(test))
observed = metrics(everyone)
boot = {name: [] for name in all_names}
boot_rng = np.random.default_rng(SEED)
for _ in range(N_BOOTSTRAP):
    resample = boot_rng.integers(0, len(test), len(test))  # same resample for every method: differences are paired
    for name, values in metrics(resample).items():
        boot[name].append(values)
boot = {name: np.array(values) for name, values in boot.items()}  # (N_BOOTSTRAP, 3)

rows = []
for name in all_names:
    low, high = np.percentile(boot[name], [2.5, 97.5], axis=0)
    rows.append({"method": name, "primary": name == primary,
                 "qini": observed[name][0], "qini_low": low[0], "qini_high": high[0],
                 "uplift_top10_pp": observed[name][1], "top10_low": low[1], "top10_high": high[1],
                 "uplift_top20_pp": observed[name][2], "top20_low": low[2], "top20_high": high[2]})
results = pd.DataFrame(rows).sort_values("qini", ascending=False)
os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
results.to_csv(RESULTS_FILE, index=False)

# HOW TO READ:
#   qini            extra purchases per 1,000 customers, compared with contacting in random order
#   uplift_top10/20 purchase-rate difference (treated - control) among the 10% / 20% highest-scored customers,
#                   in percentage points; the overall effect is shown above and a good model is clearly higher
#   random          a random order gives a Qini of about 0 on average, but a single random order is a few points
#                   above or below 0 by chance: this shows how large 'noise' is on these customers
#   [low, high]     95% bootstrap interval. The test set is small for the top 10% (about 4,000 customers),
#                   so these intervals are wide: treat differences smaller than the interval as noise.
print("\n=== Test customers (95% bootstrap intervals in brackets); * = primary method ===")
for _, r in results.iterrows():
    print(f"{'*' if r['primary'] else ' '} {r['method']:<20s} qini {r['qini']:6.2f} [{r['qini_low']:6.2f}, {r['qini_high']:6.2f}]"
          f"   top 10%: {r['uplift_top10_pp']:5.2f} pp [{r['top10_low']:5.2f}, {r['top10_high']:5.2f}]"
          f"   top 20%: {r['uplift_top20_pp']:5.2f} pp [{r['top20_low']:5.2f}, {r['top20_high']:5.2f}]")

# HOW TO READ: the Qini of the primary method minus the Qini of every other method, with a paired 95%
# interval. If the interval contains 0, the test customers cannot tell the two methods apart.
print(f"\n=== Qini of {primary} minus the others (paired bootstrap) ===")
for name in all_names:
    if name == primary:
        continue
    diff = boot[primary][:, 0] - boot[name][:, 0]
    print(f"  vs {name:<20s} {observed[primary][0] - observed[name][0]:6.2f}  [{np.percentile(diff, 2.5):6.2f}, {np.percentile(diff, 97.5):6.2f}]")

# ----------------------------------------------------------------------------------------
# 5. Save the scores and draw the curves
# ----------------------------------------------------------------------------------------
output = test[["client_id", "treatment_flg", "target"]].copy()
for name in all_names:
    output[f"score_{name}"] = scores[name]
output.to_csv(SCORES_FILE, index=False)

fig, axis = plt.subplots(figsize=(8, 5.2))
end = qini_on_grid(y_test, t_test, scores[primary])[-1]
axis.plot(GRID * 100, GRID * end, color="#52514e", linestyle="--", linewidth=1, label="random order (expected)")
for name in all_names:
    if name in (primary, "random"):
        continue
    axis.plot(GRID * 100, qini_on_grid(y_test, t_test, scores[name]), linewidth=1, alpha=0.75, label=name)
axis.plot(GRID * 100, qini_on_grid(y_test, t_test, scores[primary]), linewidth=2.6, color="#1f5aa6", label=f"{primary} (primary)")
axis.set_xlabel("Share of customers contacted, highest score first (%)")
axis.set_ylabel("Extra purchases per 1,000 customers")
axis.set_title("Qini curves on the test customers", loc="left", fontweight="bold", fontsize=10)
axis.legend(frameon=False, fontsize=7.5, ncol=2)
axis.yaxis.grid(True, color="#e6e5e1")
axis.set_axisbelow(True)
axis.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.dirname(FIGURE_FILE), exist_ok=True)
fig.savefig(FIGURE_FILE, dpi=200)
print(f"\nSettings saved to {SETTINGS_FILE}\nResults saved to {RESULTS_FILE}\nFigure saved to {FIGURE_FILE}\nTest scores saved to {SCORES_FILE}")

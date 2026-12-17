"""
Step 06: Compare the five uplift approaches with the same folds (thesis Sections 2.3 and 2.6).

WHAT THIS STEP DOES
  Scores every TRAINING customer with each method inside the same 5-fold cross-validation as in
  step 05 and compares the methods with the Qini coefficient. The test customers are not used.
  Hyperparameters are the library defaults given below; tuning with Optuna comes in a later step,
  so these results are a first comparison, not the final one.

THE METHODS (each one gives every customer a score = estimated uplift, higher = contact first)
  random          a random number                       (reference)
  response        P(buy) from a logistic regression, ignoring the communication
                                                        (what an ordinary response model ranks by)
  two_model       one model for treated and one for control customers; score = difference of their
                  predicted purchase probabilities                        (Radcliffe)
  s_learner       ONE model that gets the treatment (0/1) as one more input; score = prediction with
                  treatment = 1 minus prediction with treatment = 0       (Kunzel et al.)
  class_transform one model predicting the "target class" Z = 1 if (treated and bought) or
                  (control and did not buy); with a 50/50 assignment, uplift = 2 P(Z = 1) - 1
                                                                          (Jaskowski and Jaroszewicz)
  x_learner       two first-stage models like two_model; their predictions are used to compute an
                  "imputed effect" for every customer, which is then modelled again and the two
                  results are averaged                                    (Kunzel et al.)
  uplift_forest   a random forest whose splits are chosen to separate groups with DIFFERENT
                  effects (KL divergence between treated and control purchase rates), from the
                  package causalml (pip install causalml). Skipped if the package is missing.
  Methods ending in _lr use logistic regression (Ridge regression in the second stage of the
  X-learner) as the base model, methods ending in _gb use gradient boosting.

HOW TO RUN (from the repository root, after step 05):
    python scripts/06_uplift_methods.py
  It needs 10-20 minutes. Optional: pip install causalml  (for uplift_forest)
"""

import os
import time

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

from uplift_utils import (GRID, SEED, cv_folds, gradient_boosting, linear_prep, load_training_data,
                          logistic, qini_coefficient, qini_on_grid, uplift_at)

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

causalml_error = None
try:
    from causalml.inference.tree import UpliftRandomForestClassifier
except Exception as error:  # a missing package, or a version / compiled-extension problem inside causalml
    UpliftRandomForestClassifier = None
    causalml_error = error

FIGURE_FILE = "reports/figures/qini_methods.png"
TABLE_FILE = "reports/tables/qini_cv_results.csv"

train, feature_columns, log_positions = load_training_data()
x_all = train[feature_columns].to_numpy(dtype=float)
y_all = train["target"].to_numpy()
t_all = train["treatment_flg"].to_numpy()
print(f"Training customers: {len(train):,}   variables: {len(feature_columns)}")


# ----------------------------------------------------------------------------------------
# The methods. Every function learns on (x_fit, y_fit, t_fit) and returns scores for x_new.
# ----------------------------------------------------------------------------------------
def score_random(x_fit, y_fit, t_fit, x_new):
    return np.random.default_rng(SEED).random(len(x_new))


def score_response(x_fit, y_fit, t_fit, x_new):
    # an ordinary response model: logistic regression for P(buy), fitted on everybody and ignoring the
    # communication (the same response model as in step 08, so that the two tables agree)
    return logistic(log_positions).fit(x_fit, y_fit).predict_proba(x_new)[:, 1]


def score_two_model(make_model):
    def run(x_fit, y_fit, t_fit, x_new):
        model_t = make_model().fit(x_fit[t_fit == 1], y_fit[t_fit == 1])
        model_c = make_model().fit(x_fit[t_fit == 0], y_fit[t_fit == 0])
        return model_t.predict_proba(x_new)[:, 1] - model_c.predict_proba(x_new)[:, 1]
    return run


def score_s_learner_gb(x_fit, y_fit, t_fit, x_new):
    model = gradient_boosting().fit(np.column_stack([x_fit, t_fit]), y_fit)
    ones, zeros = np.ones((len(x_new), 1)), np.zeros((len(x_new), 1))
    return model.predict_proba(np.hstack([x_new, ones]))[:, 1] - model.predict_proba(np.hstack([x_new, zeros]))[:, 1]


def score_s_learner_lr(x_fit, y_fit, t_fit, x_new):
    # A plain logistic regression with the treatment as one more input would give almost the same
    # ranking as the response model. Adding "treatment x variable" columns lets the effect depend on
    # the customer; these columns are what makes this an uplift model.
    prep = linear_prep(log_positions).fit(x_fit)
    z_fit, z_new = prep.transform(x_fit), prep.transform(x_new)
    design = np.hstack([z_fit, t_fit[:, None], z_fit * t_fit[:, None]])
    model = LogisticRegression(max_iter=1000).fit(design, y_fit)
    ones, zeros = np.ones((len(z_new), 1)), np.zeros((len(z_new), 1))
    p1 = model.predict_proba(np.hstack([z_new, ones, z_new]))[:, 1]
    p0 = model.predict_proba(np.hstack([z_new, zeros, z_new * 0]))[:, 1]
    return p1 - p0


def score_class_transform(make_model):
    def run(x_fit, y_fit, t_fit, x_new):
        z = t_fit * y_fit + (1 - t_fit) * (1 - y_fit)  # 1 = "treated and bought" or "control and did not buy"
        return 2 * make_model().fit(x_fit, z).predict_proba(x_new)[:, 1] - 1
    return run


def score_x_learner(make_classifier, make_regressor):
    def run(x_fit, y_fit, t_fit, x_new):
        treated, control = t_fit == 1, t_fit == 0
        # Stage 1: purchase probability of treated and of control customers (as in the two-model approach).
        mu_t = make_classifier().fit(x_fit[treated], y_fit[treated])
        mu_c = make_classifier().fit(x_fit[control], y_fit[control])
        # Stage 2: "imputed effect" of every customer = what happened minus what the other model predicts.
        effect_treated = y_fit[treated] - mu_c.predict_proba(x_fit[treated])[:, 1]
        effect_control = mu_t.predict_proba(x_fit[control])[:, 1] - y_fit[control]
        tau_t = make_regressor().fit(x_fit[treated], effect_treated)
        tau_c = make_regressor().fit(x_fit[control], effect_control)
        g = t_fit.mean()  # share of treated customers (about 0.5): weight of the control-based estimate
        return g * tau_c.predict(x_new) + (1 - g) * tau_t.predict(x_new)
    return run


def score_uplift_forest(x_fit, y_fit, t_fit, x_new):
    imputer = SimpleImputer(strategy="median").fit(x_fit)  # this forest cannot take missing values
    forest = UpliftRandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=200,
                                          min_samples_treatment=100, evaluationFunction="KL",
                                          control_name="control", random_state=SEED, n_jobs=-1)
    forest.fit(imputer.transform(x_fit), treatment=np.where(t_fit == 1, "treatment", "control"), y=y_fit)
    return np.asarray(forest.predict(imputer.transform(x_new))).reshape(len(x_new), -1)[:, 0]


def ridge():
    return make_pipeline(linear_prep(log_positions), Ridge(alpha=10.0))


def boosted_regressor():
    # smaller steps and larger leaves than the default: the targets of stage 2 are very noisy
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, min_samples_leaf=200, random_state=SEED)


methods = {
    "random": score_random,
    "response": score_response,
    "two_model_lr": score_two_model(lambda: logistic(log_positions)),
    "two_model_gb": score_two_model(gradient_boosting),
    "s_learner_lr": score_s_learner_lr,
    "s_learner_gb": score_s_learner_gb,
    "class_transform_lr": score_class_transform(lambda: logistic(log_positions)),
    "class_transform_gb": score_class_transform(gradient_boosting),
    "x_learner_lr": score_x_learner(lambda: logistic(log_positions), ridge),
    "x_learner_gb": score_x_learner(gradient_boosting, boosted_regressor),
}
if UpliftRandomForestClassifier is not None:
    methods["uplift_forest"] = score_uplift_forest
else:
    print(f"uplift_forest is skipped: causalml could not be imported ({type(causalml_error).__name__}: {causalml_error}).")
    print('To see the full error, run:  python -c "from causalml.inference.tree import UpliftRandomForestClassifier"')

# ----------------------------------------------------------------------------------------
# 5-fold cross-validation
# ----------------------------------------------------------------------------------------
rows, curves = [], {name: [] for name in methods}
folds = cv_folds(train)
for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
    y_val, t_val = y_all[val_idx], t_all[val_idx]
    for name, method in methods.items():
        started = time.time()
        score = method(x_all[fit_idx], y_all[fit_idx], t_all[fit_idx], x_all[val_idx])
        curve = qini_on_grid(y_val, t_val, score)
        curves[name].append(curve)
        rows.append({"fold": fold, "method": name, "qini": qini_coefficient(curve),
                     "uplift_top10": uplift_at(y_val, t_val, score, 0.10),
                     "uplift_top20": uplift_at(y_val, t_val, score, 0.20)})
        print(f"fold {fold}/{len(folds)}  {name:<20s} qini = {rows[-1]['qini']:6.2f}   ({time.time() - started:.0f} s)", flush=True)

results = pd.DataFrame(rows)
os.makedirs(os.path.dirname(TABLE_FILE), exist_ok=True)
results.to_csv(TABLE_FILE, index=False)

# ----------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------
# HOW TO READ:
#   qini            Qini coefficient: average height of the Qini curve above the random line, in extra
#                   purchases per 1,000 customers. 0 = no better than random order, larger = better.
#   uplift_top10/20 purchase-rate difference (treated - control) among the 10% / 20% of customers with
#                   the highest score, in percentage points. The overall effect is about +3.3, so the
#                   larger above 3.3, the more the top of the ranking reacts to the communication.
#   Each number is the mean +- standard deviation over the 5 folds. If two methods differ by less
#   than about one standard deviation, the data do not show that one is better than the other.
print("\n=== Comparison, 5-fold cross-validation on the training customers (mean +- sd over folds) ===")
table = []
for name in methods:
    r = results[results["method"] == name]
    table.append({"method": name,
                  "qini": f"{r['qini'].mean():6.2f} +- {r['qini'].std():.2f}",
                  "uplift_top10_pp": f"{r['uplift_top10'].mean():5.2f} +- {r['uplift_top10'].std():.2f}",
                  "uplift_top20_pp": f"{r['uplift_top20'].mean():5.2f} +- {r['uplift_top20'].std():.2f}",
                  "_sort": r["qini"].mean()})
table = pd.DataFrame(table).sort_values("_sort", ascending=False).drop(columns="_sort")
print(table.to_string(index=False))

# Paired comparison: the folds are the same for every method, so the difference of two methods can be
# computed fold by fold. A difference whose 5 values are all positive (or all negative) is more
# convincing than two overlapping "mean +- sd" intervals.
best = table.iloc[0]["method"]
print(f"\n=== Qini of every method minus Qini of {best}, fold by fold ===")
pivot = results.pivot(index="fold", columns="method", values="qini")
print(pivot.sub(pivot[best], axis=0).drop(columns=best).round(2).to_string())
print(f"\nResults of every fold saved to {TABLE_FILE}")

# ----------------------------------------------------------------------------------------
# Figure: Qini curves (mean of the folds)
# ----------------------------------------------------------------------------------------
# HOW TO READ: dashed = random order. A curve that starts steeper than the dashed line and stays
# above it means that the customers the method puts first react more than the rest.
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
end = float(np.mean([c[-1] for c in curves["random"]]))
groups = {"Logistic-regression based": [m for m in methods if m.endswith("_lr")],
          "Tree based": [m for m in methods if m.endswith("_gb") or m == "uplift_forest"]}
palette = ["#2a78d6", "#1a9a5a", "#8a4fd6", "#c9a400"]
for axis, (title, names) in zip(axes, groups.items()):
    axis.plot(GRID * 100, GRID * end, color="#52514e", linestyle="--", linewidth=1, label="random order")
    axis.plot(GRID * 100, np.mean(curves["response"], axis=0), color="#9a9a95", linewidth=1.5, label="response (baseline)")
    for color, name in zip(palette, names):
        axis.plot(GRID * 100, np.mean(curves[name], axis=0), color=color, linewidth=2, label=name)
    axis.set_title(title, loc="left", fontweight="bold", fontsize=10)
    axis.set_xlabel("Share of customers contacted, highest score first (%)")
    axis.legend(frameon=False, fontsize=8, loc="upper left")
    axis.yaxis.grid(True, color="#e6e5e1")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Extra purchases per 1,000 customers")
fig.tight_layout()
os.makedirs(os.path.dirname(FIGURE_FILE), exist_ok=True)
fig.savefig(FIGURE_FILE, dpi=200)
print(f"Figure saved to {FIGURE_FILE}")

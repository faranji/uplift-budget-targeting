"""
Step 05: Fixed train/test split, simple baselines and the first Qini curves (thesis Section 2.6).

WHAT THIS STEP DOES
  1. Splits the 200,039 experiment customers 80/20 into a TRAINING part and a TEST part and saves
     the split (data/split.csv.gz). The test part is NOT touched in this step or in any step that
     compares or tunes models: it is kept for the final evaluation only (Section 2.6).
  2. Inside the training part, uses 5-fold cross-validation to score three simple "rankings" of
     customers, each of which predicts for every held-out customer how attractive it is to contact:
        random          a random number (the do-nothing reference)
        response        the predicted probability of buying, ignoring the communication
                        (this is what an ordinary response model would rank by)
        two_model_lr    two-model uplift approach with logistic regression:
                        P(buy | treated) - P(buy | control), each from its own model
        two_model_gb    the same with gradient boosting
  3. Evaluates every ranking with the Qini curve and the Qini coefficient (explained below), and
     draws the curves.

HOW A QINI CURVE IS READ
  Sort the held-out customers from the highest to the lowest score. Contact the top 1%, 2%, ... of
  them. At every point the curve shows how many EXTRA purchases the communication caused among those
  contacted (treated purchases minus the purchases that control customers would have made).
  The straight line from 0 to the end is "contact customers in random order". A good uplift model
  gives a curve ABOVE that line: its first customers react more than average.
  Qini coefficient = average height of the curve above the random line. Positive = better than
  random, zero = no better than random, negative = worse than random.
  Units: extra purchases per 1,000 customers.

HOW TO RUN (from the repository root, after steps 03 and 04):
    python scripts/05_split_and_baselines.py
"""

import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

FEATURES_FILE = "data/features.csv.gz"
SPLIT_FILE = "data/split.csv.gz"
FIGURE_FILE = "reports/figures/qini_baselines.png"
SEED = 42
N_FOLDS = 5

# ----------------------------------------------------------------------------------------
# 0. Load the feature table
# ----------------------------------------------------------------------------------------
df = pd.read_csv(FEATURES_FILE, dtype={"client_id": str})
df["gender_F"] = (df["gender"] == "F").astype(float)
df["gender_M"] = (df["gender"] == "M").astype(float)
df["gender_U"] = (df["gender"] == "U").astype(float)
feature_columns = [c for c in df.columns if c not in ("client_id", "treatment_flg", "target", "gender")]

# Columns with a long right tail (counts, days, money): the logistic regression sees log(1 + x),
# otherwise a few very large customers dominate. Tree-based models do not need this.
log_columns = [c for c in feature_columns if c not in ("age", "card_issue_days", "gender_F", "gender_M", "gender_U")]
log_positions = [feature_columns.index(c) for c in log_columns]

# ----------------------------------------------------------------------------------------
# 1. Fixed 80/20 split, stratified on (treatment, purchase)
# ----------------------------------------------------------------------------------------
# Stratified = both parts keep the same shares of the four combinations treated/control x bought/not,
# so the training and test parts look alike. The split is saved so that every later step uses the
# SAME test customers.
strata = df["treatment_flg"] * 2 + df["target"]
train_index, test_index = train_test_split(df.index, test_size=0.2, stratify=strata, random_state=SEED)
df["is_test"] = 0
df.loc[test_index, "is_test"] = 1
df[["client_id", "is_test"]].to_csv(SPLIT_FILE, index=False, compression="gzip")

# HOW TO READ: the two rows should show almost the same treated share and purchase rates. The test
# part is only counted here; its outcomes are not used for anything in this step.
print("=== 1. Train / test split ===")
summary = df.groupby("is_test").agg(customers=("client_id", "size"),
                                    treated_share=("treatment_flg", "mean"),
                                    purchase_rate=("target", "mean"))
summary.index = ["train", "test"]
print(summary.round(4).to_string())
print(f"Split saved to {SPLIT_FILE}")

train = df.loc[train_index].reset_index(drop=True)  # from here on only the TRAINING part is used


# ----------------------------------------------------------------------------------------
# 2. Qini curve and Qini coefficient
# ----------------------------------------------------------------------------------------
GRID = np.linspace(0, 1, 101)  # 0%, 1%, ..., 100% of the customers contacted


def qini_on_grid(y, t, score):
    """Extra purchases per 1,000 customers if the top x% (by score) were contacted, x = 0%..100%.

    Among the top x% customers: rate_treated - rate_control is the extra purchase rate caused by the
    communication; multiplied by the number of customers in the top x% it gives the extra purchases
    if all of them were contacted. (The textbook Qini curve of Radcliffe counts the extra purchases
    only for the treated customers, i.e. about half as many; the shape and the ranking of the
    methods are the same, but the whole-group scale is easier to read and to compare with step 01.)
    """
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * (1 - t))
    rate_t = np.divide(y_t, n_t, out=np.zeros(len(y)), where=n_t > 0)
    rate_c = np.divide(y_c, n_c, out=np.zeros(len(y)), where=n_c > 0)
    extra = (rate_t - rate_c) * np.arange(1, len(y) + 1)  # extra purchases among the top k customers
    positions = np.ceil(GRID * len(y)).astype(int) - 1  # the last customer inside every top x%
    curve = np.where(positions >= 0, extra[np.maximum(positions, 0)], 0.0)
    return curve * 1000 / len(y)


def qini_coefficient(curve):
    """Average height of the curve above the straight random line (same unit as the curve)."""
    random_line = GRID * curve[-1]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid exists in numpy 2.x, np.trapz in older versions
    return float(trapezoid(curve - random_line, GRID))


def uplift_at(y, t, score, share):
    """Purchase-rate difference (treated - control) among the top `share` of customers, in points."""
    top = np.argsort(-score, kind="stable")[: int(share * len(y))]
    y, t = y[top], t[top]
    return (y[t == 1].mean() - y[t == 0].mean()) * 100


# ----------------------------------------------------------------------------------------
# 3. The rankings (baselines)
# ----------------------------------------------------------------------------------------
def logistic():
    """Logistic regression with its own preparation: median for missing values (plus a 0/1 flag that
    says "was missing"), log(1 + x) for long-tailed columns, then standardization. The medians and
    scaling numbers are learned on the data given to .fit() only."""
    def log_selected(x):
        x = x.copy()
        x[:, log_positions] = np.log1p(x[:, log_positions])
        return x
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         FunctionTransformer(log_selected),
                         StandardScaler(),
                         LogisticRegression(max_iter=1000))


def gradient_boosting():
    """Gradient boosting that handles missing values by itself."""
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=SEED)


def two_model_scores(make_model, x_fit, y_fit, t_fit, x_new):
    """Two-model uplift: one model on the treated customers, one on the control customers.
    uplift(x) = P(buy | x, treated) - P(buy | x, control)."""
    model_t = make_model().fit(x_fit[t_fit == 1], y_fit[t_fit == 1])
    model_c = make_model().fit(x_fit[t_fit == 0], y_fit[t_fit == 0])
    return model_t.predict_proba(x_new)[:, 1] - model_c.predict_proba(x_new)[:, 1]


def make_scores(x_fit, y_fit, t_fit, x_new, rng):
    return {
        "random": rng.random(len(x_new)),
        "response": gradient_boosting().fit(x_fit, y_fit).predict_proba(x_new)[:, 1],  # ignores the communication
        "two_model_lr": two_model_scores(logistic, x_fit, y_fit, t_fit, x_new),
        "two_model_gb": two_model_scores(gradient_boosting, x_fit, y_fit, t_fit, x_new),
    }


# ----------------------------------------------------------------------------------------
# 4. 5-fold cross-validation inside the training part
# ----------------------------------------------------------------------------------------
# Every training customer is scored once, by models that did not see that customer. The Qini numbers
# are computed per fold, then averaged: "mean +- standard deviation over the 5 folds".
x_all = train[feature_columns].to_numpy(dtype=float)
y_all = train["target"].to_numpy()
t_all = train["treatment_flg"].to_numpy()
folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_strata = t_all * 2 + y_all
rng = np.random.default_rng(SEED)

results = {}  # method -> list of per-fold numbers
curves = {}   # method -> list of per-fold curves
for fold, (fit_idx, val_idx) in enumerate(folds.split(x_all, fold_strata), start=1):
    print(f"fold {fold}/{N_FOLDS} ...", flush=True)
    scores = make_scores(x_all[fit_idx], y_all[fit_idx], t_all[fit_idx], x_all[val_idx], rng)
    y_val, t_val = y_all[val_idx], t_all[val_idx]
    for method, score in scores.items():
        curve = qini_on_grid(y_val, t_val, score)
        results.setdefault(method, []).append({
            "qini": qini_coefficient(curve),
            "uplift_top10": uplift_at(y_val, t_val, score, 0.10),
            "uplift_top20": uplift_at(y_val, t_val, score, 0.20),
        })
        curves.setdefault(method, []).append(curve)

# HOW TO READ:
#   qini           Qini coefficient (extra purchases per 1,000 customers; 0 = same as random order).
#   uplift_top10/20  purchase-rate difference treated - control among the 10% / 20% of customers
#                  with the highest score (in percentage points). The overall effect is about +3.3,
#                  so a value clearly above 3.3 means that the top of the ranking reacts more.
#   "random" should be close to 0 for qini and close to +3.3 for uplift_top: it is the sanity check.
#   "response" ranks by who is likely to buy anyway, so it is expected to do poorly on qini: those
#   customers buy with or without the communication.
print("\n=== 4. Baselines, 5-fold cross-validation on the training part (mean +- sd over folds) ===")
rows = []
for method, per_fold in results.items():
    frame = pd.DataFrame(per_fold)
    rows.append({"method": method,
                 "qini": f"{frame['qini'].mean():.2f} +- {frame['qini'].std():.2f}",
                 "uplift_top10_pp": f"{frame['uplift_top10'].mean():.2f} +- {frame['uplift_top10'].std():.2f}",
                 "uplift_top20_pp": f"{frame['uplift_top20'].mean():.2f} +- {frame['uplift_top20'].std():.2f}"})
print(pd.DataFrame(rows).to_string(index=False))
all_curves_end = np.mean([c[-1] for c in curves["random"]])
print(f"\nExtra purchases per 1,000 customers if everybody is contacted (end of every curve): {all_curves_end:.1f}")
print("Check: this should be about 1,000 x 0.0332 = 33, the overall effect found in step 01.")

# ----------------------------------------------------------------------------------------
# 5. Figure: Qini curves (mean of the 5 folds)
# ----------------------------------------------------------------------------------------
# HOW TO READ: the dashed grey line is random order. A curve that rises faster at the start and ends
# at the same point (everybody contacted) than the dashed line means that the first customers on the
# list react more than the rest. Customers at the far right (low scores) should react least.
colors = {"random": "#9a9a95", "response": "#eb6834", "two_model_lr": "#2a78d6", "two_model_gb": "#1a9a5a"}
fig, ax = plt.subplots(figsize=(7.5, 5))
mean_end = float(np.mean([c[-1] for c in curves["random"]]))
ax.plot(GRID * 100, GRID * mean_end, color="#52514e", linestyle="--", linewidth=1, label="random order (reference)")
for method in ("response", "two_model_lr", "two_model_gb"):
    ax.plot(GRID * 100, np.mean(curves[method], axis=0), color=colors[method], linewidth=2, label=method)
ax.set_xlabel("Share of customers contacted, from highest to lowest score (%)")
ax.set_ylabel("Extra purchases per 1,000 customers")
ax.set_title("Qini curves of the baselines (5-fold cross-validation, training part)", loc="left", fontweight="bold", fontsize=10)
ax.legend(frameon=False)
ax.yaxis.grid(True, color="#e6e5e1")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.dirname(FIGURE_FILE), exist_ok=True)
fig.savefig(FIGURE_FILE, dpi=200)
print(f"Figure saved to {FIGURE_FILE}")

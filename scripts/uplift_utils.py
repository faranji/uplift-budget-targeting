"""
Shared helpers for the modeling steps (06 and later).

This file is NOT run by itself. The steps import it:    from uplift_utils import ...
It holds the pieces that every modeling step needs, so that all methods are loaded, split, scored
and evaluated in exactly the same way:
  - loading the feature table and keeping only the TRAINING customers (the test customers stay
    untouched, see step 05)
  - the 5 cross-validation folds (the same folds for every method)
  - the logistic-regression and gradient-boosting building blocks
  - the Qini curve, the Qini coefficient and "uplift in the top k%"
The Qini functions are the same as in step 05.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES_FILE = "data/features.csv.gz"
SPLIT_FILE = "data/split.csv.gz"
SEED = 42
N_FOLDS = 5
GRID = np.linspace(0, 1, 101)  # 0%, 1%, ..., 100% of the customers contacted


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def load_all_data():
    """Return (df, feature_columns, log_positions): ALL customers, with the column is_test from step 05.
    Only step 08 uses this directly (to score the test customers once, at the very end); every other
    step calls load_training_data(), which drops the test customers."""
    df = pd.read_csv(FEATURES_FILE, dtype={"client_id": str})
    split = pd.read_csv(SPLIT_FILE, dtype={"client_id": str})
    df = df.merge(split, on="client_id", how="left")
    if df["is_test"].isna().any():
        raise SystemExit("Some customers are missing in the split file: run step 05 again.")
    df["gender_F"] = (df["gender"] == "F").astype(float)
    df["gender_M"] = (df["gender"] == "M").astype(float)
    df["gender_U"] = (df["gender"] == "U").astype(float)
    feature_columns = [c for c in df.columns if c not in ("client_id", "treatment_flg", "target", "gender", "is_test")]
    log_columns = [c for c in feature_columns if c not in ("age", "card_issue_days", "gender_F", "gender_M", "gender_U")]
    log_positions = [feature_columns.index(c) for c in log_columns]
    return df, feature_columns, log_positions


def load_training_data():
    """Return (train, feature_columns, log_positions).

    train            one row per TRAINING customer (the 80% part saved by step 05)
    feature_columns  the model inputs: age, card_issue_days, gender dummies and the purchase-history variables
    log_positions    positions of the long-tailed columns, which the logistic regression sees as log(1 + x)
    """
    df, feature_columns, log_positions = load_all_data()
    train = df[df["is_test"] == 0].reset_index(drop=True)  # the test customers are dropped here and never used
    return train, feature_columns, log_positions


def cv_folds(train, seed=SEED):
    """The 5 folds, stratified on (treatment, purchase). Every method uses these same folds, so the
    methods are compared on exactly the same customers. A different `seed` gives a different split
    (used when the whole procedure is repeated)."""
    strata = train["treatment_flg"] * 2 + train["target"]
    return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(train, strata))


# ----------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------
def linear_prep(log_positions):
    """Preparation for linear models: median for missing values (plus a 0/1 flag "was missing"),
    log(1 + x) for the long-tailed columns, then standardization. The numbers (medians, means,
    spreads) are learned on the data given to .fit() only."""
    def log_selected(x):
        x = x.copy()
        x[:, log_positions] = np.log1p(x[:, log_positions])
        return x
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         FunctionTransformer(log_selected),
                         StandardScaler())


def logistic(log_positions, C=1.0):
    """Logistic regression with the preparation above. C is the inverse strength of the
    regularization: a smaller C pulls the coefficients towards zero (a simpler model)."""
    return make_pipeline(linear_prep(log_positions), LogisticRegression(C=C, max_iter=1000))


def gradient_boosting(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                      l2_regularization=0.0, early_stopping="auto"):
    """Gradient boosting classifier that handles missing values by itself. The defaults are those of
    the library; step 07 searches for better values.
      max_iter           number of trees        learning_rate  size of every step (smaller = slower, safer)
      max_leaf_nodes     size of every tree     min_samples_leaf  smallest group a leaf may describe
      l2_regularization  penalty on large leaf values"""
    return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                                          min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
                                          early_stopping=early_stopping, random_state=SEED)


# ----------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------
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

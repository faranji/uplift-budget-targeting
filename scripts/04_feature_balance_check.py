"""
Step 04: Check the new purchase-history variables (thesis Sections 2.1 and 2.2).

WHY THIS STEP EXISTS
  Step 01 checked only four variables (age, gender, card dates). Step 03 added about fifteen
  purchase-history variables. Before any model uses them we must make sure of two things:
    1. The treated and control groups look the same on EVERY variable (balance). If they did not,
       a difference in purchases could come from the groups being different, not from the message.
    2. We know which variables are related to how strongly customers react to the message. This
       also helps to choose business segments (for example a "frequency" tier) for the budget
       model, because those limits must be defined with information known BEFORE the campaign.

WHAT IT READS
  data/features.csv.gz  (made by step 03, one row per experiment customer)

HOW TO RUN (from the repository root):
    python scripts/04_feature_balance_check.py
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

FEATURES_FILE = "data/features.csv.gz"

df = pd.read_csv(FEATURES_FILE, dtype={"client_id": str})
df["gender_F"] = (df["gender"] == "F").astype(float)
df["gender_M"] = (df["gender"] == "M").astype(float)
df["gender_U"] = (df["gender"] == "U").astype(float)

# The model inputs: everything except the id, the experiment columns and the text gender column.
feature_columns = [c for c in df.columns if c not in ("client_id", "treatment_flg", "target", "gender")]
treated = df["treatment_flg"] == 1
print(f"Customers: {len(df):,}   treated: {treated.mean():.3f}   variables checked: {len(feature_columns)}")


# ----------------------------------------------------------------------------------------
# 1. Balance: standardized mean difference (SMD) for every variable
# ----------------------------------------------------------------------------------------
# SMD = (mean of treated - mean of control) / typical spread. Rule of thumb: |SMD| below 0.1 means
# the two groups are balanced on that variable. The mean of a 0/1 column such as gender_F is the
# share of customers in that category.
# HOW TO READ: look at the "flag" column. If every row says "ok", the groups are comparable on
# all variables. Values around 0.00 to 0.01 are what a fair coin-flip assignment produces.
print("\n=== 1. Balance between treated and control (SMD) ===")
rows = []
for name in feature_columns:
    t = df.loc[treated, name].dropna()
    c = df.loc[~treated, name].dropna()
    smd = (t.mean() - c.mean()) / np.sqrt((t.var() + c.var()) / 2)
    rows.append({"variable": name, "mean_treated": t.mean(), "mean_control": c.mean(), "smd": smd,
                 "flag": "ok" if abs(smd) < 0.1 else "IMBALANCED"})
balance = pd.DataFrame(rows)
print(balance.round(3).to_string(index=False))
print(f"Largest |SMD|: {balance['smd'].abs().max():.4f}")


# ----------------------------------------------------------------------------------------
# 2. Can the variables predict who received the communication?
# ----------------------------------------------------------------------------------------
# If assignment was random, nothing can predict it: AUC = 0.5 (a coin flip).
# 2a. All variables together, with a model (3-fold cross-validation: the AUC is computed on
#     customers the model has not seen).
# 2b. One variable at a time: AUC of the variable itself as a score (no model). Values are shown
#     as max(AUC, 1 - AUC), so 0.5 means no signal and larger means a stronger signal.
# HOW TO READ: step 01 found AUC = 0.519 and traced it to first_redeem_date, which is not used.
# With the variables used here the AUC should be close to 0.5 (for example below 0.53). A single
# variable far from 0.5 would need an explanation before it is used as a model input.
print("\n=== 2a. All variables together: can a model guess who was treated? (0.5 = no) ===")
model = HistGradientBoostingClassifier(max_iter=60, random_state=0)
folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
proba = cross_val_predict(model, df[feature_columns], df["treatment_flg"], cv=folds, method="predict_proba")[:, 1]
print(f"AUC = {roc_auc_score(df['treatment_flg'], proba):.3f}")

print("\n=== 2b. One variable at a time (0.5 = no signal) ===")
single = {}
for name in feature_columns:
    ok = df[name].notna()
    auc = roc_auc_score(df.loc[ok, "treatment_flg"], df.loc[ok, name])
    single[name] = max(auc, 1 - auc)
print(pd.Series(single).sort_values(ascending=False).round(3).to_string())


# ----------------------------------------------------------------------------------------
# 3. Are values missing equally often in both groups?
# ----------------------------------------------------------------------------------------
# HOW TO READ: age is missing when it was invalid; days_between_receipts is missing when a customer
# has a single receipt. The share should be about the same in treated and control. A clear
# difference would mean that "missing" itself carries information about the assignment.
print("\n=== 3. Share of missing values by group (%) ===")
missing_columns = [c for c in feature_columns if df[c].isna().any()]
miss = pd.DataFrame({
    "treated_%": df.loc[treated, missing_columns].isna().mean() * 100,
    "control_%": df.loc[~treated, missing_columns].isna().mean() * 100,
})
print(miss.round(2).to_string())


# ----------------------------------------------------------------------------------------
# 4. Does the effect of the message depend on purchase behavior?
# ----------------------------------------------------------------------------------------
# Same idea as step 01 for age: split the customers into four equal-sized tiers by a variable and
# compute the effect of the message inside every tier (treated purchase rate - control purchase rate).
# Cochran's Q tests whether the effect is the same in all tiers (p < 0.05: it is not).
# HOW TO READ: if the effect_pp column rises or falls from the first to the last tier and p is
# small, that variable is related to who reacts to the message. This is the reason to model the
# effect per customer, and it suggests which variables could define business segments later.
def effect(sub):
    """Purchase rates in both groups, their difference and its standard error."""
    t = sub.loc[sub["treatment_flg"] == 1, "target"]
    c = sub.loc[sub["treatment_flg"] == 0, "target"]
    diff = t.mean() - c.mean()
    se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    return len(sub), c.mean(), t.mean(), diff, se


def effect_table(data, group_col):
    rows = []
    for group, sub in data.groupby(group_col, observed=True):
        n, control, treated_rate, diff, se = effect(sub)
        rows.append({"tier": str(group), "n": n, "control_%": control * 100, "treated_%": treated_rate * 100,
                     "effect_pp": diff * 100, "ci_low": (diff - 1.96 * se) * 100, "ci_high": (diff + 1.96 * se) * 100,
                     "se": se})
    return pd.DataFrame(rows)


def cochran_q(table):
    """Q test: is the effect the same in all tiers?  (weights 1 / se^2, chi-square with tiers - 1 df)"""
    d = table["effect_pp"].to_numpy() / 100
    w = 1 / table["se"].to_numpy() ** 2
    q = float((w * (d - (w * d).sum() / w.sum()) ** 2).sum())
    dof = len(table) - 1
    return q, dof, chi2.sf(q, dof)


print("\n=== 4. Effect of the message by purchase-behavior tier ===")
for name, label in [("n_receipts", "frequency (number of receipts)"),
                    ("total_spend", "monetary value (total spending)"),
                    ("recency_days", "recency (days since the last receipt; small = recent)")]:
    df["tier"] = pd.qcut(df[name], 4, duplicates="drop", precision=1)
    table = effect_table(df, "tier")
    q, dof, p = cochran_q(table)
    print(f"\n{label}")
    print(table.drop(columns="se").round(2).to_string(index=False))
    print(f"Same effect in all tiers?  Cochran Q = {q:.1f}, degrees of freedom = {dof}, p = {p:.4f}")

"""
Shared helpers for the budget-constrained targeting steps (09 and later).

This file is NOT run by itself. The steps import it:    from budget_utils import ...
It holds the pieces that every targeting step needs, so that all policies are selected and
evaluated in exactly the same way:
  - the assumed purchase value and contact cost (Section 2.4 of the thesis)
  - loading the 40,008 test customers with their scores and age group
  - selection rules: ranking by a score, and the linear program (LP) of Section 2.4
  - the inverse-probability-weighting (IPW) estimate of the purchase rate under a policy
  - the bootstrap that gives 95% intervals (the same idea as in step 08)

Important: the experiment data contain neither the value of a purchase nor the cost of a contact.
VALUE and COST are ASSUMPTIONS (Section 2.4), not results of the data.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

SEED = 42
N_BOOT = 1000

VALUE = 100.0                  # assumed value of one extra purchase (monetary units)
COST = 2.0                     # assumed cost of contacting one customer (monetary units)
BREAK_EVEN = COST / VALUE      # a contact pays off only if the uplift is above this (2%)

SCORES_FILE = "data/test_scores.csv.gz"
FEATURES_FILE = "data/features.csv.gz"
AGE_BINS = [17, 29, 39, 49, 59, 200]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60+"]


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def load_test_customers():
    """The 40,008 test customers: treatment, purchase, the scores of step 08 and the age group.
    Customers with a missing age form their own group "unknown" (1.6% of the customers)."""
    scores = pd.read_csv(SCORES_FILE, dtype={"client_id": str})
    ages = pd.read_csv(FEATURES_FILE, dtype={"client_id": str}, usecols=["client_id", "age"])
    df = scores.merge(ages, on="client_id", how="left")
    group = pd.cut(df["age"], AGE_BINS, labels=AGE_LABELS).astype(object)
    df["age_group"] = group.fillna("unknown")
    return df


# ----------------------------------------------------------------------------------------
# Selection rules
# ----------------------------------------------------------------------------------------
def rank_policy(score, max_contacts, only_above=None):
    """Contact the customers with the highest score, at most max_contacts of them.
    If only_above is given, customers whose score is not above it are never contacted
    (for the uplift ranking this is the break-even uplift c / v).
    Returns a 0/1 array: 1 = contact."""
    order = np.argsort(-score, kind="stable")[: int(max_contacts)]
    if only_above is not None:
        order = order[score[order] > only_above]
    decision = np.zeros(len(score), dtype=int)
    decision[order] = 1
    return decision


def solve_selection(uplift, budget, group=None, group_limit=None, value=VALUE, cost=COST):
    """The linear program of Section 2.4 (relaxation 0 <= x <= 1):

        maximize   sum_i (value * uplift_i - cost) * x_i
        subject to cost * sum_i x_i <= budget                      (budget)
                   sum_{i in group g} x_i <= group_limit[g]        (optional segment limits)

    Returns (x, shadow_prices). x is the contact decision per customer. The constraint matrix of
    this model has a nested structure (groups inside the total), so the LP optimum is 0/1 except for at most one
    customer when the budget is not a whole number of contacts; the code checks this and rounds that customer down.
    shadow_prices['budget'] is the extra profit from one extra monetary unit of budget;
    shadow_prices[g] is the extra profit from one extra contact allowed in group g.
    value and cost default to the reference assumptions; the sensitivity analysis (step 11) changes them."""
    n = len(uplift)
    profit = value * np.asarray(uplift) - cost          # incremental profit if customer i is contacted
    rows = [csr_matrix(np.full((1, n), cost))]
    rhs = [float(budget)]
    names = ["budget"]
    if group is not None:
        group = np.asarray(group)
        for g, limit in group_limit.items():
            rows.append(csr_matrix((group == g).astype(float).reshape(1, n)))
            rhs.append(float(limit))
            names.append(g)
    result = linprog(-profit, A_ub=vstack(rows), b_ub=rhs, bounds=(0, 1), method="highs")
    assert result.status == 0, result.message
    x = result.x
    # With a budget that is not a whole number of contacts (for example 16,000 / 3), the LP optimum has one
    # fractional customer. A fractional value is not a contact list, so it is rounded down (not contacted).
    fractional = np.abs(x - np.round(x)) > 1e-6
    assert fractional.sum() <= 1, "LP optimum has more than one fractional customer"
    x = np.where(fractional, 0.0, x)
    shadow = {name: float(-m) for name, m in zip(names, result.ineqlin.marginals)}
    return np.round(x).astype(int), shadow


# ----------------------------------------------------------------------------------------
# Evaluation: inverse-probability weighting (IPW)
# ----------------------------------------------------------------------------------------
class PolicyEvaluator:
    """Estimates the purchase rate that a policy would have produced.

    The test customers were randomly assigned to treatment (contact) or control. A policy says
    'contact' or 'do not contact' for every customer. Only the customers whose ACTUAL treatment
    agrees with the policy are informative: in the group the policy contacts, the treated customers
    show what would happen under contact; in the group it does not contact, the control customers
    show what would happen without contact. Each informative customer is weighted by the inverse of
    the probability of that treatment, and the weights are normalized so that they add up to the group
    size (so the estimate is the purchase rate of the informative customers, scaled to the whole group).
    Because the assignment was randomized, this estimates the purchase rate under the policy (Section 2.6).
    The normalization makes the estimate the same kind of number as the Qini curve of step 08."""

    def __init__(self, treatment, purchase):
        self.t = np.asarray(treatment)
        self.y = np.asarray(purchase)
        self.n = len(self.t)

    def rates(self, decisions, counts=None):
        """decisions: 0/1 matrix (customers x policies), 1 = contact.
        counts: how often each customer is in the sample; all ones = the real test data,
        a bootstrap resample otherwise. Returns the estimated purchase rate under each policy."""
        c = np.ones(self.n) if counts is None else counts
        contact, no_contact = decisions, 1 - decisions
        treated, control = c * self.t, c * (1 - self.t)
        group1, treated1, purchases1 = c @ contact, treated @ contact, (treated * self.y) @ contact
        group0, control0, purchases0 = c @ no_contact, control @ no_contact, (control * self.y) @ no_contact
        with np.errstate(divide="ignore", invalid="ignore"):
            part1 = np.where(treated1 > 0, group1 * purchases1 / treated1, 0.0)
            part0 = np.where(control0 > 0, group0 * purchases0 / control0, 0.0)
        return (part1 + part0) / c.sum()

    def profit_per_1000(self, rate, rate_no_contact, n_contacts, value=VALUE, cost=COST):
        """Incremental profit per 1,000 customers against no contact:
        extra purchases * value - contacts * cost."""
        return 1000 * (value * (rate - rate_no_contact) - cost * n_contacts / self.n)


def bootstrap_rates(evaluator, decisions, n_boot=N_BOOT, seed=SEED):
    """Resample the test customers with replacement n_boot times and estimate the purchase rate of
    every policy in every resample, shape (n_boot, n_policies). All policies use the same
    resamples, so differences between policies are paired."""
    rng = np.random.default_rng(seed)
    n = evaluator.n
    rates = np.empty((n_boot, decisions.shape[1]))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        rates[b] = evaluator.rates(decisions, counts)
    return rates


def interval(values):
    """95% interval = the middle 95% of the bootstrap values."""
    return np.percentile(values, [2.5, 97.5])

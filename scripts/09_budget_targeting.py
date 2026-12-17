"""
Step 09 - Budget-constrained customer selection and evaluation on the test customers (Section 3.2).

Question: with a limited budget, whom should we contact, and how much profit does each way of
choosing customers bring?  The primary uplift model of step 08 (S-learner with logistic regression)
gives every test customer an estimated uplift. Four ways of choosing customers are compared with the
SAME budget:
  - random selection           : contact customers in a random order
  - response-probability rank  : contact the customers most likely to buy (ignores the treatment)
  - uplift ranking             : contact the customers with the highest estimated uplift, but only
                                 those whose uplift is above the break-even value c / v
  - uplift ranking + segment limit : the same, but no age group may get more than 40% of the contacts
                                 (an illustrative operational rule, solved with the linear program)
Two references are added: no contact (the baseline) and contact all customers (not feasible within
the budget, shown only for comparison).

The policies are evaluated on the test customers with inverse-probability weighting (IPW), see
budget_utils.py (the weights are normalized, so the estimates match the Qini curve of step 08). The value of a purchase (100) and the cost of a contact (2) are ASSUMPTIONS, not data.

Run from the project folder:   python scripts/09_budget_targeting.py
Needs data/test_scores.csv.gz (step 08) and data/features.csv.gz (for the age group).
Writes reports/tables/budget_targeting_results.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_utils import (BREAK_EVEN, COST, VALUE, PolicyEvaluator, bootstrap_rates,
                          interval, load_test_customers, rank_policy, solve_selection)

BUDGET = 16000            # reference budget in monetary units: 16,000 / 2 = 8,000 contacts (about 20%)
SEGMENT_SHARE = 0.40      # segment limit: at most 40% of the contacts for any one age group
UPLIFT_SCORE = "score_s_learner_lr"     # the primary model of step 08

df = load_test_customers()
n = len(df)
max_contacts = int(BUDGET / COST)
uplift = df[UPLIFT_SCORE].to_numpy()
print(f"{n:,} test customers, budget {BUDGET:,} = at most {max_contacts:,} contacts "
      f"({max_contacts / n:.1%} of the customers)")
print(f"value of a purchase v = {VALUE:.0f}, cost of a contact c = {COST:.0f}, "
      f"break-even uplift c/v = {BREAK_EVEN:.1%}")

# ----------------------------------------------------------------------------------------
# 1. Choose the customers
# ----------------------------------------------------------------------------------------
# Uplift ranking from the linear program (budget constraint only).
x_lp, shadow = solve_selection(uplift, BUDGET)

# Check of Section 2.4: with only the budget constraint, the LP picks exactly the customers that the
# simple rule "highest uplift first, while uplift > c/v and budget is left" picks.
x_greedy = rank_policy(uplift, max_contacts, only_above=BREAK_EVEN)
print(f"\nLP and simple ranking select the same customers: {np.array_equal(x_lp, x_greedy)} "
      f"({x_lp.sum():,} contacts)")
print(f"shadow price of the budget: {shadow['budget']:.4f} extra profit per extra monetary unit of budget")

# Uplift ranking with a segment limit: every age group may get at most 40% of the contacts.
groups = df["age_group"].to_numpy()
limit = int(SEGMENT_SHARE * max_contacts)
x_seg, shadow_seg = solve_selection(uplift, BUDGET, groups, {g: limit for g in sorted(set(groups))})

policies = {
    "No contact": np.zeros(n, dtype=int),
    "Random selection": rank_policy(df["score_random"].to_numpy(), max_contacts),
    "Response-probability ranking": rank_policy(df["score_response"].to_numpy(), max_contacts),
    "Uplift ranking": x_lp,
    "Uplift ranking with segment limit": x_seg,
    "Contact all (not feasible within the budget)": np.ones(n, dtype=int),
}

# Which age groups are contacted? The segment limit moves contacts away from the oldest customers.
mix = pd.DataFrame({
    "customers": pd.Series(groups).value_counts(normalize=True),
    "uplift ranking": pd.Series(groups[x_lp == 1]).value_counts(normalize=True),
    "with segment limit": pd.Series(groups[x_seg == 1]).value_counts(normalize=True),
}).reindex(["18-29", "30-39", "40-49", "50-59", "60+", "unknown"]).fillna(0)
print("\nShare of contacts by age group (a segment limit of 40% binds where a share is 40%):")
print((100 * mix).round(1).to_string())
print("shadow prices of the segment limits (extra profit per extra contact allowed):")
print({g: round(v, 3) for g, v in shadow_seg.items() if v > 1e-9 and g != "budget"})

# ----------------------------------------------------------------------------------------
# 2. Evaluate every policy on the test customers (IPW) with 95% bootstrap intervals
# ----------------------------------------------------------------------------------------
ev = PolicyEvaluator(df["treatment_flg"], df["target"])
names = list(policies)
decisions = np.column_stack(list(policies.values()))
rates = ev.rates(decisions)                             # estimated purchase rate under each policy
boot = bootstrap_rates(ev, decisions)                   # (1000 resamples, policies)
none = names.index("No contact")
contacts = decisions.sum(axis=0)

rows = []
for k, name in enumerate(names):
    extra = 1000 * (boot[:, k] - boot[:, none])         # extra purchases per 1,000 customers
    profit = ev.profit_per_1000(boot[:, k], boot[:, none], contacts[k])
    est_extra = 1000 * (rates[k] - rates[none])
    est_profit = ev.profit_per_1000(rates[k], rates[none], contacts[k])
    # What the uplift model itself expects from the chosen customers (model scores, no test outcomes).
    expected = 1000 * (VALUE * uplift[policies[name] == 1].sum() - COST * contacts[k]) / n
    rows.append({
        "policy": name, "contacts": int(contacts[k]), "share_contacted": contacts[k] / n,
        "cost": COST * contacts[k],
        "extra_purchases_per_1000": est_extra, "extra_low": interval(extra)[0], "extra_high": interval(extra)[1],
        "profit_per_1000": est_profit, "profit_low": interval(profit)[0], "profit_high": interval(profit)[1],
        "profit_expected_by_model_per_1000": expected if "Uplift" in name else np.nan,
    })
table = pd.DataFrame(rows)
Path("reports/tables").mkdir(parents=True, exist_ok=True)
table.to_csv("reports/tables/budget_targeting_results.csv", index=False)

print("\n=== Policies at the reference budget (per 1,000 test customers, vs no contact; 95% intervals) ===")
for r in rows:
    print(f"{r['policy']:<46} contacts {r['contacts']:>6,} ({r['share_contacted']:.0%})  "
          f"extra purchases {r['extra_purchases_per_1000']:6.1f} [{r['extra_low']:6.1f}, {r['extra_high']:6.1f}]  "
          f"profit {r['profit_per_1000']:7.0f} [{r['profit_low']:7.0f}, {r['profit_high']:7.0f}]"
          + (f"  model expected {r['profit_expected_by_model_per_1000']:.0f}" if r['profit_expected_by_model_per_1000'] == r['profit_expected_by_model_per_1000'] else ""))
# How to read: 'extra purchases' are purchases caused by the contact (IPW estimate, not all purchases);
# profit = extra purchases * 100 - contacts * 2, per 1,000 test customers. A negative profit means that
# the contact costs more than the extra purchases it causes. 'model expected' is what the uplift model
# itself predicts for its chosen customers; the gap to the IPW estimate shows how much the model's
# own estimate can be trusted.

# Paired differences of the uplift ranking against the other policies (same resamples).
print("\n=== Profit of uplift ranking minus another policy (per 1,000 customers; paired 95% interval) ===")
up = names.index("Uplift ranking")
for other in ["Random selection", "Response-probability ranking", "Uplift ranking with segment limit", "No contact"]:
    k = names.index(other)
    diff = (ev.profit_per_1000(boot[:, up], boot[:, none], contacts[up])
            - ev.profit_per_1000(boot[:, k], boot[:, none], contacts[k]))
    est = (ev.profit_per_1000(rates[up], rates[none], contacts[up])
           - ev.profit_per_1000(rates[k], rates[none], contacts[k]))
    print(f"vs {other:<36} {est:7.0f}  [{interval(diff)[0]:7.0f}, {interval(diff)[1]:7.0f}]")

# Without a budget limit the uplift ranking would contact every customer above the break-even uplift.
n_profitable = int((uplift > BREAK_EVEN).sum())
print(f"\nCustomers with estimated uplift above {BREAK_EVEN:.0%}: {n_profitable:,} ({n_profitable / n:.1%}); "
      f"contacting all of them costs {COST * n_profitable:,.0f}, so the budget of {BUDGET:,} is binding.")
print("Saved reports/tables/budget_targeting_results.csv")

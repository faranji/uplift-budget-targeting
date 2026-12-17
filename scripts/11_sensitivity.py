"""
Step 11 - Parametric sensitivity analysis of the budget-constrained selection (Section 3.3).

Step 09 used one budget (16,000), one purchase value (v = 100) and one contact cost (c = 2). These
numbers are assumptions, so this step shows how the answer changes when they change:
  Part 1  Budget: from 0 up to the amount needed to contact every customer. For each budget, the
          uplift ranking, random selection and the response-probability ranking are evaluated, and the
          shadow price of the budget (extra profit from one more monetary unit of budget) is recorded.
  Part 2  Contact cost and purchase value: v and c are varied around the reference case. The selection is
          solved again for each scenario, once without a budget limit and once with the reference budget.
          Only the break-even uplift c / v decides who is worth contacting when there is no budget limit.

The policies are chosen from the scores of the primary model only and evaluated on the test customers
with inverse-probability weighting, with 95% bootstrap intervals (see budget_utils.py).
All numbers are scenario calculations under assumed v and c, not measured financial returns.

Run from the project folder:   python scripts/11_sensitivity.py
Needs data/test_scores.csv.gz (step 08). Writes reports/tables/budget_curve.csv,
reports/tables/scenario_results.csv and reports/figures/profit_by_budget.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_utils import (BREAK_EVEN, COST, VALUE, PolicyEvaluator, bootstrap_rates, interval,
                          load_test_customers, rank_policy, solve_selection)

UPLIFT_SCORE = "score_s_learner_lr"          # the primary model of step 08
REFERENCE_BUDGET = 16000
SCENARIOS = [(100, 2), (100, 1), (100, 3), (100, 4), (50, 2), (150, 2), (200, 2)]   # (v, c)

df = load_test_customers()
n = len(df)
uplift = df[UPLIFT_SCORE].to_numpy()
n_profitable = int((uplift > BREAK_EVEN).sum())
print(f"{n:,} test customers; {n_profitable:,} have an estimated uplift above the break-even {BREAK_EVEN:.0%}, "
      f"so the uplift ranking never needs a budget above {COST * n_profitable:,.0f}")

# ----------------------------------------------------------------------------------------
# Part 1: budget from 0 to "contact everyone"
# ----------------------------------------------------------------------------------------
contact_grid = sorted({0, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000,
                       22000, n_profitable, 24000, 28000, 32000, 36000, n})
columns, labels, shadow_prices = [np.zeros(n, dtype=int)], [("No contact", 0)], {}
for k in contact_grid:
    budget = COST * k
    x, shadow = solve_selection(uplift, budget)                      # uplift ranking = linear program
    columns.append(x); labels.append(("Uplift ranking", budget)); shadow_prices[budget] = shadow["budget"]
    columns.append(rank_policy(df["score_random"].to_numpy(), k)); labels.append(("Random selection", budget))
    columns.append(rank_policy(df["score_response"].to_numpy(), k)); labels.append(("Response-probability ranking", budget))

# ----------------------------------------------------------------------------------------
# Part 2: scenarios for v and c
# ----------------------------------------------------------------------------------------
scenario_columns = {}
for v, c in SCENARIOS:
    x_free, _ = solve_selection(uplift, c * n, value=v, cost=c)                 # no budget limit
    x_ref, _ = solve_selection(uplift, REFERENCE_BUDGET, value=v, cost=c)       # reference budget
    for name, x in (("free", x_free), ("budget", x_ref), ("all", np.ones(n, dtype=int))):
        columns.append(x); labels.append((f"scenario v={v} c={c} {name}", None))
        scenario_columns[(v, c, name)] = len(columns) - 1

# ----------------------------------------------------------------------------------------
# Evaluate everything with IPW and the bootstrap
# ----------------------------------------------------------------------------------------
decisions = np.column_stack(columns)
ev = PolicyEvaluator(df["treatment_flg"], df["target"])
rates = ev.rates(decisions)
boot = bootstrap_rates(ev, decisions)
contacts = decisions.sum(axis=0)

def profit(col, v=VALUE, c=COST):
    """Point estimate and 95% interval of the incremental profit per 1,000 customers (vs no contact)."""
    est = ev.profit_per_1000(rates[col], rates[0], contacts[col], v, c)
    draws = ev.profit_per_1000(boot[:, col], boot[:, 0], contacts[col], v, c)
    return est, *interval(draws)

curve_rows = []
for col, (name, budget) in enumerate(labels):
    if budget is None or col == 0:
        continue
    est, lo, hi = profit(col)
    curve_rows.append({"policy": name, "budget": budget, "contacts": int(contacts[col]), "profit_per_1000": est,
                       "profit_low": lo, "profit_high": hi,
                       "shadow_price": shadow_prices[budget] if name == "Uplift ranking" else np.nan})
curve = pd.DataFrame(curve_rows)
Path("reports/tables").mkdir(parents=True, exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)
curve.to_csv("reports/tables/budget_curve.csv", index=False)

print("\n=== Part 1: uplift ranking by budget (profit per 1,000 test customers vs no contact) ===")
up = curve[curve.policy == "Uplift ranking"]
for _, r in up.iterrows():
    print(f"budget {r.budget:>7,.0f}  contacts {r.contacts:>6,}  profit {r.profit_per_1000:7.0f} "
          f"[{r.profit_low:7.0f}, {r.profit_high:7.0f}]  shadow price {r.shadow_price:5.2f}")
best = up.loc[up.profit_per_1000.idxmax()]
print(f"Highest estimated profit: budget {best.budget:,.0f} ({best.contacts:,.0f} contacts), "
      f"{best.profit_per_1000:.0f} per 1,000 customers")
# How to read: the profit rises while the budget is binding and stops rising at the budget where the
# next customer is no longer worth contacting (uplift = c / v). The shadow price is the profit that
# one more monetary unit of budget would add; it falls as the budget grows and is 0 once the budget
# no longer binds. It holds only as long as the selected customers do not change basis, and the
# 0/1 model itself has no smooth marginal value (Section 2.5).
for name in ["Random selection", "Response-probability ranking"]:
    r = curve[(curve.policy == name) & (curve.budget == COST * n)].iloc[0]
    print(f"{name} with the budget for all customers: profit {r.profit_per_1000:.0f} per 1,000 customers")

# ----------------------------------------------------------------------------------------
# Scenario table
# ----------------------------------------------------------------------------------------
rows = []
for v, c in SCENARIOS:
    free, ref, allc = (scenario_columns[(v, c, k)] for k in ("free", "budget", "all"))
    pf, plo, phi = profit(free, v, c)
    pr, rlo, rhi = profit(ref, v, c)
    pa, alo, ahi = profit(allc, v, c)
    rows.append({"value": v, "cost": c, "break_even": c / v, "share_above_break_even": contacts[free] / n,
                 "contacts_free": int(contacts[free]), "profit_free": pf, "free_low": plo, "free_high": phi,
                 "contacts_budget": int(contacts[ref]), "profit_budget": pr, "budget_low": rlo, "budget_high": rhi,
                 "profit_contact_all": pa, "all_low": alo, "all_high": ahi})
scen = pd.DataFrame(rows)
scen.to_csv("reports/tables/scenario_results.csv", index=False)

print("\n=== Part 2: scenarios (profit per 1,000 test customers vs no contact) ===")
print("   v    c  c/v   no budget limit: contacts   profit [95% interval]      budget 16,000: contacts   profit [interval]      contact all")
for r in rows:
    print(f"{r['value']:>4} {r['cost']:>4} {r['break_even']:4.1%}  {r['contacts_free']:>14,}  {r['profit_free']:7.0f} "
          f"[{r['free_low']:6.0f},{r['free_high']:6.0f}]   {r['contacts_budget']:>14,}  {r['profit_budget']:7.0f} "
          f"[{r['budget_low']:6.0f},{r['budget_high']:6.0f}]   {r['profit_contact_all']:7.0f} [{r['all_low']:6.0f},{r['all_high']:6.0f}]")
# How to read: a higher cost or a lower purchase value raises c / v, so fewer customers are worth
# contacting. Two scenarios with the same c / v (v=100, c=4 and v=50, c=2) select the same customers
# without a budget limit; only the size of the profit differs. Contacting everyone loses money once
# c / v is above the average effect of 3.32%, while the uplift ranking can still be profitable.

# ----------------------------------------------------------------------------------------
# Figure: profit by budget and shadow price of the budget
# ----------------------------------------------------------------------------------------
ORANGE, GRAY, INK = "#E8693A", "#8A8A88", "#222222"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.5), dpi=300, gridspec_kw={"width_ratios": [1.45, 1]})
x_up = up.budget / 1000
ax1.fill_between(x_up, up.profit_low, up.profit_high, color=ORANGE, alpha=0.15, linewidth=0)
ax1.plot(x_up, up.profit_per_1000, color=ORANGE, lw=2.0, label="Uplift ranking (shaded: 95% interval)")
for name, style, color in (("Random selection", "--", "#555555"), ("Response-probability ranking", "-", GRAY)):
    d = curve[curve.policy == name]
    ax1.plot(d.budget / 1000, d.profit_per_1000, style, color=color, lw=1.3, label=name)
ax1.axhline(0, color=INK, lw=0.8)
ax1.axvline(REFERENCE_BUDGET / 1000, color="#999999", lw=0.9, ls=":")
ax1.set_xlim(0, 82); ax1.set_ylim(-450, 2400)
ax1.text(REFERENCE_BUDGET / 1000 + 0.8, 2250, "reference budget (16)", fontsize=6.5, color="#555555", va="top")
ax1.set_xlabel("Budget (thousand monetary units)", fontsize=8)
ax1.set_ylabel("Incremental profit per 1,000 customers", fontsize=8)
ax1.set_title("(a) Profit by budget", fontsize=8.5, loc="left")
ax2.step(x_up, up.shadow_price, where="post", color=ORANGE, lw=2.0)
ax2.axvline(REFERENCE_BUDGET / 1000, color="#999999", lw=0.9, ls=":")
ax2.set_xlim(0, 82); ax2.set_ylim(-0.2, 6.8)
ax2.set_xlabel("Budget (thousand monetary units)", fontsize=8)
ax2.set_ylabel("Profit per extra unit of budget", fontsize=8)
ax2.set_title("(b) Shadow price of the budget", fontsize=8.5, loc="left")
for ax in (ax1, ax2):
    ax.grid(axis="y", color="#E6E6E6", lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7.5)
handles, names = ax1.get_legend_handles_labels()
fig.legend(handles, names, loc="lower left", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.05, 0.0))
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig("reports/figures/profit_by_budget.png")
print("\nSaved reports/tables/budget_curve.csv, reports/tables/scenario_results.csv, reports/figures/profit_by_budget.png")

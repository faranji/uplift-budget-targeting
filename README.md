# Uplift Modeling + Linear Programming for Budget-Constrained Customer Targeting

Whom should a marketing campaign contact when the budget is limited? This project estimates each customer's *incremental* response to a campaign (uplift modeling), turns those estimates into a budget-constrained selection with linear programming, and checks how the selection changes with the budget, the contact cost and the value of a purchase.

**Thesis title:** An Uplift Modeling and Linear Programming-Based Approach for Optimal Customer Selection under Budget Constraints in Marketing Campaigns

Senior graduation project, Mathematical Engineering, Yıldız Technical University (YTÜ). Author: Simanur Hattapoğlu. Advisor: Prof. Dr. İnci Albayrak.

**Status (December 2026):** the whole pipeline is implemented and has been run on the X5 RetailHero data (steps 01 to 11 below). The result tables are in `reports/tables/` and the figures in `reports/figures/`.

---

## 1. Motivation

A response model answers "who is likely to buy?". A campaign decision needs a different answer: "who buys *because of* the campaign?". Some customers buy anyway, some never buy, and some may react negatively to being contacted. Contacting the first two groups wastes budget and contacting the third group destroys value.

Uplift modeling estimates the individual treatment effect

```
uplift(x) = P(Y = 1 | X = x, treated) - P(Y = 1 | X = x, control)
```

from data in which a control group received no communication. Given these estimates, a firm still has to decide whom to contact under a limited budget, and the best decision depends on parameters (budget, contact cost, value of a purchase) that are uncertain in practice. This project connects the estimation step and the decision step.

The effect is also not the same for everyone. In the X5 data, 60.3% of the customers who received no communication bought anyway, and the communication raised the purchase rate by 3.3 percentage points on average. The effect grows with age:

| Age band | n | Control % | Treated % | Effect (pp) | 95% CI |
|---|---|---|---|---|---|
| 18–29 | 29,223 | 58.10 | 59.42 | +1.32 | [0.19, 2.44] |
| 30–39 | 44,682 | 59.28 | 61.64 | +2.37 | [1.46, 3.27] |
| 40–49 | 38,468 | 59.45 | 62.06 | +2.60 | [1.63, 3.58] |
| 50–59 | 35,610 | 60.51 | 64.67 | +4.16 | [3.16, 5.17] |
| 60+ | 48,775 | 63.59 | 68.89 | +5.31 | [4.47, 6.14] |

The effects differ across age bands (Cochran's Q = 42.7, p < 0.001). Older customers also buy more without any communication, so ranking by purchase probability and ranking by uplift are not the same thing. (Output of step 01; 3,281 customers with a missing or implausible age are not in this table.)

## 2. Research questions

- **RQ1 (modeling).** How do the main uplift approaches (two-model, S-learner, class transformation, X-learner and an uplift random forest) compare when hyperparameters are tuned on an uplift metric and the models are evaluated with nested, stratified cross-validation and a held-out test set?
- **RQ2 (decision).** How much does a budget-constrained selection improve the expected incremental profit over simple policies (random selection, contacting everyone, ranking by response probability)?
- **RQ3 (sensitivity).** How do the optimal profit, the selected customers and the shadow price of the budget change as the budget, the contact cost and the value of a purchase vary?

## 3. Main results

All numbers are on the 40,008 test customers, which were used once, after the models were chosen. Intervals are 95% bootstrap intervals (1,000 resamples of the test customers).

**Uplift models** (Qini coefficient = extra purchases per 1,000 customers, compared with contacting customers in random order; uplift in the top 10% = purchase-rate difference between treated and control customers among the 10% with the highest scores, in percentage points)

| Ranking | Qini coefficient | Uplift in top 10% (pp) |
|---|---|---|
| S-learner + logistic regression (primary, chosen by cross-validation) | 5.8 [2.9, 8.5] | 7.9 [5.1, 11.3] |
| S-learner + gradient boosting (highest on the test set) | 6.6 [3.9, 9.4] | 8.6 [5.5, 11.5] |
| Random order (reference) | −0.6 [−3.4, 2.1] | 2.9 [−0.3, 6.0] |
| Response model, ignores the treatment (reference) | −4.1 [−6.8, −1.5] | 1.1 [−0.3, 2.4] |

Nine uplift models were compared (full table: `reports/tables/test_results.csv`). Their intervals overlap, so the data do not show that one is better than another. The primary model was fixed by the cross-validation Qini coefficient before the test set was used and was not changed afterwards.

**Budget-constrained selection** (reference budget 16,000 = 8,000 contacts = 20% of the test customers; value of a purchase 100 and contact cost 2 are assumptions; all numbers per 1,000 customers, compared with contacting nobody)

| Policy | Extra purchases | Profit |
|---|---|---|
| Uplift ranking (linear program) | 13.1 [8.6, 17.5] | 909 [459, 1,353] |
| Uplift ranking, at most 40% of the contacts per age group | 13.0 [8.5, 17.7] | 903 [452, 1,369] |
| Random selection | 7.7 [3.2, 11.9] | 369 [−81, 794] |
| Response-probability ranking | 3.4 [0.6, 6.4] | −57 [−338, 238] |
| Contact everyone (budget 80,016, not feasible within the reference budget) | 33.2 [23.7, 42.8] | 1,324 [368, 2,282] |

Without a budget limit, only customers whose estimated uplift is above the break-even value c / v = 2% are worth contacting (22,581 of 40,008 customers). At the reference budget, one more unit of budget would add about 1.28 units of profit (shadow price), and the shadow price reaches 0 at a budget of 45,162, which is enough to contact all customers above break-even. Scenarios with other values of v and c are in `reports/tables/scenario_results.csv`.

The profit numbers are scenario calculations under assumed v and c, not measured financial returns. The intervals are wide.

## 4. Repository layout

```
scripts/          numbered steps (01 to 11, there is no step 10) and three helper modules
reports/tables/   result tables (CSV, JSON)
reports/figures/  figures
archive/          an earlier exploration on the Hillstrom data (not used in the thesis results)
requirements.txt  Python packages
data/             not in git (see section 5)
```

| Step | Script | What it does | Main output |
|---|---|---|---|
| 01 | `01_x5_experiment_check.py` | Size of the effect, effect by age and gender, check that the two groups are comparable | `reports/figures/x5_age_band_effect.png` |
| 02 | `02_purchases_overview.py` | First look at the 45.8 million purchase rows (DuckDB) | printed |
| 03 | `03_build_features.py` | One row per customer: age, gender, card age and purchase-history variables | `data/features.csv.gz` |
| 04 | `04_feature_balance_check.py` | Balance of all variables between treated and control customers | printed |
| 05 | `05_split_and_baselines.py` | Fixed 80/20 split, random and response baselines, first Qini curves | `data/split.csv.gz`, `reports/figures/qini_baselines.png` |
| 06 | `06_uplift_methods.py` | The uplift methods with default settings, same folds | `reports/tables/qini_cv_results.csv`, `reports/figures/qini_methods.png` |
| 07 | `07_tune_nested_cv.py` | Optuna tuning inside nested cross-validation (5 outer, 3 inner folds) | `reports/tables/nested_cv_results.csv`, `reports/figures/qini_tuned.png` |
| 08 | `08_final_test.py` | Tunes on the whole training set and scores the test set once | `reports/tables/test_results.csv`, `final_settings.json`, `reports/figures/qini_test.png`, `data/test_scores.csv.gz` |
| 09 | `09_budget_targeting.py` | Budget-constrained selection at the reference budget and comparison with simple policies | `reports/tables/budget_targeting_results.csv` |
| 11 | `11_sensitivity.py` | Sensitivity to the budget, the contact cost and the value of a purchase | `reports/tables/budget_curve.csv`, `scenario_results.csv`, `reports/figures/profit_by_budget.png` |

Helper modules (not run by themselves): `uplift_utils.py` (folds, Qini functions), `uplift_methods.py` (the methods and their search spaces), `budget_utils.py` (linear program, evaluation of policies, bootstrap).

## 5. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # on a Mac, causalml needs: brew install libomp
```

**Data.** X5 RetailHero (X5 Retail Group, uplift modeling contest, 2019): `uplift_train.csv.gz`, `clients.csv.gz` and `purchases.csv.gz` go into `data/`. The download command for `purchases.csv.gz` is in `scripts/02_purchases_overview.py`; the files are also the ones that scikit-uplift downloads with `fetch_x5`. The data are not committed (`data/` is ignored by git). `data` can also be a symlink to a folder outside the repository.

Run the steps in order from the repository root, for example `python scripts/01_x5_experiment_check.py`. Run times from the script headers: step 03 a few minutes, step 06 10 to 20 minutes, step 07 one to two hours (`python scripts/07_tune_nested_cv.py quick` is a short test run), step 08 20 to 40 minutes, step 11 a few minutes. All random seeds are fixed (42).

Steps 01 to 08 are the modeling part. Steps 09 and 11 only need `data/test_scores.csv.gz` (from step 08) and `data/features.csv.gz` (for the age group).

## 6. Methods

**Data.** 200,039 customers from one campaign experiment: `treatment_flg` (communication sent or not), `target` (purchase afterwards), age, gender, card dates, and 45.8 million rows of purchase history from before the campaign. Control customers bought at a rate of 60.33% and treated customers at 63.65%, an average effect of +3.32 percentage points (95% CI 2.90 to 3.75).

- Treatment share is 0.500 and the covariates are balanced between the groups. A classifier that predicts the treatment from the covariates reaches an AUC of about 0.52. The signal comes from `first_redeem_date` alone, so **that column is not used as a feature**.
- Age is valid only between 18 and 90. Missing or implausible ages are set to missing.
- The documentation of the data does not state the channel, the purchase window or how customers were assigned to the groups, so randomization is checked empirically and reported as a limitation.
- Costs and values are not in the data. The contact cost (2) and the value of a purchase (100) are explicit assumptions and are varied in the sensitivity analysis.

**Uplift models** (single treatment, binary purchase outcome)

1. Two-model approach (separate models for treated and control, T-learner)
2. S-learner (one model with the treatment indicator as a feature)
3. Class transformation (Jaśkowski and Jaroszewicz)
4. X-learner (Künzel et al.), implemented by hand; its second stage uses Ridge regression or gradient boosting regression
5. Uplift random forest (`UpliftRandomForestClassifier` from causalml, KL divergence as split criterion)

Methods 1 to 4 are fitted with two base learners, logistic regression and gradient boosting (scikit-learn `HistGradientBoostingClassifier`), which gives eight models; the forest is the ninth. Hyperparameters are tuned with Optuna on the Qini coefficient.

**Evaluation**

- Stratified 80/20 split (160,031 training and 40,008 test customers), stratified on treatment and outcome.
- Nested cross-validation on the training part (5 outer folds, 3 inner folds). Tuning happens only in the inner loop. The outer folds give the cross-validation Qini coefficient that is used to choose the primary model.
- The test set is scored once. Qini coefficient, uplift in the top 10% and 20%, with 95% bootstrap intervals.
- Policy value: incremental purchases and profit of each selection rule on the test set, estimated by inverse-probability weighting with normalized weights, and a bootstrap interval. Paired differences between policies use the same resamples.

**Decision layer (linear programming)**

For customer `i` with estimated uplift `τ_i`, value of a purchase `v`, contact cost `c` and selection variable `x_i ∈ [0, 1]`:

```
maximize    Σ_i (v·τ_i − c) · x_i
subject to  Σ_i c · x_i      ≤ B        (budget)
            Σ_{i ∈ g} x_i    ≤ L_g      (optional limit for customer group g)
            0 ≤ x_i ≤ 1
```

It is solved with SciPy `linprog` (HiGHS). With only the budget constraint, the solution is to rank customers by estimated uplift and contact from the top until the budget is used or the estimated uplift falls below c / v. The group limits (here: at most 40% of the contacts in any one age group) change the solution, and the sensitivity analysis solves the problem for many budgets, costs and values. The shadow price of the budget is read from the HiGHS solution (`res.ineqlin.marginals`).

## 7. Assumptions and limitations

- The contact cost and the value of a purchase are assumptions. No data set provides them, so the conclusions hold for the tested ranges.
- The assignment mechanism of X5 is not documented. Balance between the groups is checked empirically, which cannot rule out all differences in unobserved variables.
- The data cover a single campaign and a single treatment. Results may not carry over to other channels, periods or treatments.
- The uplift models cannot be separated statistically on 40,008 test customers, and the profit intervals are wide.
- The LP treats estimated uplifts as known. In reality they are noisy, and the selection inherits that noise. The scores are used to rank customers; the profit the model itself expects at the reference budget (851 per 1,000 customers) is lower than the weighted estimate from the test data (909).
- The limit of 40% of the contacts per age group is an illustrative operational rule. It is not derived from the data.
- Customers are assumed not to influence each other (no interference between units).

## 8. Relation to related work

| Work | What it does | What this project adds |
|---|---|---|
| Gutierrez & Gérardy (2017) | Reviews causal inference and uplift modeling; compares approaches on simulated data with a single split and no costs. | Real campaign data, tuned models, nested cross-validation, and a decision layer with costs and a budget. |
| Verbeke et al. (2012) | Profit-driven evaluation of churn models (maximum profit criterion), targeting by churn probability. | Targets by *incremental* effect, and optimizes the whole selected set under a budget instead of choosing a single cut-off. |
| Zhao & Harinen (2019); Goldenberg et al. (2020); Sun et al. (2024) | Allocation of treatments under costs, ROI or budget limits (several treatments, knapsack and ILP formulations). | An open, reproducible pipeline on a public data set, and a sensitivity analysis of the decision with respect to the budget, the cost and the value of a purchase. |
| Temelcan Ergenecosar et al. (2026) | Simplex-based algorithms for parametric linear programs (uncertain costs, left- or right-hand sides). | Applies parametric LP ideas (right-hand-side budget, shadow price) to the customer selection problem. |

An earlier project, [causal-crm-uplift-modeling](https://github.com/faranji/causal-crm-uplift-modeling), built a three-arm two-model pipeline on the Hillstrom e-mail data (single 70/30 split, Qini curves, `visit` as the outcome). This thesis changes both the data and the question: from "can customers be ranked by uplift?" to "which customers should a limited budget buy, and how stable is that decision?". My first exploration on Hillstrom is kept in [`archive/`](archive/) for reference only.

## 9. References

- Ascarza, E. (2018). Retention futility: Targeting high-risk customers might be ineffective. *Journal of Marketing Research*, 55(1), 80–98.
- Bertsimas, D., & Tsitsiklis, J. N. (1997). *Introduction to Linear Optimization*. Athena Scientific.
- Bokelmann, B., & Lessmann, S. (2022). Improving uplift model evaluation on RCT data. arXiv:2210.02152.
- Devriendt, F., Moldovan, D., & Verbeke, W. (2018). A literature survey and experimental evaluation of the state-of-the-art in uplift modeling. *Big Data*, 6(1), 13–41.
- Diemert, E., Betlei, A., et al. (2021). A large scale benchmark for individual treatment effect prediction and uplift modeling. arXiv:2111.10106.
- Goldenberg, D., Albert, J., et al. (2020). Free lunch! Retrospective uplift modeling for dynamic promotions recommendation within ROI constraints. *RecSys 2020*, 486–491.
- Gutierrez, P., & Gérardy, J.-Y. (2017). Causal inference and uplift modeling: A review of the literature. *JMLR: Workshop and Conference Proceedings*, 67, 1–13.
- Hillstrom, K. (2008). The MineThatData e-mail analytics and data mining challenge. MineThatData blog.
- Hitsch, G. J., Misra, S., & Zhang, W. (2024). Heterogeneous treatment effects and optimal targeting policy evaluation. *Quantitative Marketing and Economics*, 22(2), 115–168.
- Jaśkowski, M., & Jaroszewicz, S. (2012). Uplift modeling for clinical trial data. *ICML Workshop on Clinical Data Analysis*.
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 116(10), 4156–4165.
- Panagopoulos, G., Malitesta, D., et al. (2024). Uplift modeling under limited supervision. arXiv:2403.19289.
- Radcliffe, N. J. (2007). Using control groups to target on predicted lift. *Direct Marketing Analytics Journal*.
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology*, 66(5), 688–701.
- Rzepakowski, P., & Jaroszewicz, S. (2012). Decision trees for uplift modeling with single and multiple treatments. *Knowledge and Information Systems*, 32(2), 303–327.
- Sun, Z., Yang, H., et al. (2024). End-to-end cost-effective incentive recommendation under budget constraint with uplift modeling. arXiv:2408.11623.
- Temelcan Ergenecosar, G., Kocken, H. G., Albayrak, I., & Sivri, M. (2026). Solution to the single parametric linear programming problems via simplex-based algorithms: handling the uncertainties in costs, left or right-hand sides. *Croatian Operational Research Review*, 17(1), 29–40.
- Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1), 211–229.
- Wager, S., & Athey, S. (2018). Estimation and inference of heterogeneous treatment effects using random forests. *Journal of the American Statistical Association*, 113(523), 1228–1242.
- X5 Retail Group (2019). X5 RetailHero uplift modeling contest data. RetailHero Hackathon, Open Data Science.
- Zhao, Z., & Harinen, T. (2019). Uplift modeling for multiple treatments with cost optimization. *IEEE DSAA 2019*. arXiv:1908.05372.

This list contains the sources behind the design of the code. The full reference list is in the thesis.

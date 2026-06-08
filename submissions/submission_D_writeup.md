# Deliverable D — Technical Writeup

**Team:** rluthfan

---

## 1. Problem Framing & Assumptions Violated

**Selection bias (MNAR).** `prior_decision` is binary: only the 60.6% of training applicants who were previously approved have observed outcomes. The 39.4% declined applicants are structurally missing — not missing at random — so a model trained only on labelled rows learns P(default | approved, X), not P(default | X). Every standard supervised-learning assumption about i.i.d. labelled data is violated.

**Temporal non-stationarity.** The dataset spans 13 cohort weeks. Default rate rises from ~17.5% in training to ~20.6% in validation, and feature distributions shift across time. Cross-validation must respect time order; random splits leak future information.

**Informative censoring.** `days_to_full_repayment` is missing for 50% of rows and `days_to_default` for 89% — not because the event did not occur, but because loans were still live at observation cutoff. A survival model is required; a binary classifier alone ignores timing.

**Class imbalance and dependent features.** Default rate is 17.5%. Several features (`requested_amount_to_observed_revenue`, `invoice_payment_delinquency_rate`) are computed ratios that would change mechanically if a component feature were intervened upon — a complication for counterfactual queries.

---

## 2. Methodology

### Feature Engineering & WoE Pipeline

`SMBFeatureEngineer` adds bank-feed null indicators and ratio features. `SMBWoEPipeline` then wraps `optbinning.BinningProcess(metric='woe')`: supervised optimal binning followed by Weight-of-Evidence encoding for all 34 numeric/integer-encoded features. Features with Information Value < 0.02 are dropped; 28 of 43 engineered features pass. WoE encoding makes monotone-relationship assumptions explicit, handles missing values cleanly, and is standard for credit risk scorecard development.

### Reject Inference

`PropensityModel` fits a logistic regression on all 85,340 training rows to estimate P(approved | X). IPW weights `w_i = 1 / p(approved | X_i)` are then applied to the 51,722 labelled rows during LightGBM training, reweighting the observed sample to represent the full applicant population.

### PD Model (Deliverable A)

`StepwiseFeatureSelector` (mlxtend, forward selection, `TimeSeriesSplit(3)`, AUC scorer) reduces from the top 20 IV features to **11 final features**. `LGBMClassifier` (400 trees, lr=0.03, `class_weight='balanced'`) is trained with IPW weights. **Val performance: Gini=0.499, AUC=0.750, KS=0.370.** Isotonic calibration on the first 80% of the validation labelled set gives mean PD=0.206 vs actual DR=0.206.

**Approval policy** maximises E[NPV] per loan. Break-even PD threshold = NPV_repaid / (NPV_repaid − NPV_default), where NPV_default uses recovery scaled as `avg_recovery_rate × amount` (9.14% from training data) rather than a flat dollar amount — the flat-dollar form breaks for small loans because fixed recovery can exceed principal loss. Overall approval rate: 79.2%; val realised portfolio NPV: **$3.76M**, mean NPV/loan: **$1,673**.

### Survival Model (Deliverable B)

`WeibullAFTFitter` (penalizer=0.1) is fitted on approved labelled training rows with `duration = days_to_default` (for defaults) or `days_to_full_repayment` (for repaid, capped at 60 days), `event = default_flag`. **Val C-index: 0.788** (vs Cox PH 0.787; Weibull chosen for smooth parametric CDR curves). CDR grid: for each of 13 cohort weeks and 13 loan-age weeks, mean `1 − S(7a | X)` is computed over approved applicants, with `np.maximum.accumulate` enforcing monotonicity. Bootstrap CI (N=200 resamples per cohort) gives tight intervals (mean width 1.5% at week 13).

### Counterfactual Engine (Deliverable C)

For each query `(applicant_id, feature_name, intervention_value)`: the applicant's raw feature row is retrieved, the target feature is set to the intervention value, and the full pipeline is re-run (WoE binning → LightGBM → isotonic calibration). This implements a naive do-calculus — DAG mutilation without structural-equation propagation — discussed further in §3.

---

## 3. Causal Reasoning & Counterfactual Methodology

**Observational vs. interventional.** The PD model learns a conditional distribution P(Y | X) from observational data. This conflates genuine causal effects with correlates induced by confounders. An *interventional* prediction P(Y | do(X_k = v)) requires that the intervention not propagate through the causal graph in ways the model has not seen.

**Our approach.** We apply the do-operator naively: set `X_k = v`, hold all other features fixed, re-predict. This is valid when `X_k` has no descendants in the causal graph that are themselves inputs to the model — a reasonable approximation for features like `aggregate_credit_utilization` or `invoice_payment_delinquency_rate`, which are measured independently of most other features.

**Where this breaks.** For features like `requested_amount`, the ratio feature `requested_amount_to_observed_revenue` would mechanically change under a real intervention. Our approach holds the ratio fixed, underestimating the true causal effect. A full structural-equation model would recompute all downstream features after the intervention.

**Regulatory defensibility.** The top drivers of default (high invoice delinquency, high credit utilisation, high revenue volatility) are all economically interpretable credit-risk signals. IPW corrects for approval-bias in the training distribution, reducing the risk of a model that merely learns the prior underwriter's heuristics. Decisions are made on E[NPV] rather than a black-box score, making the policy threshold explicit and auditable.

---

## 4. Calibration & Uncertainty Quantification

**Point-estimate calibration.** Isotonic regression fitted on the first 80% of validation labelled rows (N≈2,040). Calibration check on remaining 20%: mean PD=0.206 vs actual DR=0.206 — negligible bias.

**90% confidence intervals — all deliverables.** We use **BootstrapCI**: 10 LightGBM models trained on bootstrap resamples of the training set (same hyperparameters, 200 trees each). For each applicant, we stack the 10 calibrated predictions and take the [5th, 95th] percentile.

This was chosen over split-conformal and quantile-conformal methods, both of which produced intervals of width ≈ 1.0 on binary targets. The root cause: `|{0,1} − ŷ|` residuals are dominated by aleatoric (irreducible) noise, not model uncertainty. Bootstrap resampling measures *epistemic* uncertainty — how much the prediction would shift under different training data — which is the correct quantity for PD intervals.

| Deliverable | 90% CI mean width | Notes |
|---|---|---|
| A (PD) | 0.087 | Val+test, 13,306 applicants |
| B (CDR at week 13) | 0.015 | Per-cohort bootstrap, N=200 |
| C (CF PD) | 0.096 | Same bootstrap models, intervened features |

CDR intervals for Deliverable B are narrower because each cohort's approved pool (500–700 loans, except cohort 13) gives low resampling variance around the Weibull mean survival curve.

---

## 5. Limitations & What We'd Do Differently

**Cohort 13 dominates.** 85% of labelled training rows fall in cohort 13 (all applications near the end of the observation window). The survival model and CDR grid are therefore largely driven by this one cohort; early-cohort trajectories are extrapolated with high uncertainty.

**No structural-equation propagation.** Counterfactual queries involving ratio features (e.g., `requested_amount`) are answered by holding derived features fixed — a systematic underestimate of causal effects. With more time we would build explicit structural equations for the 6–8 computed ratio features.

**Survival model extrapolates beyond the loan term.** Median predicted survival is 182 days, well beyond the 60-day loan term. This reflects the parametric Weibull extrapolating into unobserved time. A model constrained to the loan term (e.g., fine-tuned penalizer or a discrete-time hazard model) would be more grounded.

**Reject inference assumptions.** IPW assumes the propensity model is correctly specified and that there is sufficient overlap (P(approved | X) < 1 everywhere). We did not formally test overlap; applicants with very low propensity scores receive extreme weights and could destabilise training.

**With another day:** (i) build an explicit causal DAG and implement structural-equation propagation for ratio features; (ii) audit propensity score overlap and clip extreme weights; (iii) fit a cohort-stratified survival model to reduce the cohort-13 dominance problem.

---

*References: Lifelines (Davidson-Pilon, 2019); OptBinning (Navas-Palencia, 2020); LightGBM (Ke et al., 2017); mlxtend (Raschka, 2018).*

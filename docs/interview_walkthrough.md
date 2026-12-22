# Interview Walkthrough — Resolution Time Forecasting

[⚠ SYNTHETIC DATA — not real support operations or business results]

---

## The Scenario

**Stakeholder:** Support operations manager at a B2B SaaS company.  
**Decision:** Which queue to route an incoming ticket to, based on predicted resolution time.  
**Constraint:** Only information available at ticket intake can be used. Post-intake fields (assignee, escalation, resolution category) are off-limits.

---

## Q: Why is the intake-time-only constraint so important?

This is the core validity constraint for any operational prediction system.

If I trained a model using `assignee_id` as a feature, it would appear to predict well in retrospect — but `assignee_id` isn't known when a ticket first arrives. The model would be useless in production.

The same applies to `escalated` (a flag set during resolution), `close_reason` (set when a ticket closes), and `department` (assigned by a dispatcher after intake).

I enforce this programmatically with `LeakageError` — any attempt to include these columns in the feature set raises an exception at build time, not just at review time. This is `src/features/engineer.py:LEAKY_FEATURES` and `validate_features()`.

---

## Q: Why chronological splits and not random train/test splits?

Random splits would include tickets from, say, June 2024 in the training set alongside tickets from January 2023. The model would see "future" patterns during training.

In production, the model only ever predicts the future. So our evaluation must simulate that:
- **Train**: first 70% of the observation window (Jan 2023 → Jan 2024)
- **Val**: next 15% (Jan–Apr 2024) — used for hyperparameter selection and residual fitting
- **Test**: last 15% (Apr–Jun 2024) — final holdout

`ChronologicalSplit.leakage_check()` formally verifies that no test timestamp precedes the last training timestamp.

---

## Q: What are right-censored tickets and how do you handle them?

A ticket is **right-censored** if it was created near the end of the observation window and hadn't resolved by the time we stopped collecting data. Its `resolution_hours` is a lower bound — we know it took *at least* that long, but not how long it actually took.

Including censored tickets in training with their observed time as the true target would bias the model toward predicting shorter times (because we're treating cut-off observations as resolved ones).

My approach: **exclude censored tickets from training** (`build_matrix(skip_censored=True)`). This is conservative — if the censored tickets' true resolution times are systematically different (e.g., the hardest tickets are still open), the model may underfit that tail.

The proper fix is IPCW (Inverse Probability of Censoring Weighting) or Tobit regression, but for this stakeholder's routing decision, the exclusion approach is acceptable and clearly documented.

---

## Q: How does the OLS regression work and what are its assumptions?

The model fits Ordinary Least Squares on **log(resolution_hours)**, not the raw hours:

```
log(ŷ) = β₀ + β_cat + β_pri + β_chan + β_reg + β₁·h_sin + β₂·h_cos + ... + β_p·log(1+queue)
```

**Why log space?**
1. Resolution times are right-skewed and span 2–3 orders of magnitude.
2. The ground truth is multiplicative: `hours = base × priority_mult × channel_mult × ...`
3. Additive OLS in log space → multiplicative model in hours space.

**Key assumption:** multiplicative error structure (log-normal residuals). The residual diagnostics show near-zero mean log residual (−0.05) and roughly symmetric distribution.

**L2 regularization (ridge):** A small L2 penalty (λ=1e-4) is added to prevent numerical issues with one-hot encoded categorical features that sum to 1 (near-collinear design matrix). This is not a machine learning trick — it's just keeping `XᵀX` invertible.

---

## Q: Walk me through the prediction interval approach.

I use **residual bootstrap prediction intervals**:

1. Fit the model on training data.
2. Compute in-sample residuals: `r_i = log(y_i) - log(ŷ_i)`.
3. For a new ticket x*, the point estimate is `ŷ* = exp(β̂ᵀx*)`.
4. Sample 500 residuals from `{r_1, ..., r_n}` with replacement.
5. PI in log space: `[ŷ*_log + q(0.05), ŷ*_log + q(0.95)]`.
6. Exponentiate to hours.

**Calibration check:** On the validation set, empirical coverage at 90% nominal = ~90%, MACE = 0.016. The intervals are well-calibrated.

**Limitation:** This assumes the residual distribution is stationary — that the error structure doesn't change over time. If seasonal patterns exist in support volume, the intervals may undercover in heavy-load periods.

---

## Q: How does the model compare to baselines?

| Model | MAE (h) | MdAE (h) | MAPE % |
|---|---|---|---|
| GlobalMedian | 37.21 | 21.24 | 118.0 |
| CategoryMedian | 33.40 | 17.13 | 95.1 |
| PriorityMedian | 33.42 | 18.39 | 82.3 |
| CategoryPriorityMedian | 26.51 | 11.99 | 55.6 |
| **LogLinearRegression** | **24.27** | **11.81** | **51.5** |

The log-linear model beats the best baseline (CategoryPriorityMedian) by ~8% on MAE. The improvement is modest but consistent — this is expected when the signal is primarily explained by category and priority, which the baseline already captures.

---

## Q: Where would you go next if you were productionizing this?

1. **Gradient boosting (XGBoost/LightGBM):** Captures non-linear interactions (e.g., "critical billing" may differ from "critical technical" in ways OLS can't express without explicit cross-features).
2. **Queue size feature:** Current implementation uses a 48h rolling window. A real system would query the live ticketing system for exact backlog at intake time.
3. **Retraining cadence:** Resolution-time distributions shift with team size, product complexity, and seasonality. A weekly retrain on a rolling window is more appropriate than a one-time model.
4. **Survival analysis (Weibull/Cox model):** Would properly handle right-censoring by modeling the full time-to-event distribution, not just excluding censored tickets.
5. **NYC 311 adapter:** The `nyc311_adapter.py` demonstrates how to map a real public dataset to this schema with no credentials required (opt-in, documented sensitive field exclusions).

---

## Ground Truth (Synthetic Data)

| Parameter | Planted Value |
|---|---|
| billing base hours | 18h |
| technical base hours | 36h |
| account base hours | 12h |
| shipping base hours | 72h |
| critical priority mult | 0.25× |
| email channel mult | 1.4× |
| off-hours mult | 1.35× |
| lognormal noise σ | 0.55 |

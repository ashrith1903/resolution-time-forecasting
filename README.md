# Resolution Time Forecasting

> ⚠️ **Synthetic data** — not real support operations or business results. Ground truth is planted; results match by design.

Predict service-request resolution time at intake, using only information available when a ticket is first created. Designed for a support operations manager who needs to route tickets to the right queue before any agent touches them.

---

## Stakeholder & Decision

**Who:** Support operations manager at a B2B SaaS company.  
**Decision:** Route an incoming ticket to self-service / standard / specialist / escalation queue based on predicted resolution time.  
**Constraint:** Only features observable at ticket intake may be used. Post-intake fields (assignee, escalation status, close reason) are blocked at the code level.

---

## What It Builds

```
Ticket arrives → [LeakageError guard] → [Feature engineering]
                                               ↓
                              [Chronological train/val/test split]
                                               ↓
                    Baselines: GlobalMedian, CategoryMedian, CategoryPriorityMedian
                                               ↓
                         LogLinearRegression (OLS on log hours, numpy only)
                                               ↓
                      BootstrapPredictionInterval (residual bootstrap, 90% nominal)
                                               ↓
                              Routing recommendation + calibration check
```

**Demo output (test set, 683 uncensored tickets):**
```
Model                    MAE (h)   MdAE (h)   MAPE %   RMSLE   PI-Cov
CategoryPriorityMedian    26.51      11.99      55.6    0.5672     —
LogLinearRegression       24.27      11.81      51.5    0.5274    90%

[5] Calibration: MACE = 0.016 (< 0.05 = well calibrated)
[8] #9001 technical/critical → Standard Support (< 24h SLA) | 8.1h ± 9.2h
```

---

## Key Design Decisions

| Decision | Why |
|---|---|
| `LeakageError` raised programmatically | Blocking post-intake features by convention fails silently; the error fires at build time |
| Chronological split, not random | Random splits allow future tickets into training; test set must be strictly after training |
| Right-censored tickets excluded from training | Their `resolution_hours` is a lower bound — including them biases toward shorter predictions |
| OLS on log(hours) | Resolution times are right-skewed and multiplicative; log space gives additive, symmetric residuals |
| Residuals fit on training, calibration checked on validation | Checking calibration on the same set used to fit residuals gives artificially perfect coverage |

---

## Running It

```bash
# Requires Python 3.10+ with numpy
PYTHONPATH=. python3 src/demo.py
```

No virtual environment needed — only numpy and stdlib.

---

## Tests

```bash
python3 -m unittest discover tests/ -v
# 109 tests
```

| File | What it tests |
|---|---|
| `test_leakage.py` | LeakageError raised for every blocked field; FEATURE_NAMES contains no leaky columns |
| `test_splits.py` | Temporal ordering, no overlap, censored tickets in correct split, leakage check |
| `test_baselines.py` | Fit/predict contract, fallback behavior, granular baselines outperform simpler ones |
| `test_models.py` | OLS outperforms baseline, coefficient signs match ground truth, PI calibration |
| `test_evaluation.py` | MAE/MdAE/MAPE/RMSLE on known examples, routing tiers, NYC 311 opt-in guard |
| `test_edge_cases.py` | All-censored raises, zero queue, midnight hour, identical rows, empty lists |

---

## Project Structure

```
src/
  data/generator.py          # 5000 tickets, 18-month window, ground truth documented
  features/
    engineer.py              # LeakageError, one-hot + cyclical encoding, build_matrix(), build_X_only()
    splits.py                # ChronologicalSplit: split by time boundary, leakage_check()
  models/
    baselines.py             # GlobalMedian, CategoryMedian, PriorityMedian, CategoryPriorityMedian
    regression.py            # LogLinearRegression: β = (XᵀX + λI)⁻¹Xᵀy
    uncertainty.py           # BootstrapPredictionInterval + calibration_check()
  evaluation/
    metrics.py               # MAE, MdAE, MAPE, RMSLE, PI coverage, leakage_check()
    diagnostics.py           # Residual analysis, per-category errors, routing_recommendation()
  adapters/
    real_data_adapter.py     # Abstract base class for external data sources
    nyc311_adapter.py        # NYC 311 Open Data — opt-in, no credentials, sensitive fields excluded
  demo.py
docs/interview_walkthrough.md
showcase/index.html          # Static GitHub Pages-compatible visual walkthrough
```

---

## NYC 311 Adapter (Opt-In)

A documented adapter for [NYC 311 Open Data](https://data.cityofnewyork.us/resource/erm2-nwe9.json) — ~35M public service requests, no credentials required.

```python
from src.adapters.nyc311_adapter import NYC311Adapter

adapter = NYC311Adapter(enable=True)   # explicit opt-in required
tickets = adapter.fetch(limit=500, complaint_type="HEAT/HOT WATER")
```

**Excluded fields:** `incident_address`, `latitude`, `longitude`, `bbl` (privacy); `agency_name`, `resolution_description` (post-intake leakage).

Disabled by default — `fetch()` raises `RuntimeError` without `enable=True`. No network calls are made in tests or demos.

---

## Interview Notes

- **Why not sklearn?** Demonstrates that OLS, feature engineering, and bootstrap intervals are understandable from first principles — not black boxes. In production, XGBoost would likely outperform OLS by capturing non-linear interactions.
- **What's right-censoring and why does it matter?** Tickets still open at observation cutoff have an unknown true resolution time. Treating their observed elapsed time as the target biases the model toward shorter predictions. The correct fix is survival analysis (Tobit/Weibull); this project uses exclusion as the conservative approach and documents the tradeoff.
- **What would retraining look like?** Weekly rolling window retrain; monitor for distribution shift in category mix and queue size as the support team grows.

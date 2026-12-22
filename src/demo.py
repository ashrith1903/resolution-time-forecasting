"""
Deterministic offline demo — Resolution Time Forecasting
[SYNTHETIC DATA — not real support operations or business results]

Domain:     B2B SaaS support operations
Stakeholder: Support operations manager deciding how to route incoming tickets
Decision:   Which queue to assign a new ticket to, based on predicted resolution time

Run: PYTHONPATH=. python3 src/demo.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.generator import generate, GROUND_TRUTH
from src.features.engineer import build_matrix, validate_features, FEATURE_NAMES, LeakageError
from src.features.splits import ChronologicalSplit
from src.models.baselines import (
    GlobalMedianBaseline, CategoryMedianBaseline,
    PriorityMedianBaseline, CategoryPriorityBaseline,
)
from src.models.regression import LogLinearRegression
from src.models.uncertainty import BootstrapPredictionInterval
from src.evaluation.metrics import evaluate_model, compare_models, leakage_check
from src.evaluation.diagnostics import (
    residual_diagnostics, per_category_errors, censoring_report, routing_recommendation,
)


def run_pipeline() -> dict:
    # 1. Generate data
    data = generate()
    tickets = data["tickets"]

    # 2. Validate no leakage in feature set (formal check)
    leak_result = leakage_check(FEATURE_NAMES[:-1])  # exclude intercept for the check

    # 3. Chronological split
    splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
    train, val, test = splitter.split(tickets)
    split_info = splitter.split_info(tickets)
    leak_check_temporal = splitter.leakage_check(train, test)

    # 4. Censoring report
    censor_rpt = {
        "train": censoring_report(train),
        "val":   censoring_report(val),
        "test":  censoring_report(test),
    }

    # 5. Build feature matrices (skip censored for training)
    X_train, y_train, feat_names = build_matrix(train, skip_censored=True)
    X_val,   y_val,   _          = build_matrix(val,   skip_censored=True)
    X_test,  y_test,  _          = build_matrix(test,  skip_censored=True)

    import numpy as np
    y_train_hours = np.exp(y_train)
    y_val_hours   = np.exp(y_val)
    y_test_hours  = np.exp(y_test)

    test_uncensored = [t for t in test if not t.get("is_censored", False)]

    # 6. Fit baselines
    gm   = GlobalMedianBaseline().fit(train)
    cm   = CategoryMedianBaseline().fit(train)
    pm   = PriorityMedianBaseline().fit(train)
    cpm  = CategoryPriorityBaseline().fit(train)

    # 7. Fit log-linear regression
    reg = LogLinearRegression(l2_lambda=1e-4)
    reg.fit(X_train, y_train, feature_names=feat_names)
    reg_diag = reg.diagnostics()

    # 8. Bootstrap prediction intervals
    # Residuals are fit on TRAINING data; calibration is checked on held-out VALIDATION data.
    # Using training residuals to characterize error, then verifying on val, is methodologically
    # correct — checking on the same set used to fit residuals would give artificially perfect coverage.
    bpi = BootstrapPredictionInterval(reg, confidence=0.90, n_bootstrap=500, seed=42)
    bpi.fit_residuals(X_train, y_train)
    calibration = bpi.calibration_check(X_val, y_val)

    point_test, lo_test, hi_test = bpi.predict_interval(X_test)

    # 9. Evaluate all models on test set
    results = [
        evaluate_model(gm.name,  y_test_hours, gm.predict(test_uncensored)),
        evaluate_model(cm.name,  y_test_hours, cm.predict(test_uncensored)),
        evaluate_model(pm.name,  y_test_hours, pm.predict(test_uncensored)),
        evaluate_model(cpm.name, y_test_hours, cpm.predict(test_uncensored)),
        evaluate_model(
            "LogLinearRegression",
            y_test_hours, point_test,
            lower=lo_test, upper=hi_test,
            nominal_coverage=0.90,
        ),
    ]
    best = compare_models(results)

    # 10. Per-category errors for regression model
    cat_errors = per_category_errors(test_uncensored, point_test.tolist())
    residual_diag = residual_diagnostics(y_test_hours, point_test)

    # 11. Example routing decisions
    example_tickets = [
        {"ticket_id": 9001, "category": "technical", "priority": "critical",
         "channel": "phone", "region": "NA", "hour_of_day": 14, "day_of_week": 1,
         "queue_size_at_intake": 25, "reporter_prior_tickets": 3},
        {"ticket_id": 9002, "category": "billing", "priority": "low",
         "channel": "email", "region": "EU", "hour_of_day": 23, "day_of_week": 4,
         "queue_size_at_intake": 5, "reporter_prior_tickets": 0},
        {"ticket_id": 9003, "category": "account", "priority": "high",
         "channel": "web", "region": "APAC", "hour_of_day": 9, "day_of_week": 0,
         "queue_size_at_intake": 10, "reporter_prior_tickets": 1},
    ]
    from src.features.engineer import build_X_only
    ex_X, _ = build_X_only(example_tickets)
    routing_preds = reg.predict(ex_X)
    _, ex_lo, ex_hi = bpi.predict_interval(ex_X)
    routing_examples = []
    for t, pred, lo, hi in zip(example_tickets, routing_preds, ex_lo, ex_hi):
        routing_examples.append({
            "ticket_id": t["ticket_id"],
            "category": t["category"],
            "priority": t["priority"],
            "predicted_hours": round(float(pred), 1),
            "pi_90": (round(float(lo), 1), round(float(hi), 1)),
            "routing": routing_recommendation(float(pred), float(hi - lo)),
        })

    return {
        "split_info": split_info,
        "censoring": censor_rpt,
        "leakage_check": leak_result,
        "temporal_leakage_check": leak_check_temporal,
        "model_diagnostics": reg_diag,
        "calibration": calibration,
        "results": results,
        "best_model_per_metric": best,
        "per_category_errors": cat_errors,
        "residual_diagnostics": residual_diag,
        "routing_examples": routing_examples,
    }


def print_report(r: dict) -> None:
    SEP = "═" * 68
    sep = "─" * 68

    print(f"\n{SEP}")
    print("  RESOLUTION TIME FORECASTING REPORT  [⚠ SYNTHETIC DATA]")
    print(f"  Domain: B2B SaaS Support Operations | Stakeholder: Ops Manager")
    print(SEP)

    # Split info
    si = r["split_info"]
    print(f"\n[1] CHRONOLOGICAL SPLIT (no random shuffling)")
    for fold in ("train", "val", "test"):
        info = si[fold]
        rng  = info["range"] or ("N/A", "N/A")
        print(f"    {fold:5s}: {info['n']:5d} tickets | {rng[0][:10]} → {rng[1][:10]}")
    tl = r["temporal_leakage_check"]
    flag = "✓" if tl["passed"] else "⚠"
    print(f"    {flag} Temporal integrity: {tl['note'][:55]}")

    # Censoring
    print(f"\n[2] RIGHT-CENSORING SUMMARY")
    for fold, rpt in r["censoring"].items():
        print(f"    {fold:5s}: {rpt['n_censored']:4d} censored "
              f"({rpt['censored_pct']:.1f}%) — excluded from training/eval")

    # Leakage check
    lk = r["leakage_check"]
    print(f"\n[3] LEAKAGE CHECK")
    flag = "✓" if lk["passed"] else "⚠ FAIL"
    print(f"    {flag} {lk['note']}")

    # Model results table
    print(f"\n[4] MODEL COMPARISON (test set, uncensored tickets)")
    print(f"    {'Model':<28} {'MAE (h)':>8} {'MdAE (h)':>9} {'MAPE %':>8} {'RMSLE':>7} {'PI-Cov':>7}")
    for res in r["results"]:
        cov = f"{res.get('pi_coverage', 0):.0%}" if "pi_coverage" in res else "   —"
        print(f"    {res['model']:<28} {res['mae_hours']:>8.2f} "
              f"{res['mdae_hours']:>9.2f} {res['mape_pct']:>8.1f} "
              f"{res['rmsle']:>7.4f} {cov:>7}")

    best = r["best_model_per_metric"]
    print(f"    Best: MAE={best.get('mae_hours','?')} | "
          f"MdAE={best.get('mdae_hours','?')} | "
          f"MAPE={best.get('mape_pct','?')}")

    # Calibration
    cal = r["calibration"]
    print(f"\n[5] PREDICTION INTERVAL CALIBRATION (90% nominal, residual bootstrap)")
    print(f"    {'Nominal':>10} {'Empirical':>10} {'Gap':>8}")
    for row in cal["levels"]:
        gap_flag = "⚠" if abs(row["gap"]) > 0.05 else " "
        print(f"    {gap_flag} {row['nominal_coverage']:>9.0%} "
              f"{row['empirical_coverage']:>9.0%} "
              f"{row['gap']:>+8.3f}")
    print(f"    MACE = {cal['mace']:.4f} (< 0.05 = well calibrated)")

    # Per-category errors
    print(f"\n[6] PER-CATEGORY ERRORS (LogLinearRegression)")
    for row in r["per_category_errors"]:
        print(f"    {row['category']:10s}: MAE={row['mae_hours']:6.2f}h  "
              f"MdAE={row['mdae_hours']:6.2f}h  (n={row['n']})")

    # Residual diagnostics
    rd = r["residual_diagnostics"]
    print(f"\n[7] RESIDUAL DIAGNOSTICS (log space)")
    print(f"    Mean: {rd['mean_log_residual']:+.4f}  Std: {rd['std_log_residual']:.4f}  "
          f"Skew: {rd['skewness']:+.3f}")
    bias_flag = "⚠" if rd["bias_flag"] else "✓"
    print(f"    {bias_flag} {rd['note'][:65]}")

    # Routing examples
    print(f"\n[8] ROUTING DECISIONS (example tickets)")
    for ex in r["routing_examples"]:
        print(f"    #{ex['ticket_id']} {ex['category']:10s}/{ex['priority']:8s} → "
              f"{ex['routing']}")

    # Ground truth
    print(f"\n{sep}")
    print(f"  LIMITATIONS & GROUND TRUTH")
    print(sep)
    print(f"  • SYNTHETIC DATA — ground truth category base hours: "
          f"billing={GROUND_TRUTH['category_base_hours']['billing']}h, "
          f"technical={GROUND_TRUTH['category_base_hours']['technical']}h")
    print(f"  • OLS in log-space; assumes multiplicative error structure.")
    print(f"  • Censored tickets excluded — may underfit extreme long-tail cases.")
    print(f"  • Queue size is approximate (48h rolling window, not exact system state).")
    print(f"  • NYC 311 adapter available as opt-in (see src/adapters/nyc311_adapter.py).")
    print(f"{SEP}\n")


if __name__ == "__main__":
    results = run_pipeline()
    print_report(results)

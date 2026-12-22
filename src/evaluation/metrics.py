"""
Evaluation metrics for resolution-time forecasting.

Metrics reported:
  - MAE   (mean absolute error, in hours) — most interpretable for ops
  - MdAE  (median absolute error) — robust to outlier tickets
  - MAPE  (mean absolute percentage error) — relative error across ticket scales
  - RMSLE (root mean squared log error) — penalizes large underestimates
  - PI Coverage — fraction of true values within predicted interval
  - PI Width    — mean width of prediction interval (narrower is better)

leakage_check() is a formal function that raises LeakageError if leaky feature
names are detected. It is called at the beginning of any evaluation pipeline
so that leakage is blocked programmatically, not just by convention.
"""
from __future__ import annotations
import math
import statistics
import numpy as np

from src.features.engineer import validate_features, LeakageError


def leakage_check(feature_names: list[str]) -> dict:
    """
    Formal leakage check: raises LeakageError if any name in feature_names
    is a post-intake field. Returns a pass dict if clean.

    Call this at the top of any evaluation run to guard against accidental
    inclusion of leaky columns (e.g., when re-using a data pipeline that
    was written without the split in mind).
    """
    validate_features(feature_names)   # raises LeakageError if dirty
    return {
        "passed": True,
        "checked_features": feature_names,
        "note": "No leaky features detected. All features are intake-time observable.",
    }


def mae(y_true: list[float] | np.ndarray, y_pred: list[float] | np.ndarray) -> float:
    """Mean absolute error in hours."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def mdae(y_true: list[float] | np.ndarray, y_pred: list[float] | np.ndarray) -> float:
    """Median absolute error in hours — robust to long-tail tickets."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.median(np.abs(yt - yp)))


def mape(
    y_true: list[float] | np.ndarray,
    y_pred: list[float] | np.ndarray,
    eps: float = 1e-6,
) -> float:
    """
    Mean absolute percentage error.
    eps guards against division by zero for near-zero true values.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp) / np.maximum(np.abs(yt), eps)) * 100)


def rmsle(y_true: list[float] | np.ndarray, y_pred: list[float] | np.ndarray) -> float:
    """
    Root mean squared log error.
    Uses log1p to handle near-zero values without crashing.
    Penalizes large underestimates more than large overestimates.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((np.log1p(yt) - np.log1p(np.maximum(yp, 0))) ** 2)))


def pi_coverage(
    y_true: list[float] | np.ndarray,
    lower: list[float] | np.ndarray,
    upper: list[float] | np.ndarray,
) -> float:
    """
    Fraction of true values within [lower, upper] prediction interval.
    Should be close to the nominal confidence level for a calibrated model.
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def pi_width(
    lower: list[float] | np.ndarray,
    upper: list[float] | np.ndarray,
) -> float:
    """Mean width of prediction intervals (in hours)."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean(hi - lo))


def evaluate_model(
    model_name: str,
    y_true: list[float] | np.ndarray,
    y_pred: list[float] | np.ndarray,
    lower: list[float] | np.ndarray | None = None,
    upper: list[float] | np.ndarray | None = None,
    nominal_coverage: float | None = None,
) -> dict:
    """
    Compute all metrics for a model and return a results dict.
    If lower/upper are provided, also computes PI coverage and width.
    """
    result = {
        "model": model_name,
        "n": len(y_true),
        "mae_hours":  round(mae(y_true, y_pred), 2),
        "mdae_hours": round(mdae(y_true, y_pred), 2),
        "mape_pct":   round(mape(y_true, y_pred), 1),
        "rmsle":      round(rmsle(y_true, y_pred), 4),
    }
    if lower is not None and upper is not None:
        cov = pi_coverage(y_true, lower, upper)
        result["pi_coverage"] = round(cov, 4)
        result["pi_width_hours"] = round(pi_width(lower, upper), 2)
        if nominal_coverage is not None:
            result["coverage_gap"] = round(cov - nominal_coverage, 4)
    return result


def compare_models(results: list[dict]) -> dict:
    """
    Given a list of evaluate_model results, identify the best model per metric.
    Lower is better for all metrics except pi_coverage (closer to nominal is better).
    """
    best = {}
    for metric in ("mae_hours", "mdae_hours", "mape_pct", "rmsle"):
        best_result = min(
            (r for r in results if metric in r),
            key=lambda r: r[metric],
            default=None,
        )
        if best_result:
            best[metric] = best_result["model"]
    return best

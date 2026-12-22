"""
Diagnostics for the resolution-time forecasting model.

Checks:
  1. Residual distribution — are residuals (log-space) approximately symmetric?
  2. Per-category error — does the model perform equally well across ticket types?
  3. Calibration summary — from the BootstrapPredictionInterval
  4. Censoring impact report — how many test tickets are censored and what does that mean
"""
from __future__ import annotations
import math
import statistics
import numpy as np


def residual_diagnostics(
    y_true: list[float] | np.ndarray,
    y_pred: list[float] | np.ndarray,
) -> dict:
    """
    Analyze residuals in log space.
    Returns mean, std, skewness, and a bias check.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    residuals = np.log(yt) - np.log(np.maximum(yp, 1e-9))

    n = len(residuals)
    mu = float(residuals.mean())
    sigma = float(residuals.std(ddof=1))

    # Pearson skewness
    if sigma > 0:
        skew = float(np.mean(((residuals - mu) / sigma) ** 3))
    else:
        skew = 0.0

    return {
        "n": n,
        "mean_log_residual": round(mu, 4),
        "std_log_residual": round(sigma, 4),
        "skewness": round(skew, 3),
        "bias_flag": abs(mu) > 0.10,
        "note": (
            "Mean log residual > 0.10 suggests systematic over-prediction; "
            "< -0.10 suggests under-prediction."
            if abs(mu) > 0.10 else
            "No systematic bias detected (|mean log residual| ≤ 0.10)."
        ),
    }


def per_category_errors(
    tickets: list[dict],
    y_pred: list[float] | np.ndarray,
) -> list[dict]:
    """
    Compute MAE and MdAE per category on the given (ticket, prediction) pairs.
    Useful for diagnosing which categories the model struggles with.
    Skips censored tickets.
    """
    yp = list(y_pred)
    from collections import defaultdict
    buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for ticket, pred in zip(tickets, yp):
        if not ticket.get("is_censored", False):
            buckets[ticket["category"]].append((ticket["resolution_hours"], pred))

    results = []
    for cat, pairs in sorted(buckets.items()):
        yt_cat = [p[0] for p in pairs]
        yp_cat = [p[1] for p in pairs]
        abs_errs = [abs(t - p) for t, p in zip(yt_cat, yp_cat)]
        results.append({
            "category": cat,
            "n": len(pairs),
            "mae_hours": round(statistics.mean(abs_errs), 2),
            "mdae_hours": round(statistics.median(abs_errs), 2),
        })
    return results


def censoring_report(tickets: list[dict]) -> dict:
    """
    Summarize right-censoring in the dataset.
    Censored tickets have an observed time that is a lower bound on true resolution time.
    """
    total = len(tickets)
    censored = [t for t in tickets if t.get("is_censored", False)]
    n_censored = len(censored)

    return {
        "total_tickets": total,
        "n_censored": n_censored,
        "censored_pct": round(n_censored / total * 100, 1) if total > 0 else 0.0,
        "note": (
            "Right-censored tickets are excluded from model training and evaluation. "
            "Their observed resolution_hours is a lower bound — the ticket was still "
            "open when the observation window closed. Including them as-is in training "
            "would systematically bias predictions toward shorter times."
        ),
    }


def routing_recommendation(predicted_hours: float, uncertainty_width: float) -> str:
    """
    Translate a point prediction + uncertainty into a routing recommendation.
    This is the actionable output for the support operations manager.

    Thresholds:
      < 4h   → self-service queue (SLA: same day)
      4–24h  → standard support
      24–72h → specialist queue (SLA: 3 days)
      > 72h  → escalation track
    """
    if predicted_hours < 4:
        tier = "self_service"
        label = "Self-Service Queue (< 4h SLA)"
    elif predicted_hours < 24:
        tier = "standard"
        label = "Standard Support (< 24h SLA)"
    elif predicted_hours < 72:
        tier = "specialist"
        label = "Specialist Queue (3-day SLA)"
    else:
        tier = "escalation"
        label = "Escalation Track (> 72h)"

    confidence = "HIGH" if uncertainty_width < predicted_hours * 0.5 else "LOW"

    return f"{label} | Predicted: {predicted_hours:.1f}h ± {uncertainty_width/2:.1f}h | Confidence: {confidence}"

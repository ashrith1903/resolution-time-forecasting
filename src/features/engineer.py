"""
Feature engineering for resolution-time prediction.

Enforces intake-time-only constraint via LeakageError.

All features produced here are knowable at the moment a ticket is opened.
Post-intake fields (assignee_id, escalated, close_reason, department)
are blocked by design — attempting to include them raises LeakageError.

Feature design:
  - Categorical one-hot: category, priority, channel, region
  - Cyclical encoding for hour_of_day and day_of_week (sin/cos pairs)
    so that e.g. hour 23 and hour 0 are numerically close
  - Log-transformed numeric: queue_size, reporter_prior_tickets
  - Intercept column appended by build_matrix()
"""
from __future__ import annotations
import math
import numpy as np


# Fields that are set after intake and must never be used as predictors.
LEAKY_FEATURES: frozenset[str] = frozenset({
    "assignee_id",
    "escalated",
    "close_reason",
    "department",
    "resolution_category",   # any post-hoc categorization
    "resolution_hours",      # the target itself (not a feature)
    "is_censored",           # target-adjacent
})

INTAKE_CATEGORIES = ["billing", "technical", "account", "shipping", "other"]
INTAKE_PRIORITIES = ["low", "medium", "high", "critical"]
INTAKE_CHANNELS   = ["web", "phone", "email", "chat"]
INTAKE_REGIONS    = ["NA", "EU", "APAC"]


class LeakageError(ValueError):
    """
    Raised when a feature set includes fields that are only observable
    after a ticket has been created or resolved.

    Fields blocked: assignee_id, escalated, close_reason, department,
    resolution_category, resolution_hours, is_censored.
    """


def validate_features(feature_names: list[str]) -> None:
    """
    Check that none of the requested features are post-intake.
    Raises LeakageError if any leaky feature is detected.
    """
    leaky = set(feature_names) & LEAKY_FEATURES
    if leaky:
        raise LeakageError(
            f"The following features are not observable at intake time and "
            f"would constitute target leakage: {sorted(leaky)}. "
            f"Remove them from your feature set before fitting."
        )


def _onehot(value: str, vocab: list[str]) -> list[float]:
    """One-hot encode a single categorical value."""
    return [1.0 if value == v else 0.0 for v in vocab]


def _cyclical(value: float, period: float) -> tuple[float, float]:
    """Encode a periodic value as (sin, cos) pair."""
    angle = 2.0 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def _build_feature_names() -> list[str]:
    names = []
    for cat in INTAKE_CATEGORIES:
        names.append(f"cat_{cat}")
    for pri in INTAKE_PRIORITIES:
        names.append(f"pri_{pri}")
    for ch in INTAKE_CHANNELS:
        names.append(f"chan_{ch}")
    for reg in INTAKE_REGIONS:
        names.append(f"reg_{reg}")
    names += ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
              "log_queue", "log_prior_tickets", "intercept"]
    return names


FEATURE_NAMES: list[str] = _build_feature_names()


def ticket_to_features(ticket: dict) -> list[float]:
    """
    Convert a single ticket dict (intake-time fields only) to a feature vector.

    Does not validate for leakage — call validate_features() on column names
    before calling this in production. The vector always ends with an intercept=1.
    """
    row: list[float] = []

    row.extend(_onehot(ticket["category"], INTAKE_CATEGORIES))
    row.extend(_onehot(ticket["priority"], INTAKE_PRIORITIES))
    row.extend(_onehot(ticket["channel"],  INTAKE_CHANNELS))
    row.extend(_onehot(ticket["region"],   INTAKE_REGIONS))

    h_sin, h_cos = _cyclical(ticket["hour_of_day"], 24)
    d_sin, d_cos = _cyclical(ticket["day_of_week"],  7)
    row.extend([h_sin, h_cos, d_sin, d_cos])

    row.append(math.log1p(ticket["queue_size_at_intake"]))
    row.append(math.log1p(ticket["reporter_prior_tickets"]))
    row.append(1.0)  # intercept

    return row


def build_X_only(tickets: list[dict]) -> tuple[np.ndarray, list[str]]:
    """
    Build design matrix for inference-time tickets that have no resolution_hours.
    Use this when predicting for new, unresolved tickets.
    """
    X = np.array([ticket_to_features(t) for t in tickets], dtype=float)
    return X, FEATURE_NAMES


def build_matrix(
    tickets: list[dict],
    target_col: str = "resolution_hours",
    skip_censored: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Build design matrix X and target vector y from a list of ticket dicts.

    Parameters
    ----------
    tickets      : list of ticket dicts with intake-time fields + resolution_hours
    target_col   : must be 'resolution_hours' — any other name raises LeakageError
    skip_censored: if True, right-censored tickets are excluded from the matrix
                   (they cannot be used to train a standard regression model)

    Returns
    -------
    X     : (n_samples, n_features) float array
    y     : (n_samples,) log(resolution_hours) — log-transformed target
    names : feature name list matching columns of X
    """
    if target_col != "resolution_hours":
        raise LeakageError(
            f"Target column must be 'resolution_hours'. "
            f"'{target_col}' may be a leaky or non-existent field."
        )

    rows = [t for t in tickets if not (skip_censored and t.get("is_censored", False))]
    if not rows:
        raise ValueError("No uncensored tickets available to build a feature matrix.")

    X = np.array([ticket_to_features(t) for t in rows], dtype=float)
    y = np.log(np.array([t["resolution_hours"] for t in rows], dtype=float))

    return X, y, FEATURE_NAMES

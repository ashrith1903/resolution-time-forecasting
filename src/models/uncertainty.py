"""
Prediction intervals for resolution-time forecasts.

Method: Residual Bootstrap Prediction Intervals.

Algorithm:
  1. Fit the base model on the full training set.
  2. Compute in-sample residuals (in log space): r_i = log(y_i) - log(ŷ_i)
  3. For a new ticket x*, the point estimate is ŷ* = exp(β̂ᵀx*)
  4. Sample B residuals with replacement from {r_1, ..., r_n}
  5. Prediction interval in log space: [ŷ*_log + q(α/2), ŷ*_log + q(1-α/2)]
     where q() are quantiles of the bootstrap residual distribution
  6. Exponentiate back to hours.

This is a valid non-parametric approach under the assumption that
the residual distribution is stationary (same shape for all tickets).
For highly heteroskedastic data, consider quantile regression instead.

Calibration:
  Empirical coverage should approximately match nominal coverage.
  We provide a calibration check that computes coverage at multiple
  confidence levels and reports deviation from ideal.
"""
from __future__ import annotations
import math
import numpy as np

from src.models.regression import LogLinearRegression


class BootstrapPredictionInterval:
    """
    Residual bootstrap prediction intervals around a LogLinearRegression.

    Parameters
    ----------
    model      : fitted LogLinearRegression instance
    confidence : nominal coverage (default 0.90)
    n_bootstrap: number of bootstrap samples from residual distribution
    seed       : random seed for reproducibility
    """

    def __init__(
        self,
        model: LogLinearRegression,
        confidence: float = 0.90,
        n_bootstrap: int = 500,
        seed: int = 42,
    ) -> None:
        self._model = model
        self._confidence = confidence
        self._n_bootstrap = n_bootstrap
        self._rng = np.random.default_rng(seed)
        self._residuals: np.ndarray | None = None

    def fit_residuals(
        self, X_train: np.ndarray, y_log_train: np.ndarray
    ) -> "BootstrapPredictionInterval":
        """
        Compute in-sample residuals to characterize the error distribution.
        Call this after model.fit() with the TRAINING data.
        """
        y_pred_log = self._model.predict_log(X_train)
        self._residuals = y_log_train - y_pred_log
        return self

    def predict_interval(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (point_estimate, lower_bound, upper_bound) in hours.

        Uses the residual bootstrap: for each test point, adds the
        quantile of the residual distribution to the log prediction.
        """
        if self._residuals is None:
            raise RuntimeError("Call fit_residuals() first.")

        alpha = 1 - self._confidence
        # Bootstrap the residual distribution quantiles
        boot_residuals = self._rng.choice(
            self._residuals, size=self._n_bootstrap, replace=True
        )
        q_lo = float(np.quantile(boot_residuals, alpha / 2))
        q_hi = float(np.quantile(boot_residuals, 1 - alpha / 2))

        y_pred_log = self._model.predict_log(X)
        point   = np.exp(y_pred_log)
        lower   = np.exp(y_pred_log + q_lo)
        upper   = np.exp(y_pred_log + q_hi)
        return point, lower, upper

    def calibration_check(
        self,
        X_val: np.ndarray,
        y_log_val: np.ndarray,
        levels: list[float] | None = None,
    ) -> dict:
        """
        Check empirical coverage vs nominal coverage at multiple confidence levels.

        A well-calibrated model's 90% PI should contain ≈90% of held-out points.
        Returns empirical coverages and the mean absolute calibration error (MACE).
        """
        if self._residuals is None:
            raise RuntimeError("Call fit_residuals() first.")

        if levels is None:
            levels = [0.50, 0.70, 0.80, 0.90, 0.95]

        y_pred_log = self._model.predict_log(X_val)
        # Actual residuals on val set
        actual_residuals = y_log_val - y_pred_log
        n_val = len(actual_residuals)

        rows = []
        for level in levels:
            alpha = 1 - level
            q_lo = float(np.quantile(self._residuals, alpha / 2))
            q_hi = float(np.quantile(self._residuals, 1 - alpha / 2))
            covered = float(np.mean((actual_residuals >= q_lo) & (actual_residuals <= q_hi)))
            rows.append({
                "nominal_coverage": level,
                "empirical_coverage": round(covered, 4),
                "gap": round(covered - level, 4),
            })

        mace = float(np.mean([abs(r["gap"]) for r in rows]))
        return {
            "n_val": n_val,
            "levels": rows,
            "mace": round(mace, 4),
            "note": (
                "MACE (mean absolute calibration error) measures average deviation "
                "from ideal coverage. MACE < 0.05 indicates good calibration."
            ),
        }

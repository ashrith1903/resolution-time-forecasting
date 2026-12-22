"""
Log-linear regression model for resolution-time prediction.

Fits OLS in log(hours) space. This is appropriate because:
  - Resolution times are right-skewed and span several orders of magnitude
  - The generative model is multiplicative (category × priority × channel × ...)
  - Log-normal errors are a reasonable assumption for service-time distributions

Implementation: normal equations β = (XᵀX)⁻¹Xᵀy with numpy.
No external dependencies required (numpy only).

Note on regularization: We add a small L2 penalty (ridge) to (XᵀX) to avoid
numerical issues when features are collinear (e.g., one-hot encoded categories
sum to 1). Ridge regression is not scipy-dependent — it's a matrix add.

Design matrix is built by src.features.engineer.build_matrix().
"""
from __future__ import annotations
import math
import numpy as np


class LogLinearRegression:
    """
    OLS regression on log-transformed resolution hours.

    Predictions are exponentiated back to hours space.
    Training excludes censored tickets (see skip_censored in build_matrix).
    """

    def __init__(self, l2_lambda: float = 1e-4) -> None:
        """
        Parameters
        ----------
        l2_lambda : L2 regularization strength (ridge penalty).
                    Prevents singular XᵀX for one-hot encoded features.
        """
        self._l2 = l2_lambda
        self._beta: np.ndarray | None = None
        self._feature_names: list[str] = []
        self._n_train: int = 0
        self._train_rmse_log: float = float("nan")

    def fit(
        self,
        X: np.ndarray,
        y_log: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> "LogLinearRegression":
        """
        Fit OLS: β = (XᵀX + λI)⁻¹ Xᵀy

        Parameters
        ----------
        X          : (n, p) design matrix (last column should be intercept = 1)
        y_log      : (n,) log-transformed target — build_matrix() does this
        feature_names: optional column names for diagnostics
        """
        n, p = X.shape
        A = X.T @ X + self._l2 * np.eye(p)
        b = X.T @ y_log
        self._beta = np.linalg.solve(A, b)

        y_pred_log = X @ self._beta
        self._train_rmse_log = float(np.sqrt(np.mean((y_log - y_pred_log) ** 2)))
        self._feature_names = feature_names or [f"x{i}" for i in range(p)]
        self._n_train = n
        return self

    def predict_log(self, X: np.ndarray) -> np.ndarray:
        """Return log-space predictions."""
        if self._beta is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return X @ self._beta

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions in original hours space (exp of log predictions)."""
        return np.exp(self.predict_log(X))

    def predict_from_tickets(
        self, tickets: list[dict]
    ) -> np.ndarray:
        """
        Convenience wrapper: convert tickets to features and predict.
        Works for new (unresolved) tickets — does not require resolution_hours.
        """
        from src.features.engineer import build_X_only
        if not tickets:
            return np.array([])
        X, _ = build_X_only(tickets)
        return self.predict(X)

    def diagnostics(self) -> dict:
        """Summary statistics for the fitted model."""
        if self._beta is None:
            raise RuntimeError("Model not fitted.")
        return {
            "n_train": self._n_train,
            "n_features": len(self._beta),
            "train_rmse_log_hours": round(self._train_rmse_log, 4),
            "train_rmse_hours_approx": round(
                math.exp(self._train_rmse_log) - 1, 2
            ),
            "l2_lambda": self._l2,
            "top_features": self._top_coefficients(5),
        }

    def _top_coefficients(self, n: int) -> list[dict]:
        """Return the n features with largest absolute log-space coefficient."""
        if self._beta is None:
            return []
        order = np.argsort(np.abs(self._beta))[::-1][:n]
        return [
            {
                "feature": self._feature_names[i] if i < len(self._feature_names) else f"x{i}",
                "coefficient": round(float(self._beta[i]), 4),
            }
            for i in order
        ]

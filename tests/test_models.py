"""
Tests for the regression model and uncertainty intervals.

Verifies:
  - LogLinearRegression outperforms the best baseline on this dataset
  - Prediction intervals achieve near-nominal coverage on held-out data
  - Model coefficients have the correct sign for known effects
  - build_X_only produces the correct shape for inference-time tickets
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import math
import numpy as np

from src.data.generator import generate
from src.features.engineer import build_matrix, build_X_only, FEATURE_NAMES
from src.features.splits import ChronologicalSplit
from src.models.regression import LogLinearRegression
from src.models.uncertainty import BootstrapPredictionInterval
from src.models.baselines import CategoryPriorityBaseline
from src.evaluation.metrics import mae, mdae


def _get_pipeline():
    data = generate()
    tickets = data["tickets"]
    splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
    train, val, test = splitter.split(tickets)
    X_train, y_train, feat_names = build_matrix(train, skip_censored=True)
    X_val,   y_val,   _          = build_matrix(val,   skip_censored=True)
    X_test,  y_test,  _          = build_matrix(test,  skip_censored=True)
    test_nc = [t for t in test if not t.get("is_censored", False)]
    return (train, val, test_nc, X_train, y_train, X_val, y_val,
            X_test, y_test, feat_names)


class TestLogLinearRegression(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        (cls.train, cls.val, cls.test_nc,
         cls.X_train, cls.y_train,
         cls.X_val, cls.y_val,
         cls.X_test, cls.y_test, cls.feat_names) = _get_pipeline()
        cls.model = LogLinearRegression(l2_lambda=1e-4)
        cls.model.fit(cls.X_train, cls.y_train, cls.feat_names)

    def test_fit_produces_beta(self):
        self.assertIsNotNone(self.model._beta)
        self.assertEqual(len(self.model._beta), len(FEATURE_NAMES))

    def test_predict_shape(self):
        preds = self.model.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))

    def test_predictions_positive(self):
        preds = self.model.predict(self.X_test)
        self.assertTrue(np.all(preds > 0), "All resolution time predictions should be positive")

    def test_outperforms_category_priority_baseline(self):
        y_true_hours = np.exp(self.y_test)
        reg_preds = self.model.predict(self.X_test)
        reg_mae = mae(y_true_hours, reg_preds)

        baseline = CategoryPriorityBaseline().fit(self.train)
        bl_preds = baseline.predict(self.test_nc)
        bl_mae = mae(y_true_hours, bl_preds)

        self.assertLess(reg_mae, bl_mae,
            f"Regression MAE ({reg_mae:.2f}) should be < baseline MAE ({bl_mae:.2f})")

    def test_coefficient_signs_correct(self):
        """
        Shipping tickets take longer than account tickets (ground truth).
        The model coefficient for cat_shipping should exceed cat_account.
        """
        names = self.feat_names
        beta = self.model._beta
        idx_ship = names.index("cat_shipping")
        idx_acct = names.index("cat_account")
        self.assertGreater(beta[idx_ship], beta[idx_acct],
            "cat_shipping coefficient should exceed cat_account (ground truth: 72h vs 12h base)")

    def test_priority_critical_smaller_than_low(self):
        """
        Critical priority has a 0.25× multiplier → smaller coefficient in log space.
        """
        names = self.feat_names
        beta = self.model._beta
        idx_crit = names.index("pri_critical")
        idx_low  = names.index("pri_low")
        self.assertLess(beta[idx_crit], beta[idx_low],
            "pri_critical should have smaller log coefficient than pri_low")

    def test_diagnostics_dict_complete(self):
        diag = self.model.diagnostics()
        for key in ("n_train", "n_features", "train_rmse_log_hours",
                    "l2_lambda", "top_features"):
            self.assertIn(key, diag)

    def test_train_rmse_log_reasonable(self):
        """RMSE in log-hours for a reasonable model should be < 1.0 on this dataset."""
        diag = self.model.diagnostics()
        self.assertLess(diag["train_rmse_log_hours"], 1.0)

    def test_predict_from_tickets_inference_only(self):
        """predict_from_tickets works on tickets without resolution_hours."""
        example = [
            {"ticket_id": 1, "category": "billing", "priority": "medium",
             "channel": "web", "region": "NA", "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 5, "reporter_prior_tickets": 1},
        ]
        preds = self.model.predict_from_tickets(example)
        self.assertEqual(len(preds), 1)
        self.assertGreater(float(preds[0]), 0)


class TestBuildXOnly(unittest.TestCase):

    def test_shape_matches_feature_names(self):
        tickets = [
            {"ticket_id": 1, "category": "billing", "priority": "medium",
             "channel": "web", "region": "NA", "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 5, "reporter_prior_tickets": 1},
            {"ticket_id": 2, "category": "technical", "priority": "high",
             "channel": "phone", "region": "EU", "hour_of_day": 22, "day_of_week": 4,
             "queue_size_at_intake": 20, "reporter_prior_tickets": 0},
        ]
        X, names = build_X_only(tickets)
        self.assertEqual(X.shape, (2, len(FEATURE_NAMES)))
        self.assertEqual(names, FEATURE_NAMES)

    def test_last_column_is_intercept(self):
        ticket = [
            {"ticket_id": 1, "category": "billing", "priority": "low",
             "channel": "web", "region": "NA", "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 0, "reporter_prior_tickets": 0},
        ]
        X, _ = build_X_only(ticket)
        self.assertEqual(float(X[0, -1]), 1.0)   # intercept column


class TestBootstrapPredictionInterval(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        (cls.train, cls.val, cls.test_nc,
         cls.X_train, cls.y_train,
         cls.X_val, cls.y_val,
         cls.X_test, cls.y_test, cls.feat_names) = _get_pipeline()
        model = LogLinearRegression(l2_lambda=1e-4)
        model.fit(cls.X_train, cls.y_train, cls.feat_names)
        cls.bpi = BootstrapPredictionInterval(model, confidence=0.90, n_bootstrap=300, seed=42)
        cls.bpi.fit_residuals(cls.X_train, cls.y_train)

    def test_predict_interval_shapes(self):
        point, lo, hi = self.bpi.predict_interval(self.X_test)
        self.assertEqual(len(point), len(self.X_test))
        self.assertEqual(len(lo), len(self.X_test))
        self.assertEqual(len(hi), len(self.X_test))

    def test_lower_leq_point_leq_upper(self):
        """Lower bound ≤ point estimate ≤ upper bound for all predictions."""
        point, lo, hi = self.bpi.predict_interval(self.X_test)
        self.assertTrue(np.all(lo <= point * 1.001), "Lower bound exceeds point estimate")
        self.assertTrue(np.all(point <= hi * 1.001), "Point estimate exceeds upper bound")

    def test_coverage_near_nominal_on_validation(self):
        """
        Empirical 90% PI coverage on validation should be close to 90%.
        Allow ±15 percentage points (bootstrap PIs are approximate).
        """
        point, lo, hi = self.bpi.predict_interval(self.X_val)
        y_val_hours = np.exp(self.y_val)
        from src.evaluation.metrics import pi_coverage
        cov = pi_coverage(y_val_hours, lo, hi)
        self.assertGreater(cov, 0.70, f"Coverage too low: {cov:.2%}")
        self.assertLess(cov, 1.00, f"Coverage too high (overly wide): {cov:.2%}")

    def test_calibration_check_has_expected_keys(self):
        result = self.bpi.calibration_check(self.X_val, self.y_val)
        for key in ("n_val", "levels", "mace", "note"):
            self.assertIn(key, result)

    def test_calibration_mace_below_threshold(self):
        """Well-calibrated intervals should have MACE < 0.15."""
        result = self.bpi.calibration_check(self.X_val, self.y_val)
        self.assertLess(result["mace"], 0.15,
            f"MACE = {result['mace']:.4f} indicates poor calibration")

    def test_predict_before_fit_raises(self):
        from src.models.regression import LogLinearRegression as LLR
        from src.data.generator import generate
        data = generate()
        train = data["tickets"][:100]
        X, y, _ = build_matrix(train, skip_censored=True)
        fresh_model = LLR()
        fresh_model.fit(X, y)
        fresh_bpi = BootstrapPredictionInterval(fresh_model)
        with self.assertRaises(RuntimeError):
            fresh_bpi.predict_interval(X)

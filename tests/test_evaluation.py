"""
Tests for evaluation metrics and diagnostics.

Verifies:
  - MAE, MdAE, MAPE, RMSLE computed correctly on known examples
  - PI coverage is correct
  - Routing recommendation outputs correct tier labels
  - Per-category errors computed correctly
  - NYC311 adapter is disabled by default (opt-in guard)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import unittest
import numpy as np

from src.evaluation.metrics import mae, mdae, mape, rmsle, pi_coverage, pi_width, evaluate_model
from src.evaluation.diagnostics import (
    residual_diagnostics, per_category_errors, censoring_report, routing_recommendation,
)


class TestMAE(unittest.TestCase):

    def test_zero_error(self):
        y = [10.0, 20.0, 30.0]
        self.assertAlmostEqual(mae(y, y), 0.0, places=8)

    def test_known_mae(self):
        y_true = [10.0, 20.0, 30.0]
        y_pred = [12.0, 18.0, 33.0]
        expected = (2.0 + 2.0 + 3.0) / 3
        self.assertAlmostEqual(mae(y_true, y_pred), expected, places=6)

    def test_symmetry(self):
        y_true = [10.0, 20.0]
        y_pred = [15.0, 15.0]
        self.assertAlmostEqual(mae(y_true, y_pred), mae(y_pred, y_true), places=8)


class TestMdAE(unittest.TestCase):

    def test_known_mdae(self):
        y_true = [10.0, 20.0, 30.0, 100.0]  # outlier at 100
        y_pred = [11.0, 18.0, 31.0,   5.0]  # large error for outlier
        errors = sorted([1.0, 2.0, 1.0, 95.0])   # = [1.0, 1.0, 2.0, 95.0]
        expected = (errors[1] + errors[2]) / 2    # median of even-length list = 1.5
        self.assertAlmostEqual(mdae(y_true, y_pred), expected, places=5)

    def test_mdae_robust_to_outlier(self):
        """MdAE should be much smaller than MAE when one outlier error is huge."""
        y_true = [10.0] * 10 + [10.0]
        y_pred = [11.0] * 10 + [1000.0]  # one huge error
        self.assertLess(mdae(y_true, y_pred), mae(y_true, y_pred))


class TestMAPE(unittest.TestCase):

    def test_zero_mape(self):
        y = [10.0, 20.0, 30.0]
        self.assertAlmostEqual(mape(y, y), 0.0, places=5)

    def test_known_mape(self):
        y_true = [100.0]
        y_pred = [110.0]
        self.assertAlmostEqual(mape(y_true, y_pred), 10.0, places=4)

    def test_no_division_by_zero(self):
        y_true = [0.0, 10.0]
        y_pred = [5.0,  9.0]
        result = mape(y_true, y_pred)
        self.assertTrue(math.isfinite(result))


class TestRMSLE(unittest.TestCase):

    def test_zero_rmsle(self):
        y = [1.0, 10.0, 100.0]
        self.assertAlmostEqual(rmsle(y, y), 0.0, places=8)

    def test_penalizes_underestimate_more(self):
        """rmsle(100, 50) > rmsle(100, 150) — underestimates penalized more."""
        under = rmsle([100.0], [50.0])
        over  = rmsle([100.0], [150.0])
        self.assertGreater(under, over)


class TestPICoverage(unittest.TestCase):

    def test_all_covered(self):
        y_true = [10.0, 20.0, 30.0]
        lo     = [5.0,  15.0, 25.0]
        hi     = [15.0, 25.0, 35.0]
        self.assertAlmostEqual(pi_coverage(y_true, lo, hi), 1.0, places=5)

    def test_none_covered(self):
        y_true = [10.0, 20.0, 30.0]
        lo     = [15.0, 25.0, 35.0]  # all intervals start above true
        hi     = [20.0, 30.0, 40.0]
        self.assertAlmostEqual(pi_coverage(y_true, lo, hi), 0.0, places=5)

    def test_partial_coverage(self):
        y_true = [10.0, 20.0]
        lo     = [5.0,  25.0]   # first covered, second not
        hi     = [15.0, 30.0]
        self.assertAlmostEqual(pi_coverage(y_true, lo, hi), 0.5, places=5)


class TestPIWidth(unittest.TestCase):

    def test_known_width(self):
        lo = [5.0, 10.0]
        hi = [15.0, 20.0]
        self.assertAlmostEqual(pi_width(lo, hi), 10.0, places=5)


class TestEvaluateModel(unittest.TestCase):

    def test_all_keys_present_without_pi(self):
        result = evaluate_model("TestModel", [10.0, 20.0], [11.0, 19.0])
        for key in ("model", "n", "mae_hours", "mdae_hours", "mape_pct", "rmsle"):
            self.assertIn(key, result)
        self.assertNotIn("pi_coverage", result)

    def test_pi_keys_present_with_intervals(self):
        result = evaluate_model(
            "TestModel", [10.0, 20.0], [11.0, 19.0],
            lower=[5.0, 15.0], upper=[15.0, 25.0],
            nominal_coverage=0.90,
        )
        self.assertIn("pi_coverage", result)
        self.assertIn("pi_width_hours", result)
        self.assertIn("coverage_gap", result)


class TestResidualDiagnostics(unittest.TestCase):

    def test_zero_residuals_no_bias(self):
        y = [10.0, 20.0, 30.0]
        result = residual_diagnostics(y, y)
        self.assertAlmostEqual(result["mean_log_residual"], 0.0, places=5)
        self.assertFalse(result["bias_flag"])

    def test_systematic_overpredict_flagged(self):
        y_true = [10.0, 20.0, 30.0]
        y_pred = [30.0, 60.0, 90.0]  # 3× overestimate
        result = residual_diagnostics(y_true, y_pred)
        self.assertTrue(result["bias_flag"])
        self.assertLess(result["mean_log_residual"], 0)  # negative = over-prediction


class TestPerCategoryErrors(unittest.TestCase):

    def test_all_categories_in_output(self):
        from src.data.generator import generate
        from src.features.splits import ChronologicalSplit
        from src.features.engineer import build_matrix
        from src.models.regression import LogLinearRegression

        data = generate()
        tickets = data["tickets"]
        splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
        train, _, test = splitter.split(tickets)
        test_nc = [t for t in test if not t.get("is_censored", False)]

        X_train, y_train, feat_names = build_matrix(train, skip_censored=True)
        X_test,  y_test,  _          = build_matrix(test_nc, skip_censored=True)

        model = LogLinearRegression().fit(X_train, y_train, feat_names)
        preds = model.predict(X_test).tolist()

        cat_errors = per_category_errors(test_nc, preds)
        cats_in_output = {r["category"] for r in cat_errors}
        expected_cats = {"billing", "technical", "account", "shipping", "other"}
        self.assertEqual(cats_in_output, expected_cats)

    def test_mae_non_negative(self):
        tickets = [
            {"category": "billing", "priority": "low", "resolution_hours": 10.0,
             "is_censored": False, "ticket_id": 1,
             "channel": "web", "region": "NA", "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 0, "reporter_prior_tickets": 0},
        ]
        result = per_category_errors(tickets, [12.0])
        for r in result:
            self.assertGreaterEqual(r["mae_hours"], 0)


class TestCensoringReport(unittest.TestCase):

    def test_all_censored(self):
        tickets = [{"is_censored": True}, {"is_censored": True}]
        rpt = censoring_report(tickets)
        self.assertEqual(rpt["n_censored"], 2)
        self.assertAlmostEqual(rpt["censored_pct"], 100.0, places=1)

    def test_none_censored(self):
        tickets = [{"is_censored": False}] * 5
        rpt = censoring_report(tickets)
        self.assertEqual(rpt["n_censored"], 0)
        self.assertAlmostEqual(rpt["censored_pct"], 0.0, places=1)


class TestRoutingRecommendation(unittest.TestCase):

    def test_critical_short_ticket_self_service(self):
        rec = routing_recommendation(2.0, 1.0)
        self.assertIn("Self-Service", rec)

    def test_standard_support(self):
        rec = routing_recommendation(12.0, 5.0)
        self.assertIn("Standard Support", rec)

    def test_specialist_queue(self):
        rec = routing_recommendation(48.0, 20.0)
        self.assertIn("Specialist Queue", rec)

    def test_escalation_track(self):
        rec = routing_recommendation(100.0, 50.0)
        self.assertIn("Escalation Track", rec)


class TestNYC311AdapterOptIn(unittest.TestCase):
    """Verify the NYC 311 adapter requires explicit opt-in."""

    def test_disabled_by_default_raises(self):
        from src.adapters.nyc311_adapter import NYC311Adapter
        adapter = NYC311Adapter()
        with self.assertRaises(RuntimeError) as ctx:
            adapter.fetch(limit=1)
        self.assertIn("opt-in", str(ctx.exception).lower())

    def test_map_row_does_not_include_post_intake_fields(self):
        """
        _map_row() should not include fields that are blocked as leaky.
        """
        from src.adapters.nyc311_adapter import NYC311Adapter
        from src.features.engineer import LEAKY_FEATURES
        adapter = NYC311Adapter()
        raw_row = {
            "unique_key": "ABC123",
            "created_date": "2024-01-15T10:00:00.000",
            "complaint_type": "HEAT/HOT WATER",
            "descriptor": "building-wide",
            "open_data_channel_type": "PHONE",
            "borough": "BROOKLYN",
            "status": "Closed",
            "closed_date": "2024-01-16T14:00:00.000",
            # These post-intake fields exist in the raw row but should NOT appear in output:
            "agency_name": "HPD",
            "resolution_description": "The condition was corrected.",
        }
        mapped = adapter._map_row(raw_row)
        # None of the leaky fields (excluding the target pair) should appear
        leaky_in_mapped = set(mapped.keys()) & (LEAKY_FEATURES - {"resolution_hours", "is_censored"})
        self.assertEqual(leaky_in_mapped, set(),
            f"Leaky fields found in mapped row: {leaky_in_mapped}")

    def test_map_row_produces_standard_schema(self):
        from src.adapters.nyc311_adapter import NYC311Adapter
        adapter = NYC311Adapter()
        raw_row = {
            "unique_key": "XYZ", "created_date": "2024-02-01T08:00:00.000",
            "complaint_type": "HEAT/HOT WATER", "descriptor": "urgent",
            "open_data_channel_type": "ONLINE", "borough": "MANHATTAN",
            "status": "Closed", "closed_date": "2024-02-02T12:00:00.000",
        }
        mapped = adapter._map_row(raw_row)
        required = {"ticket_id", "created_at", "category", "priority", "channel",
                    "region", "hour_of_day", "day_of_week", "queue_size_at_intake",
                    "reporter_prior_tickets", "resolution_hours", "is_censored"}
        for field in required:
            self.assertIn(field, mapped)

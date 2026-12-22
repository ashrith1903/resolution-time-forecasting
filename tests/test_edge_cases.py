"""
Edge-case and boundary tests.

Covers: empty ticket lists, single-ticket dataset, all-censored data,
perfect predictions, zero queue size, midnight/boundary hours, identical
feature vectors for different tickets.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import unittest
import numpy as np

from src.features.engineer import (
    validate_features, LeakageError, build_matrix, build_X_only,
    ticket_to_features, FEATURE_NAMES,
)
from src.features.splits import ChronologicalSplit
from src.models.baselines import GlobalMedianBaseline, CategoryMedianBaseline
from src.models.regression import LogLinearRegression
from src.evaluation.metrics import mae, mdae, mape, rmsle, pi_coverage


class TestTicketToFeatures(unittest.TestCase):

    def _base_ticket(self, **overrides):
        t = {
            "category": "billing", "priority": "medium", "channel": "web",
            "region": "NA", "hour_of_day": 10, "day_of_week": 1,
            "queue_size_at_intake": 0, "reporter_prior_tickets": 0,
        }
        t.update(overrides)
        return t

    def test_feature_vector_length(self):
        row = ticket_to_features(self._base_ticket())
        self.assertEqual(len(row), len(FEATURE_NAMES))

    def test_one_hot_sum_per_group(self):
        """Each one-hot group should sum to exactly 1."""
        row = ticket_to_features(self._base_ticket())
        # Category (5), priority (4), channel (4), region (3)
        cat  = row[0:5]
        pri  = row[5:9]
        chan = row[9:13]
        reg  = row[13:16]
        for group, name in [(cat, "category"), (pri, "priority"),
                            (chan, "channel"), (reg, "region")]:
            self.assertAlmostEqual(sum(group), 1.0, places=5, msg=f"{name} one-hot doesn't sum to 1")

    def test_intercept_is_one(self):
        row = ticket_to_features(self._base_ticket())
        self.assertEqual(row[-1], 1.0)

    def test_midnight_hour(self):
        """Hour 0 should not crash and produce valid cyclical features."""
        row = ticket_to_features(self._base_ticket(hour_of_day=0))
        self.assertEqual(len(row), len(FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(v) for v in row))

    def test_zero_queue_and_prior(self):
        row = ticket_to_features(self._base_ticket(queue_size_at_intake=0,
                                                    reporter_prior_tickets=0))
        # log1p(0) = 0.0
        self.assertAlmostEqual(row[FEATURE_NAMES.index("log_queue")], 0.0, places=8)
        self.assertAlmostEqual(row[FEATURE_NAMES.index("log_prior_tickets")], 0.0, places=8)

    def test_different_categories_give_different_vectors(self):
        billing   = ticket_to_features(self._base_ticket(category="billing"))
        technical = ticket_to_features(self._base_ticket(category="technical"))
        self.assertNotEqual(billing, technical)


class TestBuildMatrixEdgeCases(unittest.TestCase):

    def test_all_censored_raises(self):
        from src.data.generator import generate
        data = generate()
        # Force all censored
        tickets = [dict(t, is_censored=True) for t in data["tickets"][:10]]
        with self.assertRaises(ValueError, msg="Should raise if no uncensored tickets"):
            build_matrix(tickets, skip_censored=True)

    def test_skip_censored_false_uses_all(self):
        """skip_censored=False should include censored rows in X."""
        from src.data.generator import generate
        data = generate()
        tickets = data["tickets"][:50]
        n_all  = len(tickets)
        X, y, _ = build_matrix(tickets, skip_censored=False)
        # We allow that all 50 are included (or fewer if truly they have no resolution_hours=None)
        self.assertLessEqual(len(X), n_all)
        self.assertGreater(len(X), 0)


class TestBaselineEdgeCases(unittest.TestCase):

    def test_global_median_single_ticket(self):
        ticket = [{"category": "billing", "priority": "low",
                   "resolution_hours": 42.0, "is_censored": False,
                   "ticket_id": 1, "channel": "web", "region": "NA",
                   "hour_of_day": 10, "day_of_week": 1,
                   "queue_size_at_intake": 0, "reporter_prior_tickets": 0}]
        model = GlobalMedianBaseline().fit(ticket)
        pred = model.predict(ticket)
        self.assertAlmostEqual(pred[0], 42.0, places=5)

    def test_category_median_all_same_category(self):
        tickets = [
            {"category": "billing", "priority": "low",
             "resolution_hours": float(h), "is_censored": False,
             "ticket_id": i, "channel": "web", "region": "NA",
             "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 0, "reporter_prior_tickets": 0}
            for i, h in enumerate([10.0, 20.0, 30.0])
        ]
        model = CategoryMedianBaseline().fit(tickets)
        preds = model.predict(tickets)
        # All predictions should be the same median
        self.assertEqual(len(set(round(p, 5) for p in preds)), 1)

    def test_predict_empty_list(self):
        """Predicting on empty list should return empty list."""
        tickets = [{"category": "billing", "priority": "low",
                    "resolution_hours": 10.0, "is_censored": False,
                    "ticket_id": 1, "channel": "web", "region": "NA",
                    "hour_of_day": 10, "day_of_week": 1,
                    "queue_size_at_intake": 0, "reporter_prior_tickets": 0}]
        model = GlobalMedianBaseline().fit(tickets)
        self.assertEqual(model.predict([]), [])


class TestRegressionEdgeCases(unittest.TestCase):

    def test_predict_before_fit_raises(self):
        model = LogLinearRegression()
        X = np.ones((5, len(FEATURE_NAMES)))
        with self.assertRaises(RuntimeError):
            model.predict(X)

    def test_identical_rows_same_prediction(self):
        """Two identical feature vectors should produce the same prediction."""
        from src.data.generator import generate
        data = generate()
        train = data["tickets"][:200]
        X, y, feat_names = build_matrix(train, skip_censored=True)
        model = LogLinearRegression().fit(X, y, feat_names)

        example = [
            {"category": "billing", "priority": "medium", "channel": "web",
             "region": "NA", "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 5, "reporter_prior_tickets": 1},
            {"category": "billing", "priority": "medium", "channel": "web",
             "region": "NA", "hour_of_day": 10, "day_of_week": 1,
             "queue_size_at_intake": 5, "reporter_prior_tickets": 1},
        ]
        X_ex, _ = build_X_only(example)
        preds = model.predict(X_ex)
        self.assertAlmostEqual(float(preds[0]), float(preds[1]), places=8)


class TestMetricsEdgeCases(unittest.TestCase):

    def test_mae_single_value(self):
        self.assertAlmostEqual(mae([10.0], [12.0]), 2.0, places=8)

    def test_mape_zero_true_no_crash(self):
        result = mape([0.0], [5.0])
        self.assertTrue(math.isfinite(result))

    def test_rmsle_negative_pred_clipped(self):
        """rmsle clips negative predictions to 0 to avoid log(negative)."""
        result = rmsle([10.0], [-5.0])
        self.assertTrue(math.isfinite(result))

    def test_pi_coverage_edge_boundary(self):
        """True value exactly at the boundary should be counted as covered."""
        y    = [5.0]
        lo   = [5.0]
        hi   = [10.0]
        self.assertAlmostEqual(pi_coverage(y, lo, hi), 1.0, places=5)


class TestSplitEdgeWithCensoring(unittest.TestCase):

    def test_all_censored_still_splits_correctly(self):
        """Even if all tickets are censored, the split still works (they're just filtered out for training)."""
        tickets = [
            {"ticket_id": i, "created_at": f"2024-0{(i%6)+1}-{(i%28)+1:02d}T10:00:00Z",
             "category": "billing", "priority": "low",
             "resolution_hours": 10.0, "is_censored": True,
             "channel": "web", "region": "NA", "hour_of_day": 10, "day_of_week": 0,
             "queue_size_at_intake": 0, "reporter_prior_tickets": 0}
            for i in range(20)
        ]
        splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
        train, val, test = splitter.split(tickets)
        self.assertEqual(len(train) + len(val) + len(test), 20)


if __name__ == "__main__":
    unittest.main()

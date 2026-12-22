"""
Tests for baseline models.

Baselines are the reference bars that any ML model must exceed.
Tests verify: fit/predict contract, fallback behavior, monotonicity of errors,
and that more granular baselines outperform simpler ones on this dataset.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import statistics

from src.models.baselines import (
    GlobalMedianBaseline,
    CategoryMedianBaseline,
    PriorityMedianBaseline,
    CategoryPriorityBaseline,
)
from src.evaluation.metrics import mae, mdae


def _make_tickets(specs: list[dict]) -> list[dict]:
    """Helper to build minimal ticket dicts for testing."""
    base = {"channel": "web", "region": "NA", "hour_of_day": 10,
            "day_of_week": 1, "queue_size_at_intake": 5,
            "reporter_prior_tickets": 1, "is_censored": False}
    tickets = []
    for i, sp in enumerate(specs):
        t = {**base, "ticket_id": i + 1, **sp}
        tickets.append(t)
    return tickets


class TestGlobalMedianBaseline(unittest.TestCase):

    def test_predicts_global_median(self):
        tickets = _make_tickets([
            {"category": "billing", "priority": "low", "resolution_hours": 10.0},
            {"category": "technical", "priority": "medium", "resolution_hours": 20.0},
            {"category": "account", "priority": "high", "resolution_hours": 30.0},
        ])
        model = GlobalMedianBaseline().fit(tickets)
        preds = model.predict(tickets)
        expected = statistics.median([10.0, 20.0, 30.0])
        for p in preds:
            self.assertAlmostEqual(p, expected, places=5)

    def test_all_predictions_identical(self):
        tickets = _make_tickets([
            {"category": "billing", "priority": "low", "resolution_hours": h}
            for h in [5.0, 15.0, 25.0, 35.0, 50.0]
        ])
        model = GlobalMedianBaseline().fit(tickets)
        preds = model.predict(tickets)
        self.assertEqual(len(set(preds)), 1)

    def test_predict_before_fit_raises(self):
        model = GlobalMedianBaseline()
        with self.assertRaises(RuntimeError):
            model.predict([])

    def test_censored_excluded_from_fit(self):
        tickets = _make_tickets([
            {"category": "billing", "priority": "low",
             "resolution_hours": 10.0, "is_censored": False},
            {"category": "billing", "priority": "low",
             "resolution_hours": 1.0, "is_censored": True},  # should be ignored
        ])
        model = GlobalMedianBaseline().fit(tickets)
        # Median of [10.0] = 10.0 (censored value of 1.0 excluded)
        self.assertAlmostEqual(model.predict(tickets[:1])[0], 10.0, places=5)

    def test_name_attribute(self):
        self.assertEqual(GlobalMedianBaseline().name, "GlobalMedian")


class TestCategoryMedianBaseline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tickets = _make_tickets([
            {"category": "billing",   "priority": "low",    "resolution_hours": 20.0},
            {"category": "billing",   "priority": "medium", "resolution_hours": 24.0},
            {"category": "technical", "priority": "low",    "resolution_hours": 40.0},
            {"category": "technical", "priority": "medium", "resolution_hours": 44.0},
            {"category": "account",   "priority": "low",    "resolution_hours": 10.0},
        ])
        cls.model = CategoryMedianBaseline().fit(cls.tickets)

    def test_billing_prediction_is_billing_median(self):
        billing_ticket = _make_tickets([
            {"category": "billing", "priority": "low", "resolution_hours": 0}
        ])
        pred = self.model.predict(billing_ticket)[0]
        self.assertAlmostEqual(pred, statistics.median([20.0, 24.0]), places=5)

    def test_technical_prediction_is_technical_median(self):
        tkt = _make_tickets([{"category": "technical", "priority": "low", "resolution_hours": 0}])
        pred = self.model.predict(tkt)[0]
        self.assertAlmostEqual(pred, statistics.median([40.0, 44.0]), places=5)

    def test_unseen_category_falls_back_to_global(self):
        """An unseen category at inference time should fall back to global median."""
        tkt = _make_tickets([{"category": "shipping", "priority": "low", "resolution_hours": 0}])
        pred = self.model.predict(tkt)[0]
        all_hours = [20.0, 24.0, 40.0, 44.0, 10.0]
        self.assertAlmostEqual(pred, statistics.median(all_hours), places=5)

    def test_name_attribute(self):
        self.assertEqual(self.model.name, "CategoryMedian")


class TestCategoryPriorityBaseline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tickets = _make_tickets([
            {"category": "billing",   "priority": "low",    "resolution_hours": 24.0},
            {"category": "billing",   "priority": "high",   "resolution_hours": 8.0},
            {"category": "technical", "priority": "low",    "resolution_hours": 48.0},
            {"category": "technical", "priority": "medium", "resolution_hours": 36.0},
        ])
        cls.model = CategoryPriorityBaseline().fit(cls.tickets)

    def test_billing_low_prediction(self):
        tkt = _make_tickets([{"category": "billing", "priority": "low", "resolution_hours": 0}])
        pred = self.model.predict(tkt)[0]
        self.assertAlmostEqual(pred, 24.0, places=5)

    def test_billing_high_prediction(self):
        tkt = _make_tickets([{"category": "billing", "priority": "high", "resolution_hours": 0}])
        pred = self.model.predict(tkt)[0]
        self.assertAlmostEqual(pred, 8.0, places=5)

    def test_unseen_cross_product_falls_to_category(self):
        """billing + critical not in training → fall back to billing median."""
        tkt = _make_tickets([{"category": "billing", "priority": "critical", "resolution_hours": 0}])
        pred = self.model.predict(tkt)[0]
        billing_median = statistics.median([24.0, 8.0])
        self.assertAlmostEqual(pred, billing_median, places=5)


class TestBaselineOrdering(unittest.TestCase):
    """
    More granular baselines should outperform simpler ones on the generated data.
    CategoryPriorityMedian ≤ CategoryMedian ≤ GlobalMedian in terms of MdAE.
    """

    @classmethod
    def setUpClass(cls):
        from src.data.generator import generate
        from src.features.splits import ChronologicalSplit
        data = generate()
        tickets = data["tickets"]
        splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
        train, _, test = splitter.split(tickets)
        test_nc = [t for t in test if not t.get("is_censored", False)]

        cls.gm   = GlobalMedianBaseline().fit(train)
        cls.cm   = CategoryMedianBaseline().fit(train)
        cls.cpm  = CategoryPriorityBaseline().fit(train)
        cls.test = test_nc

    def test_category_median_better_than_global_median(self):
        y_true = [t["resolution_hours"] for t in self.test]
        global_mdae   = mdae(y_true, self.gm.predict(self.test))
        category_mdae = mdae(y_true, self.cm.predict(self.test))
        self.assertLessEqual(category_mdae, global_mdae * 1.05,
            "CategoryMedian should be at least as good as GlobalMedian")

    def test_cpm_better_than_category_median(self):
        y_true = [t["resolution_hours"] for t in self.test]
        cm_mdae  = mdae(y_true, self.cm.predict(self.test))
        cpm_mdae = mdae(y_true, self.cpm.predict(self.test))
        self.assertLessEqual(cpm_mdae, cm_mdae * 1.05,
            "CategoryPriorityMedian should be at least as good as CategoryMedian")

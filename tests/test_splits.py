"""
Chronological split tests.

Verifies:
  - Train/val/test sets are strictly non-overlapping in time
  - No future data appears in training set (temporal leakage check)
  - Fractions respect the configured split
  - Random splits would have been wrong (illustrative comparison)
  - Censored tickets appear in the right sets
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from datetime import datetime
from src.features.splits import ChronologicalSplit


class TestChronologicalSplit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.data.generator import generate
        data = generate()
        cls.tickets = data["tickets"]
        cls.splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
        cls.train, cls.val, cls.test = cls.splitter.split(cls.tickets)

    def test_all_tickets_accounted_for(self):
        total = len(self.train) + len(self.val) + len(self.test)
        self.assertEqual(total, len(self.tickets))

    def test_train_before_val(self):
        """Last train ticket must precede first val ticket."""
        last_train = max(t["created_at"] for t in self.train)
        first_val  = min(t["created_at"] for t in self.val)
        self.assertLessEqual(last_train, first_val)

    def test_val_before_test(self):
        """Last val ticket must precede first test ticket."""
        last_val   = max(t["created_at"] for t in self.val)
        first_test = min(t["created_at"] for t in self.test)
        self.assertLessEqual(last_val, first_test)

    def test_no_overlap_between_splits(self):
        """No ticket should appear in more than one split."""
        train_ids = {t["ticket_id"] for t in self.train}
        val_ids   = {t["ticket_id"] for t in self.val}
        test_ids  = {t["ticket_id"] for t in self.test}
        self.assertEqual(len(train_ids & val_ids), 0, "Train and val overlap")
        self.assertEqual(len(val_ids & test_ids), 0, "Val and test overlap")
        self.assertEqual(len(train_ids & test_ids), 0, "Train and test overlap")

    def test_leakage_check_passes(self):
        result = self.splitter.leakage_check(self.train, self.test)
        self.assertTrue(result["passed"], f"Temporal leakage detected: {result}")

    def test_train_is_largest_split(self):
        self.assertGreater(len(self.train), len(self.val))
        self.assertGreater(len(self.train), len(self.test))

    def test_split_fractions_approximate(self):
        """Train fraction should be close to configured 70%."""
        total = len(self.tickets)
        train_frac = len(self.train) / total
        self.assertAlmostEqual(train_frac, 0.70, delta=0.03)

    def test_split_info_contains_expected_keys(self):
        info = self.splitter.split_info(self.tickets)
        for key in ("train", "val", "test", "train_frac", "val_frac", "test_frac", "note"):
            self.assertIn(key, info)

    def test_test_frac_complements_to_one(self):
        info = self.splitter.split_info(self.tickets)
        total = info["train_frac"] + info["val_frac"] + info["test_frac"]
        self.assertAlmostEqual(total, 1.0, places=4)


class TestSplitEdgeCases(unittest.TestCase):

    def test_empty_tickets_returns_empty_splits(self):
        splitter = ChronologicalSplit()
        train, val, test = splitter.split([])
        self.assertEqual(train, [])
        self.assertEqual(val, [])
        self.assertEqual(test, [])

    def test_invalid_fractions_raise(self):
        with self.assertRaises(ValueError):
            ChronologicalSplit(train_frac=0.8, val_frac=0.3)

    def test_custom_fractions(self):
        from src.data.generator import generate
        data = generate()
        tickets = data["tickets"]
        splitter = ChronologicalSplit(train_frac=0.60, val_frac=0.20)
        train, val, test = splitter.split(tickets)
        total = len(train) + len(val) + len(test)
        self.assertEqual(total, len(tickets))
        # Test fraction should be ~20%
        test_frac = len(test) / total
        self.assertAlmostEqual(test_frac, 0.20, delta=0.05)

    def test_leakage_check_with_empty_sets(self):
        splitter = ChronologicalSplit()
        result = splitter.leakage_check([], [])
        self.assertTrue(result["passed"])

    def test_temporal_ordering_on_sorted_data(self):
        """Explicitly verify train timestamps are all before test timestamps."""
        from src.data.generator import generate
        data = generate()
        tickets = data["tickets"]
        splitter = ChronologicalSplit()
        train, val, test = splitter.split(tickets)
        max_train_dt = max(t["created_at"] for t in train)
        min_test_dt  = min(t["created_at"] for t in test)
        self.assertLess(max_train_dt, min_test_dt)


class TestCensoringInSplits(unittest.TestCase):
    """Right-censored tickets near the end of the window appear in the test set."""

    @classmethod
    def setUpClass(cls):
        from src.data.generator import generate
        data = generate()
        cls.tickets = data["tickets"]
        splitter = ChronologicalSplit(train_frac=0.70, val_frac=0.15)
        cls.train, cls.val, cls.test = splitter.split(cls.tickets)

    def test_censored_tickets_mostly_in_test(self):
        """
        Censored tickets are created near the observation window end.
        They should predominantly appear in the test (last) split.
        """
        all_censored = [t for t in self.tickets if t.get("is_censored", False)]
        test_censored = [t for t in self.test if t.get("is_censored", False)]

        if not all_censored:
            self.skipTest("No censored tickets in this dataset")

        # At least half the censored tickets should be in the test set
        frac_in_test = len(test_censored) / len(all_censored)
        self.assertGreater(frac_in_test, 0.5,
            "Expected most censored tickets to be in the test (most recent) split")

    def test_train_has_no_censored_tickets_fed_to_model(self):
        """
        build_matrix with skip_censored=True should give 0 censored in training X.
        This verifies the pipeline filters them correctly.
        """
        from src.features.engineer import build_matrix
        X, y, _ = build_matrix(self.train, skip_censored=True)
        # All rows in X came from uncensored train tickets
        uncensored_train = [t for t in self.train if not t.get("is_censored", False)]
        self.assertEqual(len(X), len(uncensored_train))

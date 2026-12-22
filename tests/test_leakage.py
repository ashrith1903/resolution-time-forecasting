"""
Formal leakage detection tests.

These tests verify that LeakageError is raised programmatically when any
post-intake field is included in the feature set. This is not just convention —
the error must be raised by the code itself so that a data pipeline that
accidentally includes post-intake columns fails loudly at build time.

Fields blocked (post-intake):
  assignee_id, escalated, close_reason, department, resolution_category,
  resolution_hours, is_censored
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from src.features.engineer import validate_features, LeakageError, LEAKY_FEATURES, FEATURE_NAMES
from src.evaluation.metrics import leakage_check


class TestValidateFeatures(unittest.TestCase):

    def test_clean_feature_set_no_error(self):
        """Standard intake-time features should pass without raising."""
        clean = ["category", "priority", "channel", "region",
                 "hour_of_day", "day_of_week", "queue_size_at_intake",
                 "reporter_prior_tickets"]
        validate_features(clean)   # must not raise

    def test_assignee_id_raises(self):
        with self.assertRaises(LeakageError) as ctx:
            validate_features(["category", "assignee_id"])
        self.assertIn("assignee_id", str(ctx.exception))

    def test_escalated_raises(self):
        with self.assertRaises(LeakageError):
            validate_features(["priority", "escalated"])

    def test_close_reason_raises(self):
        with self.assertRaises(LeakageError):
            validate_features(["close_reason", "category"])

    def test_resolution_hours_as_feature_raises(self):
        """The target must not appear as an input feature."""
        with self.assertRaises(LeakageError):
            validate_features(["category", "resolution_hours"])

    def test_is_censored_raises(self):
        """is_censored is derived from resolution_hours — post-intake."""
        with self.assertRaises(LeakageError):
            validate_features(["category", "is_censored"])

    def test_multiple_leaky_all_reported(self):
        """When multiple leaky features are present, all are reported in the message."""
        with self.assertRaises(LeakageError) as ctx:
            validate_features(["assignee_id", "escalated", "category"])
        msg = str(ctx.exception)
        self.assertIn("assignee_id", msg)
        self.assertIn("escalated", msg)

    def test_empty_list_no_error(self):
        validate_features([])   # empty list is valid

    def test_model_feature_names_are_clean(self):
        """The module-level FEATURE_NAMES constant must not contain any leaky names."""
        leaky_in_names = set(FEATURE_NAMES) & LEAKY_FEATURES
        self.assertEqual(leaky_in_names, set(),
            f"FEATURE_NAMES contains leaky fields: {leaky_in_names}")


class TestLeakageCheckFunction(unittest.TestCase):
    """leakage_check() wraps validate_features with a return value."""

    def test_clean_features_returns_pass(self):
        result = leakage_check(["category", "priority", "hour_of_day"])
        self.assertTrue(result["passed"])
        self.assertIn("note", result)

    def test_leaky_feature_raises(self):
        with self.assertRaises(LeakageError):
            leakage_check(["category", "department"])

    def test_checked_features_in_result(self):
        features = ["category", "priority"]
        result = leakage_check(features)
        self.assertEqual(result["checked_features"], features)


class TestBuildMatrixLeakageGuard(unittest.TestCase):
    """build_matrix enforces target_col == 'resolution_hours'."""

    def test_wrong_target_col_raises_leakage_error(self):
        from src.features.engineer import build_matrix
        from src.data.generator import generate
        data = generate()
        tickets = data["tickets"][:50]
        with self.assertRaises(LeakageError) as ctx:
            build_matrix(tickets, target_col="assignee_id")
        self.assertIn("assignee_id", str(ctx.exception))

    def test_resolution_hours_target_ok(self):
        from src.features.engineer import build_matrix
        from src.data.generator import generate
        data = generate()
        tickets = data["tickets"][:100]
        # Should not raise
        X, y, names = build_matrix(tickets, skip_censored=True)
        self.assertGreater(len(X), 0)

    def test_leaky_fields_not_in_data_accessible_to_model(self):
        """
        The 'leaky_fields' key in the generated data is separate from 'tickets'.
        Verify that leaky fields are not merged into the tickets dict.
        """
        from src.data.generator import generate
        data = generate()
        ticket_keys = set(data["tickets"][0].keys())
        leaky_keys = set(data["leaky_fields"][0].keys()) - {"ticket_id"}
        overlap = ticket_keys & leaky_keys
        self.assertEqual(overlap, set(),
            f"Leaky fields found in ticket data: {overlap}")

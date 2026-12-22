"""
Baseline models for resolution time forecasting.

These are the reference bars that any ML model must beat to be worth deploying.
Using complex models that don't outperform a category-conditional median
suggests either: (a) the signal is weak, or (b) the complex model is misconfigured.

Baselines implemented:
  1. GlobalMedianBaseline      — always predict the global median
  2. CategoryMedianBaseline    — predict the per-category median (best naive model)
  3. PriorityMedianBaseline    — predict the per-priority median
  4. CategoryPriorityBaseline  — cross-product of category × priority (most granular naive)

All baselines operate in the original (hours) space. Models use log-space internally
but expose predictions in hours to match the evaluation metrics.
"""
from __future__ import annotations
import statistics
from collections import defaultdict


class GlobalMedianBaseline:
    """Predict the same value (global median) for every ticket."""

    def __init__(self) -> None:
        self._median: float | None = None

    def fit(self, tickets: list[dict]) -> "GlobalMedianBaseline":
        values = [t["resolution_hours"] for t in tickets if not t.get("is_censored", False)]
        if not values:
            raise ValueError("No uncensored training tickets available.")
        self._median = statistics.median(values)
        return self

    def predict(self, tickets: list[dict]) -> list[float]:
        if self._median is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return [self._median] * len(tickets)

    @property
    def name(self) -> str:
        return "GlobalMedian"


class CategoryMedianBaseline:
    """
    Predict the per-category median.
    Falls back to global median for unseen categories at inference time.
    """

    def __init__(self) -> None:
        self._category_medians: dict[str, float] = {}
        self._global_fallback: float | None = None

    def fit(self, tickets: list[dict]) -> "CategoryMedianBaseline":
        buckets: dict[str, list[float]] = defaultdict(list)
        for t in tickets:
            if not t.get("is_censored", False):
                buckets[t["category"]].append(t["resolution_hours"])

        all_values: list[float] = []
        for cat, vals in buckets.items():
            self._category_medians[cat] = statistics.median(vals)
            all_values.extend(vals)

        if not all_values:
            raise ValueError("No uncensored training tickets available.")
        self._global_fallback = statistics.median(all_values)
        return self

    def predict(self, tickets: list[dict]) -> list[float]:
        if self._global_fallback is None:
            raise RuntimeError("Model not fitted.")
        return [
            self._category_medians.get(t["category"], self._global_fallback)
            for t in tickets
        ]

    @property
    def name(self) -> str:
        return "CategoryMedian"


class PriorityMedianBaseline:
    """Predict the per-priority median."""

    def __init__(self) -> None:
        self._priority_medians: dict[str, float] = {}
        self._global_fallback: float | None = None

    def fit(self, tickets: list[dict]) -> "PriorityMedianBaseline":
        buckets: dict[str, list[float]] = defaultdict(list)
        for t in tickets:
            if not t.get("is_censored", False):
                buckets[t["priority"]].append(t["resolution_hours"])

        all_values: list[float] = []
        for pri, vals in buckets.items():
            self._priority_medians[pri] = statistics.median(vals)
            all_values.extend(vals)

        if not all_values:
            raise ValueError("No uncensored training tickets available.")
        self._global_fallback = statistics.median(all_values)
        return self

    def predict(self, tickets: list[dict]) -> list[float]:
        if self._global_fallback is None:
            raise RuntimeError("Model not fitted.")
        return [
            self._priority_medians.get(t["priority"], self._global_fallback)
            for t in tickets
        ]

    @property
    def name(self) -> str:
        return "PriorityMedian"


class CategoryPriorityBaseline:
    """
    Predict the median for each (category, priority) combination.
    Falls back to category median, then global median if unseen.
    """

    def __init__(self) -> None:
        self._cp_medians: dict[tuple[str, str], float] = {}
        self._cat_fallback: dict[str, float] = {}
        self._global_fallback: float | None = None

    def fit(self, tickets: list[dict]) -> "CategoryPriorityBaseline":
        cp_buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
        cat_buckets: dict[str, list[float]] = defaultdict(list)
        all_values: list[float] = []

        for t in tickets:
            if not t.get("is_censored", False):
                h = t["resolution_hours"]
                cp_buckets[(t["category"], t["priority"])].append(h)
                cat_buckets[t["category"]].append(h)
                all_values.append(h)

        if not all_values:
            raise ValueError("No uncensored training tickets available.")

        for (cat, pri), vals in cp_buckets.items():
            self._cp_medians[(cat, pri)] = statistics.median(vals)
        for cat, vals in cat_buckets.items():
            self._cat_fallback[cat] = statistics.median(vals)
        self._global_fallback = statistics.median(all_values)
        return self

    def predict(self, tickets: list[dict]) -> list[float]:
        if self._global_fallback is None:
            raise RuntimeError("Model not fitted.")
        preds = []
        for t in tickets:
            key = (t["category"], t["priority"])
            if key in self._cp_medians:
                preds.append(self._cp_medians[key])
            elif t["category"] in self._cat_fallback:
                preds.append(self._cat_fallback[t["category"]])
            else:
                preds.append(self._global_fallback)
        return preds

    @property
    def name(self) -> str:
        return "CategoryPriorityMedian"

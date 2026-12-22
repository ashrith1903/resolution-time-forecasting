"""
Chronological train/validation/test splits for time-series data.

[CRITICAL] Do NOT use random splits for time-series forecasting.
Random splits allow future information to leak into training because tickets
from later time periods end up in the training set alongside earlier ones.
A model trained this way will appear to perform well but will fail in production
where it only ever predicts the future.

Right-censoring note:
  Some tickets near the end of the observation window are right-censored
  (we observed them being opened but don't know when they closed). These are
  excluded from training and test sets by default because their observed
  `resolution_hours` is a lower bound, not the true value. Options:
    1. Exclude censored tickets (default — conservative, may underfit long-tail)
    2. Inverse probability of censoring weighting (IPCW) — not implemented here
    3. Tobit regression — not implemented here

The split proportions apply to the time axis, not the sample count. This means
the test set covers the most recent time period, which is the most realistic
proxy for future performance.
"""
from __future__ import annotations
from datetime import datetime


def _parse_dt(ts: str) -> datetime:
    return datetime.fromisoformat(ts.rstrip("Z"))


class ChronologicalSplit:
    """
    Split tickets by time boundary, NOT by random sampling.

    Parameters
    ----------
    train_frac : fraction of observation window assigned to training
    val_frac   : fraction assigned to validation
    The remaining fraction becomes the test set.
    """

    def __init__(self, train_frac: float = 0.70, val_frac: float = 0.15) -> None:
        if train_frac + val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1.0")
        self.train_frac = train_frac
        self.val_frac   = val_frac

    def split(
        self, tickets: list[dict]
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """
        Sort tickets by created_at and split at time boundaries.

        Returns (train, val, test) lists — each is a contiguous time window.
        Censored tickets appear in the returned lists (caller decides whether
        to filter them for training via build_matrix(skip_censored=True)).
        """
        sorted_tickets = sorted(tickets, key=lambda t: t["created_at"])
        n = len(sorted_tickets)
        if n == 0:
            return [], [], []

        t_min = _parse_dt(sorted_tickets[0]["created_at"])
        t_max = _parse_dt(sorted_tickets[-1]["created_at"])
        total_seconds = (t_max - t_min).total_seconds()

        train_cutoff = t_min.timestamp() + self.train_frac * total_seconds
        val_cutoff   = train_cutoff + self.val_frac * total_seconds

        train, val, test = [], [], []
        for t in sorted_tickets:
            ts = _parse_dt(t["created_at"]).timestamp()
            if ts <= train_cutoff:
                train.append(t)
            elif ts <= val_cutoff:
                val.append(t)
            else:
                test.append(t)

        return train, val, test

    def split_info(self, tickets: list[dict]) -> dict:
        """Return metadata about the split boundaries."""
        train, val, test = self.split(tickets)

        def dt_range(subset: list[dict]) -> tuple[str, str] | None:
            if not subset:
                return None
            return subset[0]["created_at"], subset[-1]["created_at"]

        return {
            "train":      {"n": len(train), "range": dt_range(train)},
            "val":        {"n": len(val),   "range": dt_range(val)},
            "test":       {"n": len(test),  "range": dt_range(test)},
            "train_frac": self.train_frac,
            "val_frac":   self.val_frac,
            "test_frac":  round(1.0 - self.train_frac - self.val_frac, 4),
            "note": (
                "Split is chronological — test set is strictly AFTER training set. "
                "No data from the test period appears in training."
            ),
        }

    def leakage_check(self, train: list[dict], test: list[dict]) -> dict:
        """
        Verify that no test-set timestamps precede the last training timestamp.
        Returns a dict with 'passed' (bool) and 'note'.
        """
        if not train or not test:
            return {"passed": True, "note": "One split is empty — skipping check."}

        last_train_ts = max(_parse_dt(t["created_at"]) for t in train)
        first_test_ts = min(_parse_dt(t["created_at"]) for t in test)

        passed = first_test_ts > last_train_ts
        return {
            "passed": passed,
            "last_train_ts": last_train_ts.isoformat(),
            "first_test_ts": first_test_ts.isoformat(),
            "note": (
                "Chronological integrity confirmed: test set starts after training set."
                if passed else
                f"TEMPORAL LEAKAGE: test tickets exist before last training ticket. "
                f"Last train: {last_train_ts}, first test: {first_test_ts}"
            ),
        }

"""
Abstract base class for real-data adapters.

The synthetic data generator produces tickets with a fixed schema.
Real-world data sources (NYC 311, Zendesk, ServiceNow) use different schemas.
An adapter's job is to map a source's columns to the standard ticket schema
while enforcing intake-time-only constraints.

Standard intake-time ticket schema:
  ticket_id              : str or int — unique identifier
  created_at             : ISO 8601 datetime string
  category               : str — ticket type (source-specific mapping required)
  priority               : str — one of [low, medium, high, critical]
  channel                : str — intake channel
  region                 : str — geographic region
  hour_of_day            : int  — 0-23 (derived from created_at)
  day_of_week            : int  — 0=Monday, 6=Sunday
  queue_size_at_intake   : int  — open tickets at time of creation (may be 0 if unknown)
  reporter_prior_tickets : int  — reporter's historical ticket count (may be 0 if unknown)
  resolution_hours       : float — if available; None for open/unknown tickets
  is_censored            : bool  — True if resolution_hours is a lower bound
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import datetime


class RealDataAdapter(ABC):
    """
    Abstract adapter for mapping external data sources to the standard ticket schema.

    Subclasses must implement:
      - fetch(limit, **kwargs) -> list[dict[str, Any]]
      - _map_row(raw_row) -> dict  (map one source row to standard schema)

    Subclasses should also document:
      - Which source fields are excluded and why (privacy / post-intake)
      - The opt-in mechanism (require explicit enable=True in constructor)
      - Any API rate limits or authentication requirements
    """

    @abstractmethod
    def fetch(self, limit: int = 1000, **kwargs) -> list[dict]:
        """
        Retrieve records from the data source.
        Must return records in standard ticket schema.
        Implementations should NOT make network calls unless explicitly enabled.
        """

    @abstractmethod
    def _map_row(self, raw_row: dict) -> dict:
        """
        Map a single source row to the standard ticket schema.
        Must NOT include post-intake fields in the returned dict.
        """

    def _derive_time_features(self, created_at_str: str) -> tuple[int, int]:
        """Helper: extract (hour_of_day, day_of_week) from ISO timestamp."""
        try:
            dt = datetime.fromisoformat(created_at_str.rstrip("Z"))
            return dt.hour, dt.weekday()
        except (ValueError, AttributeError):
            return 12, 0  # fallback: noon on Monday

    def validate_schema(self, records: list[dict]) -> dict:
        """
        Check that all required intake-time fields are present.
        Does not raise — returns a report with any missing fields.
        """
        required = {
            "ticket_id", "created_at", "category", "priority",
            "channel", "region", "hour_of_day", "day_of_week",
            "queue_size_at_intake", "reporter_prior_tickets",
        }
        issues = []
        for i, r in enumerate(records[:10]):   # spot-check first 10
            missing = required - set(r.keys())
            if missing:
                issues.append({"row": i, "missing_fields": sorted(missing)})
        return {
            "records_checked": min(10, len(records)),
            "issues": issues,
            "passed": len(issues) == 0,
        }

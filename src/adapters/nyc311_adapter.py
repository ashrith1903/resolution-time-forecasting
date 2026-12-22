"""
NYC 311 Service Request adapter (opt-in, documented, no credentials required).

[OPT-IN ADAPTER — requires explicit enable=True in constructor]
[NO NETWORK CALLS ARE MADE in tests or demos — this is a documented interface only]

Data source: NYC Open Data — 311 Service Requests
  Dataset ID : erm2-nwe9
  License    : Creative Commons Attribution (CC BY)
  Coverage   : 2010–present, ~35M records

This adapter is documented but disabled by default. To use it:
  1. Pass enable=True when constructing NYC311Adapter
  2. No credentials or API key required (public dataset)
  3. Rate limit: ~1000 requests/hour without token (use $limit and $offset)

Schema mapping (source → standard):
  unique_key           → ticket_id
  created_date         → created_at
  complaint_type       → category (via CATEGORY_MAP below)
  descriptor           → used to refine priority (see _infer_priority)
  open_data_channel_type → channel (via CHANNEL_MAP)
  borough              → region (not full address — ZIP/coordinates excluded)
  status               → used to compute is_censored (OPEN → censored)
  closed_date          → used to compute resolution_hours

Fields EXCLUDED for privacy / data quality:
  incident_address     → precise address omitted (privacy)
  latitude / longitude → precise location omitted (privacy)
  bbl                  → parcel identifier omitted (privacy)
  community_board      → granular geographic subdivision omitted
  resolution_description → set after resolution (leakage)
  agency_name          → assigned after intake (leakage)
  resolution_action_updated_date → post-intake (leakage)

Right-censoring:
  Tickets with status 'Open' or 'Pending' are right-censored.
  Their resolution_hours is set to the elapsed time since creation
  (a lower bound on true resolution time), and is_censored = True.

Category mapping covers the most common NYC 311 complaint types.
Unmapped types are assigned category='other'.
"""
from __future__ import annotations
import json
import math
from datetime import datetime
from urllib.request import urlopen
from urllib.parse import urlencode

from src.adapters.real_data_adapter import RealDataAdapter


CATEGORY_MAP: dict[str, str] = {
    # billing / payments
    "Billing":                   "billing",
    "Parking Permit":            "billing",
    # technical / infrastructure
    "HEAT/HOT WATER":            "technical",
    "Noise - Residential":       "technical",
    "PAINT/PLASTER":             "technical",
    "Water System":              "technical",
    "Plumbing":                  "technical",
    "Elevator":                  "technical",
    "Street Light Condition":    "technical",
    "Traffic Signal Condition":  "technical",
    "Broken Muni Meter":         "technical",
    # account / access
    "UNSANITARY CONDITION":      "account",
    "Rodent":                    "account",
    "Agency":                    "account",
    # shipping / logistics
    "Street Sign - Damaged":     "shipping",
    "Street Sign - Missing":     "shipping",
    "SCRIE":                     "shipping",
    "Sidewalk Condition":        "shipping",
    # other
    "Derelict Vehicle":          "other",
    "Illegal Parking":           "other",
    "Noise - Street/Sidewalk":   "other",
}

PRIORITY_SIGNALS: dict[str, str] = {
    "life threatening": "critical",
    "emergency":        "critical",
    "urgent":           "high",
    "hazardous":        "high",
    "building-wide":    "high",
    "entire building":  "high",
}

CHANNEL_MAP: dict[str, str] = {
    "PHONE":    "phone",
    "ONLINE":   "web",
    "MOBILE":   "web",
    "OTHER":    "other",
    "UNKNOWN":  "other",
    "":         "other",
}

REGION_MAP: dict[str, str] = {
    "MANHATTAN":    "NA",
    "BROOKLYN":     "NA",
    "QUEENS":       "NA",
    "BRONX":        "NA",
    "STATEN ISLAND": "NA",
    "Unspecified":  "NA",
}

BASE_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
OBSERVATION_CUTOFF = datetime(2024, 6, 30)


class NYC311Adapter(RealDataAdapter):
    """
    Adapter for NYC 311 Open Data Service Requests.

    Usage (opt-in only):
        adapter = NYC311Adapter(enable=True)
        tickets = adapter.fetch(limit=500, complaint_type="HEAT/HOT WATER")
        # tickets is now in standard schema, ready for feature engineering

    If enable=False (default), fetch() raises RuntimeError with instructions.
    """

    def __init__(self, enable: bool = False) -> None:
        self._enabled = enable

    def fetch(
        self,
        limit: int = 500,
        complaint_type: str | None = None,
        start_date: str = "2023-01-01",
        end_date: str = "2024-06-30",
        **kwargs,
    ) -> list[dict]:
        """
        Fetch service requests from NYC Open Data API.

        Parameters
        ----------
        limit          : max records to return (default 500)
        complaint_type : optional filter, e.g. "HEAT/HOT WATER"
        start_date     : ISO date string, start of window
        end_date       : ISO date string, end of window

        Returns standard ticket schema records (post-intake fields excluded).

        Raises RuntimeError if enable=False (default).
        """
        if not self._enabled:
            raise RuntimeError(
                "NYC311Adapter requires explicit opt-in. "
                "Construct with NYC311Adapter(enable=True) to make network calls. "
                "No credentials required — NYC 311 is a public dataset."
            )

        params: dict = {
            "$limit": limit,
            "$where": (
                f"created_date >= '{start_date}T00:00:00.000' "
                f"AND created_date <= '{end_date}T23:59:59.999'"
            ),
            "$order": "created_date DESC",
        }
        if complaint_type:
            params["$where"] += f" AND complaint_type='{complaint_type}'"

        url = BASE_URL + "?" + urlencode(params)
        with urlopen(url, timeout=30) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        return [self._map_row(r) for r in raw if r.get("unique_key")]

    def _map_row(self, raw: dict) -> dict:
        """
        Map one NYC 311 row to the standard intake-time schema.
        Post-intake fields are intentionally excluded.
        """
        created_str = raw.get("created_date", "")
        try:
            created_dt = datetime.fromisoformat(created_str.rstrip("Z").replace("T", "T"))
        except (ValueError, AttributeError):
            created_dt = datetime(2023, 1, 1)

        hour, dow = self._derive_time_features(created_str)

        # Resolution time (None for open tickets)
        closed_str = raw.get("closed_date", "")
        resolution_hours = None
        is_censored = True
        if closed_str:
            try:
                closed_dt = datetime.fromisoformat(closed_str.rstrip("Z"))
                delta = (closed_dt - created_dt).total_seconds() / 3600
                resolution_hours = max(delta, 0.1)  # floor at 6 min
                is_censored = False
            except (ValueError, AttributeError):
                pass

        if is_censored:
            # Censored: observed time is elapsed until cutoff
            elapsed = (OBSERVATION_CUTOFF - created_dt).total_seconds() / 3600
            resolution_hours = max(elapsed, 0.1)

        complaint = raw.get("complaint_type", "")
        descriptor = raw.get("descriptor", "").lower()
        channel_raw = raw.get("open_data_channel_type", "").upper()

        return {
            "ticket_id":              raw.get("unique_key"),
            "created_at":             created_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "category":               CATEGORY_MAP.get(complaint, "other"),
            "priority":               self._infer_priority(descriptor),
            "channel":                CHANNEL_MAP.get(channel_raw, "other"),
            "region":                 REGION_MAP.get(raw.get("borough", ""), "NA"),
            "hour_of_day":            hour,
            "day_of_week":            dow,
            "queue_size_at_intake":   0,   # not available in this dataset
            "reporter_prior_tickets": 0,   # not available in this dataset
            "resolution_hours":       round(resolution_hours, 3) if resolution_hours else None,
            "is_censored":            is_censored,
        }

    @staticmethod
    def _infer_priority(descriptor: str) -> str:
        """
        Infer priority from the ticket descriptor (intake-time text).
        Falls back to 'medium' if no signal is found.
        """
        desc_lower = descriptor.lower()
        for signal, priority in PRIORITY_SIGNALS.items():
            if signal in desc_lower:
                return priority
        return "medium"

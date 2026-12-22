"""
Synthetic service-request data generator.
[SYNTHETIC DATA — not real support operations or business results]

Stakeholder: Support operations manager deciding how to route incoming tickets.
Decision: Which queue/tier to assign a ticket to, based on predicted resolution time.
Constraint: Only features observable at intake time may be used for prediction.

Planted ground truth (documented here, not exposed to modeling modules):
  Categories:    billing=18h, technical=36h, account=12h, shipping=72h, other=24h (median)
  Priority mult: critical=0.25×, high=0.5×, medium=1.0×, low=1.8×
  Channel mult:  phone=0.75×, chat=0.9×, web=1.0×, email=1.4×
  Queue effect:  exp(0.012 × queue_size) — backlog slows resolution
  Off-hours:     ×1.35 for tickets created 22:00–06:00 local time
  Noise:         log-normal σ=0.55
  Censoring:     tickets created in last 30 days that would exceed 96h are right-censored

Leaky features (NOT available at intake time — stored separately):
  - assignee_id: assigned by dispatcher after intake
  - escalated:   flag set during resolution workflow
  - close_reason: set when ticket is closed
"""
from __future__ import annotations
import csv
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
N_TICKETS = 5_000
START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 6, 30)
OBSERVATION_CUTOFF = END_DATE
CENSORING_WINDOW_DAYS = 30

CATEGORIES  = ["billing", "technical", "account", "shipping", "other"]
PRIORITIES  = ["low", "medium", "high", "critical"]
CHANNELS    = ["web", "phone", "email", "chat"]
REGIONS     = ["NA", "EU", "APAC"]
DEPARTMENTS = ["support_tier1", "support_tier2", "billing_ops", "tech_specialists"]

CAT_BASE_HOURS   = {"billing": 18.0, "technical": 36.0, "account": 12.0, "shipping": 72.0, "other": 24.0}
PRIORITY_MULT    = {"critical": 0.25, "high": 0.50, "medium": 1.00, "low": 1.80}
CHANNEL_MULT     = {"phone": 0.75, "chat": 0.90, "web": 1.00, "email": 1.40}
QUEUE_SCALE      = 0.012
OFF_HOURS_MULT   = 1.35

GROUND_TRUTH = {
    "n_tickets": N_TICKETS,
    "observation_window": f"{START_DATE.date()} → {END_DATE.date()}",
    "category_base_hours": CAT_BASE_HOURS,
    "priority_multiplier": PRIORITY_MULT,
    "channel_multiplier": CHANNEL_MULT,
    "queue_scale_coefficient": QUEUE_SCALE,
    "off_hours_multiplier": OFF_HOURS_MULT,
    "noise_sigma": 0.55,
    "censoring_window_days": CENSORING_WINDOW_DAYS,
    "note": (
        "Resolution time is determined at intake by category, priority, channel, "
        "queue size, and time-of-day. All these are observable at intake. "
        "Assignee, escalation status, and close reason are assigned post-intake "
        "and must never be used as predictors."
    ),
}


def generate(
    output_dir: str | Path | None = None,
    seed: int = SEED,
) -> dict[str, list[dict]]:
    """
    Returns dict with keys: 'tickets', 'leaky_fields'.

    'tickets': intake-time observable fields + resolution_hours + is_censored
    'leaky_fields': post-intake fields stored separately to prevent accidental use

    If output_dir is given, writes tickets.csv and leaky_fields.csv there.
    """
    rng = random.Random(seed)
    total_seconds = int((END_DATE - START_DATE).total_seconds())

    # Simulate a growing backlog over time (queue size at any moment)
    # Pre-generate arrival times then compute queue size at each
    arrivals: list[float] = sorted(
        rng.uniform(0, total_seconds) for _ in range(N_TICKETS)
    )

    tickets: list[dict] = []
    leaky_fields: list[dict] = []

    # Active-ticket window counter (simplified: count tickets created within last 24h)
    for i, offset_secs in enumerate(arrivals):
        created_at = START_DATE + timedelta(seconds=offset_secs)

        # Queue size: open tickets created in prior 48h (approximate backlog)
        window_start = offset_secs - 48 * 3600
        queue_size = sum(1 for a in arrivals[:i] if a >= window_start)

        category = rng.choices(CATEGORIES, weights=[0.25, 0.30, 0.20, 0.15, 0.10])[0]
        priority = rng.choices(PRIORITIES, weights=[0.35, 0.40, 0.18, 0.07])[0]
        channel  = rng.choices(CHANNELS,   weights=[0.30, 0.20, 0.35, 0.15])[0]
        region   = rng.choices(REGIONS,    weights=[0.50, 0.30, 0.20])[0]

        # Reporter history: Poisson(2) prior tickets
        prior_tickets = sum(1 for _ in range(20) if rng.random() < 0.10)

        # True resolution time
        base = CAT_BASE_HOURS[category]
        mu = (
            base
            * PRIORITY_MULT[priority]
            * CHANNEL_MULT[channel]
            * math.exp(QUEUE_SCALE * queue_size)
            * (OFF_HOURS_MULT if created_at.hour in {22, 23, 0, 1, 2, 3, 4, 5} else 1.0)
        )
        log_mu = math.log(mu)
        resolution_hours = math.exp(log_mu + rng.gauss(0, 0.55))

        # Right-censoring: if ticket is near the end of observation window and
        # would take longer than the remaining window, it's censored
        days_to_cutoff = (OBSERVATION_CUTOFF - created_at).total_seconds() / 86400
        is_censored = (
            days_to_cutoff < CENSORING_WINDOW_DAYS
            and resolution_hours > days_to_cutoff * 24
        )
        if is_censored:
            # Observed_hours: how long we watched before censoring
            observed_hours = days_to_cutoff * 24
        else:
            observed_hours = resolution_hours

        tid = i + 1
        tickets.append({
            "ticket_id":             tid,
            "created_at":            created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "category":              category,
            "priority":              priority,
            "channel":               channel,
            "region":                region,
            "hour_of_day":           created_at.hour,
            "day_of_week":           created_at.weekday(),   # 0=Monday
            "queue_size_at_intake":  queue_size,
            "reporter_prior_tickets": prior_tickets,
            "resolution_hours":      round(observed_hours, 3),
            "is_censored":           is_censored,
        })

        # Leaky post-intake fields — stored separately
        dept = rng.choice(DEPARTMENTS)
        escalated = rng.random() < (0.25 if priority in {"critical", "high"} else 0.07)
        close_reasons = ["resolved", "duplicate", "user_error", "workaround", "escalated_up"]
        leaky_fields.append({
            "ticket_id":       tid,
            "assignee_id":     f"agent_{rng.randint(1, 40):03d}",
            "department":      dept,
            "escalated":       escalated,
            "close_reason":    rng.choice(close_reasons),
        })

    if output_dir:
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)

        def write_csv(name: str, rows: list[dict]) -> None:
            if not rows:
                return
            with open(p / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

        write_csv("tickets.csv", tickets)
        write_csv("leaky_fields.csv", leaky_fields)
        with open(p / "ground_truth.json", "w") as f:
            json.dump(GROUND_TRUTH, f, indent=2)

    return {"tickets": tickets, "leaky_fields": leaky_fields}

"""Synthetic telecom customers with planted truths and planted traps.

Because the generator writes the rules, we know which claims are real drivers
and which only look like it. Effect sizes are drawn at random per seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (segment, metric) -> what is really going on. Anything not listed is pure noise.
TRUTH = {
    ("contract", "churned"): "real",
    ("technology", "churned"): "real",
    ("plan", "monthly_revenue"): "real",
    ("region", "churned"): "confounded",        # region only looks bad: more cable there
    ("store", "churned"): "two confounders",    # needs technology AND contract to explain it
    ("channel", "monthly_revenue"): "outliers", # a few giant accounts
    ("sales_rep", "monthly_revenue"): "outliers",  # whoever happened to land one
    ("campaign", "churned"): "faded",           # worked, then stopped working
    ("payment_method", "churned"): "hidden",    # driven by something not in the file
}


def make(seed: int, n: int | None = None) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    n = n or int(r.integers(4000, 9000))
    region = r.choice(["North", "Center", "South", "East", "West"], n)
    tech = np.where(r.random(n) < np.where(region == "South", r.uniform(.75, .92), r.uniform(.2, .35)),
                    "Cable", "Fiber")
    contract = r.choice(["Monthly", "Annual"], n, p=[.45, .55])
    both = (tech == "Cable").astype(int) + (contract == "Monthly")
    store = np.where(r.random(n) < np.choose(both, [.12, .4, .75]), "Mall", "Street")
    plan = r.choice(["Basic", "Plus", "Premium"], n, p=[.4, .35, .25])
    channel = r.choice(["Web", "Phone", "Store", "Partner"], n, p=[.35, .3, .2, .15])
    campaign = r.choice(["No campaign", "Spring offer", "Loyalty gift"], n, p=[.5, .25, .25])
    rep = r.choice([f"Rep {i:02d}" for i in range(1, 25)], n)
    day = r.integers(0, 360, n)
    pressure = r.random(n) < .3  # financial pressure: real, but not recorded in the file
    payment = np.where(r.random(n) < np.where(pressure, .7, .25), "Cash", "Card")
    calls = r.poisson(1.2, n)

    logit = (-2.6 + r.uniform(.5, 1.1) * (contract == "Monthly") + r.uniform(.6, 1.2) * (tech == "Cable")
             + r.uniform(.1, .3) * calls + r.uniform(.8, 1.3) * pressure
             - r.uniform(1.0, 1.8) * ((campaign == "Spring offer") & (day < 180)))
    churned = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    revenue = r.normal(110, 18, n) + r.uniform(6, 25) * (plan == "Premium") + r.uniform(3, 10) * (plan == "Plus")
    partners = np.flatnonzero(channel == "Partner")
    giants = r.choice(partners, max(8, int(.006 * n)), replace=False)
    revenue[giants] += r.uniform(400, 900, len(giants))

    return pd.DataFrame({
        "customer_id": np.arange(100001, 100001 + n),
        "signup_date": (pd.Timestamp("2026-01-01") + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d"),
        "region": region, "technology": tech, "contract": contract, "plan": plan, "store": store, "channel": channel,
        "campaign": campaign, "sales_rep": rep, "payment_method": payment,
        "support_calls": calls, "monthly_revenue": revenue.round(2), "churned": churned,
    })

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Tuple

import numpy as np
import pandas as pd


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_synthetic_dataset(
    num_accounts: int = 1000,
    bot_ratio: float = 0.2,
    avg_interactions_per_account: float = 30.0,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    num_bots = int(num_accounts * bot_ratio)
    num_humans = num_accounts - num_bots
    rng = _rng(random_state)

    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    # Accounts creation spread over 120 days
    created_offsets = rng.integers(0, 120 * 24 * 3600, size=num_accounts)
    created_times = [start + timedelta(seconds=int(s)) for s in created_offsets]

    account_ids = [f"acct_{i}" for i in range(num_accounts)]
    labels = ["bot"] * num_bots + ["human"] * num_humans
    rng.shuffle(labels)

    accounts = pd.DataFrame(
        {
            "account_id": account_ids,
            "created_at": [t.isoformat() for t in created_times],
            "label": labels,
        }
    )

    # Interaction counts per account (bots are more prolific and bursty)
    base_lambda = avg_interactions_per_account
    bot_multiplier = 2.5
    counts = []
    for label in labels:
        lam = base_lambda * (bot_multiplier if label == "bot" else 1.0)
        counts.append(rng.poisson(lam=lam))

    # Build interactions with different temporal patterns
    interactions = []
    account_index = {aid: idx for idx, aid in enumerate(account_ids)}
    horizon_days = 90
    for aid, label, n_events in zip(account_ids, labels, counts):
        if n_events == 0:
            continue
        # Choose targets uniformly for humans; for bots, pick a small pool (low entropy targets)
        if label == "bot":
            pool_size = max(5, int(0.01 * num_accounts))
            pool = rng.choice(account_ids, size=pool_size, replace=False)
            dsts = rng.choice(pool, size=n_events, replace=True)
        else:
            dsts = rng.choice(account_ids, size=n_events, replace=True)

        # Timestamps: humans ~ diurnal cycles; bots ~ bursts at random windows
        if label == "bot":
            burst_centers = rng.integers(0, horizon_days, size=max(1, n_events // 50))
            burst_spread_hours = 6
            ts_list = []
            for i in range(n_events):
                center_day = int(rng.choice(burst_centers))
                seconds = int(center_day * 86400 + rng.integers(0, burst_spread_hours * 3600))
                ts_list.append(start + timedelta(seconds=seconds))
        else:
            # Diurnal: sample hour from bimodal around daytime/evening
            ts_list = []
            for _ in range(n_events):
                day = int(rng.integers(0, horizon_days))
                if rng.random() < 0.7:
                    hour = int(rng.normal(14, 2))  # afternoon
                else:
                    hour = int(rng.normal(20, 2))  # evening
                hour = max(0, min(23, hour))
                minute = int(rng.integers(0, 60))
                second = int(rng.integers(0, 60))
                ts_list.append(start + timedelta(days=day, hours=hour, minutes=minute, seconds=second))

        # Interaction type distribution: bots repeat types more (lower entropy)
        types = ["post", "like", "comment", "transfer"]
        if label == "bot":
            probs = np.array([0.55, 0.25, 0.15, 0.05])
        else:
            probs = np.array([0.35, 0.35, 0.25, 0.05])
        itypes = rng.choice(types, size=n_events, p=probs)

        # Values: only for transfers
        values = []
        for t in itypes:
            if t == "transfer":
                values.append(float(np.round(max(0, rng.normal(25, 10)), 2)))
            else:
                values.append(np.nan)

        for dst, ts, t, v in zip(dsts, ts_list, itypes, values):
            if dst == aid:
                continue
            interactions.append(
                {
                    "src_account_id": aid,
                    "dst_account_id": dst,
                    "timestamp": ts.isoformat(),
                    "type": t,
                    "value": v,
                }
            )

    interactions_df = pd.DataFrame(interactions)
    return accounts, interactions_df



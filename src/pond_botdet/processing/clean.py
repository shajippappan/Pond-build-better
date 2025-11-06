from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_and_clean(accounts_path: str | Path, interactions_path: str | Path):
    accounts = pd.read_csv(accounts_path)
    interactions = pd.read_csv(interactions_path)

    # Basic coercions
    for col in ("created_at",):
        if col in accounts.columns:
            accounts[col] = pd.to_datetime(accounts[col], errors="coerce", utc=True)
    if "label" in accounts.columns:
        accounts["label"] = accounts["label"].astype("string").fillna("")

    if "timestamp" in interactions.columns:
        interactions["timestamp"] = pd.to_datetime(interactions["timestamp"], errors="coerce", utc=True)
    if "value" in interactions.columns:
        # keep as float; NaNs ok
        interactions["value"] = pd.to_numeric(interactions["value"], errors="coerce")

    # Drop self-loops and null ids
    interactions = interactions[
        (interactions["src_account_id"].notna())
        & (interactions["dst_account_id"].notna())
        & (interactions["src_account_id"] != interactions["dst_account_id"])
    ].copy()

    return accounts, interactions



from __future__ import annotations

import numpy as np
import pandas as pd


def _entropy(proportions: np.ndarray) -> float:
    p = proportions[proportions > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log2(p)).sum())


def build_feature_table(accounts: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame({"account_id": accounts["account_id"].astype(str)})

    # Degrees
    out_degree = interactions.groupby("src_account_id").size().rename("out_degree").astype(float)
    in_degree = interactions.groupby("dst_account_id").size().rename("in_degree").astype(float)

    # Type repetition entropy per src
    type_counts = interactions.pivot_table(
        index="src_account_id", columns="type", values="timestamp", aggfunc="count", fill_value=0
    )
    type_probs = type_counts.div(type_counts.sum(axis=1), axis=0)
    type_entropy = type_probs.apply(lambda row: _entropy(row.values.astype(float)), axis=1).rename("type_entropy")

    # Target diversity (dst entropy)
    dst_counts = interactions.groupby(["src_account_id", "dst_account_id"]).size().rename("n")
    dst_counts = dst_counts.reset_index()
    dst_diversity = (
        dst_counts.groupby("src_account_id")["n"]
        .apply(lambda s: _entropy((s / s.sum()).values.astype(float)))
        .rename("dst_entropy")
    )

    # Inter-event stats per src
    def inter_event_stats(group: pd.DataFrame):
        ts = group["timestamp"].sort_values().values.astype("datetime64[s]").astype("int64")
        if ts.size < 2:
            return pd.Series({"inter_event_mean_s": np.nan, "inter_event_std_s": np.nan})
        diffs = np.diff(ts)
        return pd.Series({"inter_event_mean_s": float(np.mean(diffs)), "inter_event_std_s": float(np.std(diffs))})

    inter_event = interactions.groupby("src_account_id").apply(inter_event_stats)

    # Merge all
    features = (
        features.set_index("account_id")
        .join(out_degree, how="left")
        .join(in_degree.rename_axis("account_id"), how="left")
        .join(type_entropy, how="left")
        .join(dst_diversity, how="left")
        .join(inter_event, how="left")
        .fillna(0.0)
        .reset_index()
    )

    # Day-night ratio: share of events in 0-6h + 23-24h as night
    interactions["hour"] = interactions["timestamp"].dt.hour
    night = interactions[(interactions["hour"] <= 6) | (interactions["hour"] >= 23)]
    night_ratio = (
        night.groupby("src_account_id").size().rename("night_events").astype(float)
        / interactions.groupby("src_account_id").size().rename("total_events").astype(float)
    )
    features = features.set_index("account_id").join(night_ratio, how="left").fillna({"night_events": 0.0})
    features["night_ratio"] = features["night_events"].fillna(0.0)
    features = features.drop(columns=["night_events"]).reset_index()

    return features



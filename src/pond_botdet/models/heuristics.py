from __future__ import annotations

import numpy as np
import pandas as pd


def heuristic_scores(features: pd.DataFrame) -> pd.DataFrame:
    df = features.copy()
    # Normalize features to [0,1] with simple ranks for robustness
    def rank01(s: pd.Series) -> pd.Series:
        r = s.rank(method="average", pct=True)
        return r.fillna(0.0).astype(float)

    out_r = rank01(df["out_degree"])  # prolific posting tends to be bot-like in synthetic
    night_r = rank01(df["night_ratio"])  # high night ratio
    low_type_entropy = 1.0 - rank01(df["type_entropy"])  # repetitive types
    low_dst_entropy = 1.0 - rank01(df["dst_entropy"])  # low target diversity

    # Combine with simple weights
    score = 0.35 * out_r + 0.25 * night_r + 0.2 * low_type_entropy + 0.2 * low_dst_entropy
    result = pd.DataFrame({"account_id": df["account_id"], "score": score.clip(0.0, 1.0)})
    return result



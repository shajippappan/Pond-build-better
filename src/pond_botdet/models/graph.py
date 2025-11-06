from __future__ import annotations

import numpy as np
import pandas as pd


def graph_scores(interactions: pd.DataFrame, iters: int = 10, alpha: float = 0.85) -> pd.DataFrame:
    # Build directed adjacency with out-degree normalization (random walk like)
    df = interactions[["src_account_id", "dst_account_id"]].copy()
    nodes = pd.Index(pd.unique(pd.concat([df["src_account_id"], df["dst_account_id"]])))
    node_to_i = {n: i for i, n in enumerate(nodes)}

    src_idx = df["src_account_id"].map(node_to_i).values
    dst_idx = df["dst_account_id"].map(node_to_i).values

    out_counts = np.bincount(src_idx, minlength=len(nodes)).astype(float)
    out_counts[out_counts == 0] = 1.0

    # Transition matrix in sparse form using CSR-like arrays
    # For simplicity here, use dense since datasets are moderate; can swap to scipy.sparse.
    T = np.zeros((len(nodes), len(nodes)), dtype=float)
    for s, d in zip(src_idx, dst_idx):
        T[s, d] += 1.0
    T = (T.T / out_counts).T

    # Initialize with degree priors (higher out-degree may indicate bot-like propagation)
    prior = out_counts / out_counts.sum()
    score = prior.copy()

    teleport = prior  # biased PageRank-like
    for _ in range(iters):
        score = alpha * T.T.dot(score) + (1 - alpha) * teleport

    # Normalize to [0,1]
    if score.max() > score.min():
        score = (score - score.min()) / (score.max() - score.min())
    result = pd.DataFrame({"account_id": nodes.values, "score": score})
    return result



from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score


def evaluate_predictions(preds: pd.DataFrame, accounts: pd.DataFrame) -> Dict:
    df = preds.merge(accounts[["account_id", "label"]], on="account_id", how="left")
    df["y_true"] = (df["label"].fillna("") == "bot").astype(int)
    y_true = df["y_true"].values
    y_score = df["score"].values

    # Choose threshold at top 10% as default operating point
    thresh = np.quantile(y_score, 0.9) if y_score.size else 1.0
    y_pred = (y_score >= thresh).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    except Exception:
        auc = float("nan")
    try:
        ap = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    except Exception:
        ap = float("nan")

    return {
        "threshold": float(thresh),
        "precision@10pct": float(precision),
        "recall@10pct": float(recall),
        "f1@10pct": float(f1),
        "roc_auc": auc,
        "average_precision": ap,
        "n": int(len(df)),
        "positives": int(int(df["y_true"].sum())),
    }


def evaluate_from_paths(predictions_path: str | Path, labels_accounts_path: str | Path) -> Dict:
    preds = pd.read_csv(predictions_path)
    accounts = pd.read_csv(labels_accounts_path)
    return evaluate_predictions(preds, accounts)



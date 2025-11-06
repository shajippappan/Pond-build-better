from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

import pandas as pd

from .processing.clean import load_and_clean
from .features.build_features import build_feature_table
from .models.heuristics import heuristic_scores
from .models.ml import train_ml_model, predict_with_model
from .models.graph import graph_scores
from .evaluation.metrics import evaluate_predictions


ModelType = Literal["heuristic", "ml", "graph"]


@dataclass
class PipelineResult:
    features: pd.DataFrame
    predictions: pd.DataFrame
    metrics: Optional[dict]


def run_pipeline(
    data_dir: str | Path,
    model: ModelType = "ml",
    report_path: Optional[str | Path] = None,
    random_state: int = 42,
) -> PipelineResult:
    data_dir = Path(data_dir)
    accounts_path = data_dir / "accounts.csv"
    interactions_path = data_dir / "interactions.csv"

    accounts_df, interactions_df = load_and_clean(accounts_path, interactions_path)

    features_df = build_feature_table(accounts_df, interactions_df)

    if model == "heuristic":
        preds = heuristic_scores(features_df)
        metrics = evaluate_predictions(preds, accounts_df)
    elif model == "graph":
        preds = graph_scores(interactions_df)
        metrics = evaluate_predictions(preds, accounts_df)
    elif model == "ml":
        clf, calibrator, columns = train_ml_model(features_df, accounts_df, random_state=random_state)
        preds = predict_with_model(clf, calibrator, columns, features_df)
        metrics = evaluate_predictions(preds, accounts_df)
    else:
        raise ValueError(f"Unknown model: {model}")

    if report_path is not None:
        report_out = Path(report_path)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        import json

        with open(report_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return PipelineResult(features=features_df, predictions=preds, metrics=metrics)



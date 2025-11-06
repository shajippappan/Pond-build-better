from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV


FEATURE_COLUMNS = [
    "out_degree",
    "in_degree",
    "type_entropy",
    "dst_entropy",
    "inter_event_mean_s",
    "inter_event_std_s",
    "night_ratio",
]


def _prepare_xy(features: pd.DataFrame, accounts: pd.DataFrame):
    data = features.merge(accounts[["account_id", "label"]], on="account_id", how="left")
    data["y"] = (data["label"].fillna("") == "bot").astype(int)
    X = data[FEATURE_COLUMNS].astype(float).fillna(0.0).values
    y = data["y"].values
    return X, y


def train_ml_model(
    features: pd.DataFrame,
    accounts: pd.DataFrame,
    random_state: int = 42,
):
    X, y = _prepare_xy(features, accounts)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y if y.sum() > 0 else None
    )
    clf = GradientBoostingClassifier(random_state=random_state)
    clf.fit(X_train, y_train)

    # Probability calibration for better thresholding
    calibrator = CalibratedClassifierCV(clf, cv="prefit" if len(np.unique(y_val)) > 1 else 3, method="isotonic")
    calibrator.fit(X_val, y_val)
    return clf, calibrator, FEATURE_COLUMNS.copy()


def predict_with_model(clf, calibrator, columns: List[str], features: pd.DataFrame) -> pd.DataFrame:
    X = features[columns].astype(float).fillna(0.0).values
    score = calibrator.predict_proba(X)[:, 1]
    return pd.DataFrame({"account_id": features["account_id"], "score": score})



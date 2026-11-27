"""A built-in example model, so a new visitor can try the whole flow without a model of their own.

It is a small classifier trained on the iris flower measurements that ship with scikit-learn:
four numbers in, one of three species out. Training takes a few milliseconds and needs no download.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import skops.io as sio
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]
TARGET = "species"


def build_iris() -> tuple[bytes, dict[str, Any], pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Return (artifact, metadata, training data, test data, a few rows to try)."""
    data = load_iris()
    frame = pd.DataFrame(data.data, columns=FEATURES)
    frame[TARGET] = [str(data.target_names[i]) for i in data.target]
    train, test = train_test_split(frame, test_size=0.3, random_state=7, stratify=frame[TARGET])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(train[FEATURES].to_numpy(), train[TARGET].to_numpy())
    metadata = {
        "feature_names": FEATURES,
        "target": TARGET,
        "task": "classification",
        "bias_variance_rounds": 10,
        "description": "Sample model: iris flower species from four measurements",
    }
    # every test row, so that trying them at random looks like the data the model was checked on
    rows = test.sample(frac=1.0, random_state=3).to_dict(orient="records")
    return sio.dumps(model), metadata, train, test, rows

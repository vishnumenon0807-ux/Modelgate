from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import text

from modelgate.api import create_app
from modelgate.config import Settings
from modelgate.db import Base, make_engine

FEATURES = ["f0", "f1", "f2", "f3", "f4"]


@pytest.fixture(scope="session")
def data() -> dict:
    X, y = make_classification(
        n_samples=2400,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        flip_y=0.08,
        class_sep=0.9,
        random_state=3,
    )
    rng = np.random.default_rng(3)
    df = pd.DataFrame(X.round(5), columns=FEATURES)
    df["target"] = y
    df["group"] = rng.choice(["A", "B"], size=len(df))
    train, evaluation, live = df.iloc[:1200], df.iloc[1200:1800], df.iloc[1800:]
    Xt, yt = train[FEATURES].to_numpy(), train["target"].to_numpy()
    wrong = 1 - yt
    return {
        "train": train,
        "eval": evaluation,
        "live": live,
        "good": LogisticRegression(max_iter=1000).fit(Xt, yt),
        "overfit": DecisionTreeClassifier(random_state=0).fit(Xt, yt),
        "bad": LogisticRegression(max_iter=1000).fit(Xt, wrong),
    }


def dump(model) -> bytes:
    return sio.dumps(model)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.fixture
def settings(tmp_path) -> Settings:
    # Set MODELGATE_TEST_DATABASE_URL to run the suite against PostgreSQL instead of SQLite.
    url = os.getenv("MODELGATE_TEST_DATABASE_URL")
    if url:
        engine = make_engine(url)
        Base.metadata.drop_all(engine)
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
        engine.dispose()
    return Settings(
        database_url=url or f"sqlite:///{tmp_path / 'test.db'}",
        auth_enabled=False,
        rate_limit_rps=0,
        monitor_interval_s=0,
        max_batch_wait_ms=1,
        canary_min_requests=40,
        min_labelled=20,
        drift_min_rows=50,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def register(client, data):
    def _register(
        model_key: str, name: str = "credit", sensitive: bool = True, with_data: bool = True, **meta
    ):
        metadata = {"feature_names": FEATURES, "target": "target", "bias_variance_rounds": 4, **meta}
        if sensitive:
            metadata["sensitive_feature"] = "group"
        files = {"artifact": ("model.joblib", dump(data[model_key]), "application/octet-stream")}
        if with_data:
            files["train_data"] = ("train.csv", csv_bytes(data["train"]), "text/csv")
            files["eval_data"] = ("eval.csv", csv_bytes(data["eval"]), "text/csv")
        response = client.post(
            f"/v1/models/{name}/versions", files=files, data={"metadata": json.dumps(metadata)}
        )
        assert response.status_code == 201, response.text
        return response.json()

    return _register


def send_traffic(
    client, live: pd.DataFrame, name: str = "credit", n: int = 200, label: bool = True, shift: float = 0.0
):
    """Send single-row requests, optionally post the true labels back. Returns versions seen."""
    versions: dict[int, int] = {}
    items = []
    rows = live.iloc[:n]
    for i, (_, row) in enumerate(rows.iterrows()):
        values = [float(row[f]) for f in FEATURES]
        values[0] += shift
        response = client.post(
            f"/v1/models/{name}/predict", json={"instances": [values], "routing_key": f"user-{i}"}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        versions[body["version"]] = versions.get(body["version"], 0) + 1
        items.append({"request_id": body["request_ids"][0], "label": int(row["target"])})
    if label:
        response = client.post("/v1/feedback", json={"items": items})
        assert response.json()["updated"] == len(items)
    return versions

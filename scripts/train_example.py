"""Train the example models used by the demo and the load test.

Writes to examples/out:
  train.csv, eval.csv, live.csv   synthetic binary classification data with a `group` column
  v1_logreg.skops                 a balanced baseline
  v2_tree.skops                   an unpruned decision tree that overfits (the gate blocks it)
  v3_forest.skops                 a better model (rolled out through a canary)
  v5_forest.onnx                  v3_forest exported to ONNX (served by ONNX Runtime, used as a shadow)
  v4_broken.skops                 trained with the feature columns in the wrong order (caught on live traffic)
  metadata.json                   the metadata sent with each registration
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = [f"f{i}" for i in range(8)]
OUT = Path(__file__).resolve().parent.parent / "examples" / "out"


def make_data(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X, y = make_classification(
        n_samples=8000,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        flip_y=0.08,
        class_sep=0.9,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X.round(5), columns=FEATURES)
    df["target"] = y
    df["group"] = rng.choice(["A", "B"], size=len(df), p=[0.6, 0.4])
    return df.iloc[:5000], df.iloc[5000:6500], df.iloc[6500:]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, evaluation, live = make_data()
    train.to_csv(OUT / "train.csv", index=False)
    evaluation.to_csv(OUT / "eval.csv", index=False)
    live.to_csv(OUT / "live.csv", index=False)
    X, y = train[FEATURES].to_numpy(), train["target"].to_numpy()

    # A classic train/serve skew bug: the training job read the feature columns in the wrong order.
    X_wrong_order = X[:, ::-1]

    models = {
        "v1_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y),
        "v2_tree": DecisionTreeClassifier(random_state=0).fit(X, y),
        "v3_forest": RandomForestClassifier(
            n_estimators=60, max_depth=7, min_samples_leaf=8, random_state=0
        ).fit(X, y),
        "v4_broken": RandomForestClassifier(
            n_estimators=60, max_depth=7, min_samples_leaf=8, random_state=0
        ).fit(X_wrong_order, y),
    }
    for name, model in models.items():
        # skops is a safe format: loading it cannot run code, unlike pickle or joblib
        sio.dump(model, OUT / f"{name}.skops")
        acc = (model.predict(evaluation[FEATURES].to_numpy()) == evaluation["target"].to_numpy()).mean()
        print(f"{name:10s} holdout accuracy {acc:.3f}")

    # The same forest exported to ONNX. ONNX Runtime runs it far faster than scikit-learn does.
    try:
        from skl2onnx import to_onnx

        onnx_model = to_onnx(
            models["v3_forest"], X[:1].astype(np.float32), options={"zipmap": False}, target_opset=17
        )
        (OUT / "v5_forest.onnx").write_bytes(onnx_model.SerializeToString())
        print("v5_forest.onnx written (ONNX export of v3_forest)")
    except ImportError:
        print("skl2onnx is not installed, skipping the ONNX example (pip install skl2onnx)")

    metadata = {
        "feature_names": FEATURES,
        "target": "target",
        "sensitive_feature": "group",
        "task": "classification",
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

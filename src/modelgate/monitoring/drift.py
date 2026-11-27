"""Data drift: compare live inputs and outputs with what the model saw in training.

Two measures per numeric feature:
- PSI (population stability index) over training-set decile bins. The usual reading is
  below 0.10 stable, 0.10 to 0.25 moderate shift, above 0.25 large shift.
- Two-sample Kolmogorov-Smirnov test against a stored sample of the training column.

Drift needs no labels, so it is the early warning while true labels are still pending.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

EPS = 1e-4


def _numeric_reference(column: np.ndarray, n_bins: int, sample_size: int, rng: np.random.Generator) -> dict:
    column = column[~np.isnan(column)]
    if column.size == 0:
        return {"type": "numeric", "inner_edges": [], "proportions": [1.0], "sample": []}
    edges = np.unique(np.quantile(column, np.linspace(0, 1, n_bins + 1)))
    inner = edges[1:-1]
    sample = column if column.size <= sample_size else rng.choice(column, sample_size, replace=False)
    return {
        "type": "numeric",
        "inner_edges": inner.tolist(),
        "proportions": _proportions(column, inner).tolist(),
        "sample": np.sort(sample).round(6).tolist(),
        "mean": float(column.mean()),
        "std": float(column.std()),
    }


def _proportions(column: np.ndarray, inner_edges: np.ndarray | list) -> np.ndarray:
    inner = np.asarray(inner_edges, dtype=float)
    counts = np.bincount(np.digitize(column, inner), minlength=len(inner) + 1).astype(float)
    return counts / max(counts.sum(), 1.0)


def psi(expected: np.ndarray | list, actual: np.ndarray | list) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_feature_reference(
    X: np.ndarray, feature_names: list[str], n_bins: int = 10, sample_size: int = 500, seed: int = 0
) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    return {
        name: _numeric_reference(X[:, i], n_bins, sample_size, rng) for i, name in enumerate(feature_names)
    }


def build_prediction_reference(predictions: np.ndarray, task: str) -> dict:
    if task == "classification":
        labels, counts = np.unique(np.asarray(predictions).astype(str), return_counts=True)
        total = counts.sum()
        return {
            "type": "categorical",
            "proportions": {str(k): float(c / total) for k, c in zip(labels, counts)},
        }
    return _numeric_reference(np.asarray(predictions, dtype=float), 10, 500, np.random.default_rng(0))


def _status(value: float, warn: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


def feature_drift(
    reference: dict[str, dict],
    X_live: np.ndarray,
    feature_names: list[str],
    warn: float = 0.10,
    alert: float = 0.25,
) -> dict[str, dict]:
    X_live = np.asarray(X_live, dtype=float)
    report: dict[str, dict] = {}
    for i, name in enumerate(feature_names):
        ref = reference.get(name)
        if not ref:
            continue
        live = X_live[:, i]
        live = live[~np.isnan(live)]
        if live.size == 0:
            continue
        value = psi(ref["proportions"], _proportions(live, ref["inner_edges"]))
        entry: dict[str, Any] = {"psi": round(value, 4), "status": _status(value, warn, alert)}
        if ref.get("sample"):
            ks = stats.ks_2samp(np.asarray(ref["sample"]), live)
            entry["ks_statistic"] = round(float(ks.statistic), 4)
            entry["ks_pvalue"] = float(ks.pvalue)
        entry["live_mean"] = round(float(live.mean()), 4)
        entry["reference_mean"] = round(float(ref.get("mean", 0.0)), 4)
        report[name] = entry
    return report


def prediction_drift(reference: dict, outputs: list, warn: float = 0.10, alert: float = 0.25) -> dict | None:
    if not reference or not outputs:
        return None
    if reference["type"] == "categorical":
        expected = reference["proportions"]
        labels, counts = np.unique(np.asarray(outputs).astype(str), return_counts=True)
        live = {str(k): float(c / counts.sum()) for k, c in zip(labels, counts)}
        keys = sorted(set(expected) | set(live))
        value = psi([expected.get(k, 0.0) for k in keys], [live.get(k, 0.0) for k in keys])
        return {"psi": round(value, 4), "status": _status(value, warn, alert), "live_proportions": live}
    live_values = np.asarray(outputs, dtype=float)
    value = psi(reference["proportions"], _proportions(live_values, reference["inner_edges"]))
    return {"psi": round(value, 4), "status": _status(value, warn, alert)}


def worst_status(statuses: list[str]) -> str:
    for level in ("alert", "warn"):
        if level in statuses:
            return level
    return "ok"

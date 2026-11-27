"""Offline evaluation run when a version is registered. Its report feeds the promotion gate.

Three checks:
1. Holdout metrics and the train/holdout gap.
2. Bias-variance decomposition: the estimator is refitted on bootstrap resamples of the
   training set and every refit predicts the same holdout rows.
   - Regression (squared loss): expected loss = bias^2 + variance, exactly.
   - Classification (0-1 loss, Domingos 2000): bias is the error of the majority-vote
     prediction, variance is how often single refits disagree with that vote. These two do
     not add up to the loss for 0-1 loss, so all three numbers are reported.
3. Group fairness on an optional sensitive column: accuracy, selection rate and true positive
   rate per group, with demographic parity and equal opportunity differences.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score


def evaluate_holdout(
    model: Any,
    task: str,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    X_train: np.ndarray | None = None,
    y_train: np.ndarray | None = None,
) -> dict:
    pred = model.predict(X_eval)
    report: dict[str, Any] = {"task": task, "n_eval": int(len(y_eval))}
    if task == "classification":
        acc = float(accuracy_score(y_eval, pred))
        report["metrics"] = {
            "accuracy": round(acc, 4),
            "f1_macro": round(float(f1_score(y_eval, pred, average="macro")), 4),
        }
        report["primary"] = {"metric": "accuracy", "value": round(acc, 4)}
        if X_train is not None and y_train is not None:
            train = float(accuracy_score(y_train, model.predict(X_train)))
            report["train_metrics"] = {"accuracy": round(train, 4)}
            report["generalisation_gap"] = round(train - acc, 4)
    else:
        r2 = float(r2_score(y_eval, pred))
        report["metrics"] = {
            "r2": round(r2, 4),
            "mae": round(float(mean_absolute_error(y_eval, pred)), 6),
            "rmse": round(float(np.sqrt(mean_squared_error(y_eval, pred))), 6),
        }
        report["primary"] = {"metric": "r2", "value": round(r2, 4)}
        if X_train is not None and y_train is not None:
            train = float(r2_score(y_train, model.predict(X_train)))
            report["train_metrics"] = {"r2": round(train, 4)}
            report["generalisation_gap"] = round(train - r2, 4)
    return report


def bias_variance(
    model: Any,
    task: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    rounds: int = 15,
    max_train: int = 3000,
    max_eval: int = 2000,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    if len(X_train) > max_train:
        keep = rng.choice(len(X_train), max_train, replace=False)
        X_train, y_train = X_train[keep], y_train[keep]
    if len(X_eval) > max_eval:
        keep = rng.choice(len(X_eval), max_eval, replace=False)
        X_eval, y_eval = X_eval[keep], y_eval[keep]

    n = len(X_train)
    all_preds = []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        if task == "classification" and len(np.unique(y_train[idx])) < 2:
            continue
        estimator = clone(model)
        estimator.fit(X_train[idx], y_train[idx])
        all_preds.append(estimator.predict(X_eval))
    if len(all_preds) < 2:
        raise ValueError("not enough successful bootstrap refits")
    preds = np.asarray(all_preds)

    if task == "classification":
        classes = np.unique(np.concatenate([preds.ravel().astype(str), np.asarray(y_eval).astype(str)]))
        encoded = np.searchsorted(classes, preds.astype(str))
        truth = np.searchsorted(classes, np.asarray(y_eval).astype(str))
        votes = np.apply_along_axis(lambda col: np.bincount(col, minlength=len(classes)), 0, encoded)
        main = votes.argmax(axis=0)
        return {
            "loss": "zero_one",
            "rounds": int(len(preds)),
            "expected_loss": round(float((encoded != truth).mean()), 4),
            "bias": round(float((main != truth).mean()), 4),
            "variance": round(float((encoded != main).mean()), 4),
        }
    preds = preds.astype(float)
    main = preds.mean(axis=0)
    y = np.asarray(y_eval, dtype=float)
    return {
        "loss": "squared",
        "rounds": int(len(preds)),
        "expected_loss": round(float(((preds - y) ** 2).mean()), 6),
        "bias": round(float(((main - y) ** 2).mean()), 6),
        "variance": round(float(preds.var(axis=0).mean()), 6),
    }


def fairness(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, min_group: int = 20) -> dict:
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    groups = np.asarray(groups).astype(str)
    classes = np.unique(y_true)
    binary = len(classes) == 2
    positive = classes[-1] if binary else None

    per_group: dict[str, dict] = {}
    for g in np.unique(groups):
        mask = groups == g
        entry: dict[str, Any] = {
            "n": int(mask.sum()),
            "accuracy": round(float((y_true[mask] == y_pred[mask]).mean()), 4),
        }
        if binary:
            entry["selection_rate"] = round(float((y_pred[mask] == positive).mean()), 4)
            positives = mask & (y_true == positive)
            entry["true_positive_rate"] = (
                round(float((y_pred[positives] == positive).mean()), 4) if positives.any() else None
            )
        entry["small_sample"] = bool(mask.sum() < min_group)
        per_group[str(g)] = entry

    usable = [v for v in per_group.values() if not v["small_sample"]] or list(per_group.values())

    def spread(key: str) -> float | None:
        values = [v[key] for v in usable if v.get(key) is not None]
        return round(max(values) - min(values), 4) if len(values) >= 2 else None

    report: dict[str, Any] = {"groups": per_group, "accuracy_difference": spread("accuracy")}
    if binary:
        report["positive_label"] = str(positive)
        report["demographic_parity_difference"] = spread("selection_rate")
        report["equal_opportunity_difference"] = spread("true_positive_rate")
    return report


def diagnose(report: dict, min_score: float, max_gap: float) -> str:
    """Plain-language reading of the report: overfit, underfit or balanced."""
    holdout = report.get("holdout") or {}
    if not holdout:
        return "no holdout data supplied, so the model could not be diagnosed"
    score = holdout["primary"]["value"]
    metric = holdout["primary"]["metric"]
    gap = holdout.get("generalisation_gap")
    bv = report.get("bias_variance") or {}
    parts = []
    if gap is not None and gap > max_gap:
        parts.append(
            f"high variance (overfitting): train {metric} is {gap:.3f} above holdout {metric} ({score:.3f})"
        )
    elif score < min_score:
        parts.append(
            f"high bias (underfitting): holdout {metric} is {score:.3f}, with train and holdout close together"
        )
    else:
        parts.append(
            f"balanced: holdout {metric} {score:.3f}"
            + (f", train/holdout gap {gap:.3f}" if gap is not None else "")
        )
    if bv:
        parts.append(f"bootstrap bias {bv['bias']}, variance {bv['variance']} ({bv['loss']} loss)")
    return "; ".join(parts)


def gate_check(report: dict, min_score: float, max_gap: float, max_fairness_gap: float) -> list[str]:
    """Reasons a version must not take traffic. An empty list means it passes."""
    holdout = (report or {}).get("holdout")
    if not holdout:
        return ["no evaluation data was supplied at registration"]
    failures = []
    score, metric = holdout["primary"]["value"], holdout["primary"]["metric"]
    if score < min_score:
        failures.append(f"holdout {metric} {score:.3f} is below the minimum {min_score:.2f}")
    gap = holdout.get("generalisation_gap")
    if gap is not None and gap > max_gap:
        failures.append(f"train/holdout gap {gap:.3f} is above the maximum {max_gap:.2f} (overfitting)")
    fair = (report or {}).get("fairness") or {}
    for key in ("demographic_parity_difference", "equal_opportunity_difference"):
        value = fair.get(key)
        if value is not None and value > max_fairness_gap:
            failures.append(
                f"{key.replace('_', ' ')} {value:.3f} is above the maximum {max_fairness_gap:.2f}"
            )
    return failures

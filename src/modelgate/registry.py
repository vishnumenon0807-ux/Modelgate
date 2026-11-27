"""Model registry: versions, stages, traffic weights and the in-memory cache of loaded models.

Stages: staging -> canary -> production -> archived. One production version and at most
one canary per model name. The canary receives `traffic_weight` of requests.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from .batching import DynamicBatcher
from .config import Settings
from .db import Artifact, Event, ModelVersion, utcnow
from .llm import Provider, build_provider
from .metrics import Metrics
from .monitoring import drift, evaluation
from .security import ArtifactRejected, check_llm_url, detect_format, load_estimator, sign, verify_artifact


class RegistryError(Exception):
    """Bad input or an illegal stage change. Maps to HTTP 400/409."""


class NotFound(RegistryError):
    pass


class GateFailed(RegistryError):
    def __init__(self, failures: list[str]) -> None:
        super().__init__("evaluation gate failed: " + "; ".join(failures))
        self.failures = failures


def _bucket(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


@dataclass(frozen=True)
class RoutingTable:
    kind: str
    production: int | None
    canary: int | None
    canary_weight: float
    shadow: int | None = None
    shadow_rate: float = 0.0

    def choose(self, routing_key: str | None) -> int | None:
        """Pick the version for one request. The same routing key always lands on the same side."""
        if self.canary is not None and self.canary_weight > 0:
            bucket = _bucket(routing_key) if routing_key else random.random()
            if bucket < self.canary_weight:
                return self.canary
        return self.production

    def mirror(self, routing_key: str | None) -> int | None:
        """The shadow version if this request should be copied to it, otherwise None."""
        if self.shadow is None or self.shadow_rate <= 0:
            return None
        bucket = _bucket("shadow:" + routing_key) if routing_key else random.random()
        return self.shadow if bucket < self.shadow_rate else None


@dataclass
class LoadedModel:
    name: str
    version: int
    kind: str
    task: str
    feature_names: list[str]
    config: dict[str, Any] = field(default_factory=dict)
    batcher: DynamicBatcher | None = None
    provider: Provider | None = None
    # for explanations: scores for a matrix of rows, and the training average of every feature
    scorer: Any = None
    baseline: list[float] | None = None


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _predict_fn(estimator: Any, task: str, feature_names: list[str]):
    if hasattr(estimator, "predict_with_confidence"):  # ONNX backend
        return estimator.predict_with_confidence
    wants_frame = hasattr(estimator, "feature_names_in_")
    has_proba = task == "classification" and hasattr(estimator, "predict_proba")

    def predict(matrix: np.ndarray) -> tuple[list, list | None]:
        data = pd.DataFrame(matrix, columns=feature_names) if wants_frame else matrix
        if has_proba:
            proba = estimator.predict_proba(data)
            labels = np.asarray(estimator.classes_)[proba.argmax(axis=1)]
            return labels.tolist(), proba.max(axis=1).round(6).tolist()
        return np.asarray(estimator.predict(data)).tolist(), None

    return predict


def _score_fn(estimator: Any, task: str, feature_names: list[str]):
    """Rows in, scores out: class probabilities [n, classes] or regression values [n]. None if unavailable."""
    if hasattr(estimator, "predict_scores"):  # ONNX backend
        return estimator.predict_scores
    wants_frame = hasattr(estimator, "feature_names_in_")
    if task == "classification" and not hasattr(estimator, "predict_proba"):
        return None

    def scores(matrix: np.ndarray) -> np.ndarray:
        data = pd.DataFrame(matrix, columns=feature_names) if wants_frame else matrix
        if task == "classification":
            return np.asarray(estimator.predict_proba(data), dtype=float)
        return np.asarray(estimator.predict(data), dtype=float).reshape(-1)

    return scores


class Registry:
    def __init__(
        self, settings: Settings, session_factory: sessionmaker, metrics: Metrics, shared: Any = None
    ) -> None:
        self._settings = settings
        self._shared = shared
        self._session_factory = session_factory
        self._metrics = metrics
        self._executor = ThreadPoolExecutor(
            max_workers=max(2, settings.max_concurrent_batches), thread_name_prefix="inference"
        )
        self._loaded: dict[tuple[str, int], LoadedModel] = {}
        self._load_lock = threading.Lock()
        self._routes: dict[str, tuple[float, RoutingTable | None]] = {}
        self._exported: dict[str, set[int]] = {}
        self._retired: list[LoadedModel] = []
        self._route_ttl_s = 1.0

    # ---------------------------------------------------------------- registration

    def register_sklearn(
        self,
        name: str,
        artifact: bytes,
        meta: dict[str, Any],
        train_df: pd.DataFrame | None = None,
        eval_df: pd.DataFrame | None = None,
        actor: str = "api",
    ) -> ModelVersion:
        """Store a scikit-learn artifact, build drift references and run the offline evaluation.

        The artifact must be a skops file unless pickle is explicitly allowed, see security.load_estimator.
        """
        feature_names = meta.get("feature_names")
        if not feature_names or not all(isinstance(f, str) for f in feature_names):
            raise RegistryError("metadata.feature_names must be a non-empty list of column names")
        target = meta.get("target", "target")
        sensitive = meta.get("sensitive_feature")

        classes = meta.get("classes")
        if classes is not None and not isinstance(classes, list):
            raise RegistryError("metadata.classes must be a list of labels")
        loader_meta = {"n_features": len(feature_names), "task": meta.get("task"), "classes": classes}
        try:
            estimator = load_estimator(artifact, self._settings, loader_meta)
        except ArtifactRejected as exc:
            raise RegistryError(str(exc)) from exc
        if not hasattr(estimator, "predict"):
            raise RegistryError("artifact has no predict method")
        task = (
            meta.get("task")
            or getattr(estimator, "task", None)
            or ("classification" if is_classifier(estimator) else "regression")
        )
        if task not in {"classification", "regression"}:
            raise RegistryError("metadata.task must be 'classification' or 'regression'")
        refittable = detect_format(artifact) != "onnx"
        predict = _predict_fn(estimator, task, feature_names)
        try:
            predict(np.zeros((2, len(feature_names))))
        except Exception as exc:
            raise RegistryError(f"model rejected an input with {len(feature_names)} features: {exc}") from exc

        def split(df: pd.DataFrame, label: str) -> tuple[np.ndarray, np.ndarray | None]:
            missing = [c for c in feature_names if c not in df.columns]
            if missing:
                raise RegistryError(f"{label} is missing feature columns: {missing}")
            X = df[feature_names].to_numpy(dtype=float)
            y = df[target].to_numpy() if target in df.columns else None
            return X, y

        reference: dict[str, Any] = {}
        report: dict[str, Any] = {}
        X_train = y_train = None
        if train_df is not None:
            X_train, y_train = split(train_df, "train_data")
            reference = {
                "features": drift.build_feature_reference(X_train, feature_names),
                "predictions": drift.build_prediction_reference(np.asarray(predict(X_train)[0]), task),
            }
        if eval_df is not None:
            X_eval, y_eval = split(eval_df, "eval_data")
            if y_eval is None:
                raise RegistryError(f"eval_data has no '{target}' column")
            frame = (
                (lambda X: pd.DataFrame(X, columns=feature_names))
                if hasattr(estimator, "feature_names_in_")
                else (lambda X: X)
            )
            report["holdout"] = evaluation.evaluate_holdout(
                estimator,
                task,
                frame(X_eval),
                y_eval,
                frame(X_train) if X_train is not None and y_train is not None else None,
                y_train,
            )
            if not refittable:
                report["bias_variance_note"] = (
                    "not available for ONNX models: the decomposition refits the estimator, and an exported "
                    "graph cannot be refitted. The train/holdout gap is still checked"
                )
            elif X_train is not None and y_train is not None and meta.get("bias_variance", True):
                try:
                    report["bias_variance"] = evaluation.bias_variance(
                        estimator,
                        task,
                        X_train,
                        y_train,
                        X_eval,
                        y_eval,
                        rounds=int(meta.get("bias_variance_rounds", 15)),
                    )
                except Exception as exc:  # estimator cannot be refitted, report it and carry on
                    report["bias_variance_error"] = str(exc)
            if sensitive:
                if sensitive not in eval_df.columns:
                    raise RegistryError(f"eval_data has no sensitive column '{sensitive}'")
                if task == "classification":
                    report["fairness"] = evaluation.fairness(
                        y_eval, np.asarray(predict(X_eval)[0]), eval_df[sensitive].to_numpy()
                    )
                    report["fairness"]["sensitive_feature"] = sensitive
            report["gate_failures"] = evaluation.gate_check(
                report,
                self._settings.gate_min_score,
                self._settings.gate_max_generalisation_gap,
                self._settings.gate_max_fairness_gap,
            )
        report["diagnosis"] = evaluation.diagnose(
            report, self._settings.gate_min_score, self._settings.gate_max_generalisation_gap
        )

        sha = hashlib.sha256(artifact).hexdigest()
        signature = sign(self._settings.signing_key, artifact) if self._settings.signing_key else None
        with self._session_factory() as session:
            version = self._next_version(session, name, "tabular")
            row = ModelVersion(
                name=name,
                version=version,
                kind="tabular",
                task=task,
                artifact_format=detect_format(artifact),
                sha256=sha,
                signature=signature,
                feature_names=list(feature_names),
                reference_stats=to_jsonable(reference),
                eval_report=to_jsonable(report),
                config={"target": str(target), **({"classes": to_jsonable(classes)} if classes else {})},
                description=str(meta.get("description", ""))[:500],
                created_by=actor,
            )
            session.add(row)
            session.flush()
            session.add(Artifact(version_id=row.id, data=artifact))
            session.add(
                Event(
                    model_name=name,
                    version=version,
                    type="registered",
                    actor=actor,
                    detail={
                        "sha256": sha,
                        "task": task,
                        "format": row.artifact_format,
                        "signed": signature is not None,
                    },
                )
            )
            session.commit()
            return row

    def register_llm(self, name: str, config: dict[str, Any], actor: str = "api") -> ModelVersion:
        if config.get("provider") not in {"mock", "openai_compatible"}:
            raise RegistryError("provider must be 'mock' or 'openai_compatible'")
        if config["provider"] == "openai_compatible" and not (config.get("model") and config.get("base_url")):
            raise RegistryError("an openai_compatible provider needs 'model' and 'base_url'")
        if config["provider"] == "openai_compatible":
            try:
                check_llm_url(config["base_url"], self._settings.llm_allowed_hosts)
            except ValueError as exc:
                raise RegistryError(str(exc)) from exc
        with self._session_factory() as session:
            version = self._next_version(session, name, "llm")
            row = ModelVersion(
                name=name,
                version=version,
                kind="llm",
                task="generation",
                config=to_jsonable(config),
                description=str(config.get("description", ""))[:500],
                created_by=actor,
            )
            session.add(row)
            session.add(
                Event(
                    model_name=name,
                    version=version,
                    type="registered",
                    actor=actor,
                    detail={"provider": config.get("provider")},
                )
            )
            session.commit()
            return row

    @staticmethod
    def _next_version(session: Session, name: str, kind: str) -> int:
        existing = session.execute(
            select(ModelVersion.kind).where(ModelVersion.name == name).limit(1)
        ).scalar()
        if existing is not None and existing != kind:
            raise RegistryError(f"model '{name}' already exists with kind '{existing}'")
        current = session.execute(
            select(func.max(ModelVersion.version)).where(ModelVersion.name == name)
        ).scalar()
        # deleted versions still appear in the audit trail, so their numbers are never handed out again
        recorded = session.execute(select(func.max(Event.version)).where(Event.model_name == name)).scalar()
        return max(current or 0, recorded or 0) + 1

    # ---------------------------------------------------------------- notes and deletion

    def set_note(self, name: str, version: int, note: str, actor: str = "api") -> ModelVersion:
        with self._session_factory() as session:
            row = self.get_version(session, name, version)
            row.description = note[:500]
            session.add(Event(model_name=name, version=version, type="note_changed", actor=actor, detail={}))
            session.commit()
            return row

    def delete_version(self, name: str, version: int, actor: str = "api") -> None:
        """Remove a version that takes no traffic: its artifact, its prediction logs and its registry row."""
        with self._session_factory() as session:
            row = self.get_version(session, name, version)
            if row.stage in ("production", "canary", "ab", "shadow"):
                raise RegistryError(
                    f"v{version} is {row.stage}. Stop it or make another version live before deleting it"
                )
            self._delete_rows(session, [row])
            session.add(
                Event(model_name=name, version=version, type="version_deleted", actor=actor, detail={})
            )
            session.commit()
        self._forget(name, [version])

    def delete_model(self, name: str, actor: str = "api") -> int:
        """Remove a model with every version, live or not. The audit trail is kept. Returns versions removed."""
        with self._session_factory() as session:
            rows = session.execute(select(ModelVersion).where(ModelVersion.name == name)).scalars().all()
            if not rows:
                raise NotFound(f"unknown model '{name}'")
            versions = [r.version for r in rows]
            self._delete_rows(session, rows)
            session.add(
                Event(model_name=name, type="model_deleted", actor=actor, detail={"versions": versions})
            )
            session.commit()
        self._forget(name, versions)
        return len(versions)

    @staticmethod
    def _delete_rows(session: Session, rows: list[ModelVersion]) -> None:
        from sqlalchemy import delete

        from .db import PredictionLog

        for row in rows:
            session.execute(delete(Artifact).where(Artifact.version_id == row.id))
            session.execute(
                delete(PredictionLog).where(
                    PredictionLog.model_name == row.name, PredictionLog.version == row.version
                )
            )
            session.delete(row)

    def _forget(self, name: str, versions: list[int]) -> None:
        for version in versions:
            loaded = self._loaded.pop((name, version), None)
            if loaded is not None:
                self._retired.append(loaded)  # its batcher is closed at shutdown
        self._after_change(name)

    # ---------------------------------------------------------------- lookup

    def get_version(self, session: Session, name: str, version: int) -> ModelVersion:
        row = session.execute(
            select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version)
        ).scalar_one_or_none()
        if row is None:
            raise NotFound(f"model '{name}' has no version {version}")
        return row

    def routing_table(self, name: str) -> RoutingTable | None:
        cached = self._routes.get(name)
        now = time.monotonic()
        if cached and cached[0] > now:
            return cached[1]
        with self._session_factory() as session:
            rows = session.execute(
                select(
                    ModelVersion.version, ModelVersion.stage, ModelVersion.traffic_weight, ModelVersion.kind
                ).where(
                    ModelVersion.name == name,
                    ModelVersion.stage.in_(("production", "canary", "ab", "shadow")),
                )
            ).all()
        table = None
        if rows:
            by_stage = {r.stage: r for r in rows}
            production, shadow = by_stage.get("production"), by_stage.get("shadow")
            # a canary and an A/B challenger both take a share of live traffic, and only one exists at a time
            canary = by_stage.get("canary") or by_stage.get("ab")
            table = RoutingTable(
                kind=rows[0].kind,
                production=production.version if production else None,
                canary=canary.version if canary else None,
                canary_weight=canary.traffic_weight if canary else 0.0,
                shadow=shadow.version if shadow else None,
                shadow_rate=shadow.traffic_weight if shadow else 0.0,
            )
        self._routes[name] = (now + self._route_ttl_s, table)
        self._export_weights(name, table)
        return table

    def _export_weights(self, name: str, table: RoutingTable | None) -> None:
        """Keep the traffic-share gauge right on every replica, including after a restart."""
        shares: dict[int, float] = {}
        if table is not None:
            if table.production is not None:
                shares[table.production] = 1.0 - (table.canary_weight if table.canary is not None else 0.0)
            if table.canary is not None:
                shares[table.canary] = table.canary_weight
        known = self._exported.setdefault(name, set())
        for version in known - set(shares):  # versions that left production or canary drop to zero
            self._metrics.traffic_weight.labels(name, str(version)).set(0.0)
        for version, share in shares.items():
            self._metrics.traffic_weight.labels(name, str(version)).set(share)
        known.update(shares)

    def peek(self, name: str, version: int) -> LoadedModel | None:
        return self._loaded.get((name, version))

    def get_loaded(self, name: str, version: int) -> LoadedModel:
        """Load a version into memory once. The artifact checksum is verified before unpickling."""
        key = (name, version)
        loaded = self._loaded.get(key)
        if loaded is not None:
            return loaded
        with self._load_lock:
            loaded = self._loaded.get(key)
            if loaded is not None:
                return loaded
            with self._session_factory() as session:
                row = self.get_version(session, name, version)
            if row.kind == "llm":
                loaded = LoadedModel(
                    name, version, "llm", row.task, [], dict(row.config), provider=build_provider(row.config)
                )
            else:
                with self._session_factory() as session:
                    data = session.execute(
                        select(Artifact.data).where(Artifact.version_id == row.id)
                    ).scalar()
                try:
                    if data is None:
                        raise ArtifactRejected("artifact bytes are missing from the database")
                    verify_artifact(data, row.sha256, row.signature, self._settings.signing_key)
                    loader_meta = {
                        "n_features": len(row.feature_names),
                        "task": row.task,
                        "classes": (row.config or {}).get("classes"),
                    }
                    estimator = load_estimator(data, self._settings, loader_meta)
                except ArtifactRejected as exc:
                    raise RegistryError(f"{name} v{version}: {exc}") from exc
                labels = (name, str(version))
                batcher = DynamicBatcher(
                    _predict_fn(estimator, row.task, list(row.feature_names)),
                    max_batch_size=self._settings.max_batch_size,
                    max_wait_ms=self._settings.max_batch_wait_ms,
                    max_concurrent_batches=self._settings.max_concurrent_batches,
                    executor=self._executor,
                    on_batch=lambda n, labels=labels: self._metrics.batch_size.labels(*labels).observe(n),
                )
                reference = (row.reference_stats or {}).get("features") or {}
                means = [reference.get(f, {}).get("mean") for f in row.feature_names]
                loaded = LoadedModel(
                    name,
                    version,
                    "tabular",
                    row.task,
                    list(row.feature_names),
                    config=dict(row.config or {}),
                    batcher=batcher,
                    scorer=_score_fn(estimator, row.task, list(row.feature_names)),
                    baseline=means if means and all(m is not None for m in means) else None,
                )
            self._loaded[key] = loaded
            return loaded

    # ---------------------------------------------------------------- stage changes

    def promote(
        self,
        name: str,
        version: int,
        stage: str,
        weight: float = 0.10,
        force: bool = False,
        actor: str = "api",
    ) -> ModelVersion:
        with self._session_factory() as session:
            row = self.get_version(session, name, version)
            # A shadow never answers a user, so it may skip the gate. That is what it is for.
            if row.kind == "tabular" and not force and stage in ("canary", "ab", "production"):
                failures = evaluation.gate_check(
                    row.eval_report,
                    self._settings.gate_min_score,
                    self._settings.gate_max_generalisation_gap,
                    self._settings.gate_max_fairness_gap,
                )
                if failures:
                    session.add(
                        Event(
                            model_name=name,
                            version=version,
                            type="gate_blocked",
                            actor=actor,
                            detail={"failures": failures, "stage": stage},
                        )
                    )
                    session.commit()
                    raise GateFailed(failures)
            live = (
                session.execute(
                    select(ModelVersion).where(
                        ModelVersion.name == name,
                        ModelVersion.stage.in_(("production", "canary", "ab", "shadow")),
                    )
                )
                .scalars()
                .all()
            )
            production = next((m for m in live if m.stage == "production"), None)
            canary = next((m for m in live if m.stage in ("canary", "ab")), None)
            now = utcnow()
            if stage == "production":
                if production is not None and production.id != row.id:
                    production.stage, production.traffic_weight, production.stage_changed_at = (
                        "archived",
                        0.0,
                        now,
                    )
                row.stage, row.traffic_weight, row.stage_changed_at, row.promoted_at = (
                    "production",
                    1.0,
                    now,
                    now,
                )
            elif stage in ("canary", "ab"):
                if production is None:
                    raise RegistryError(
                        "there is no production version yet, promote this one straight to production"
                    )
                if production.id == row.id:
                    raise RegistryError("this version is already in production")
                if canary is not None and canary.id != row.id:
                    canary.stage, canary.traffic_weight, canary.stage_changed_at = "staging", 0.0, now
                row.stage, row.traffic_weight, row.stage_changed_at = stage, float(weight), now
            elif stage == "shadow":
                shadow = next((m for m in live if m.stage == "shadow"), None)
                if production is None:
                    raise RegistryError(
                        "a shadow mirrors production traffic, and there is no production version yet"
                    )
                if production.id == row.id:
                    raise RegistryError("this version is already in production")
                if row.kind != "tabular":
                    raise RegistryError("shadow deployments are available for tabular models only")
                if list(row.feature_names) != list(production.feature_names):
                    raise RegistryError(
                        "a shadow must take the same features, in the same order, as production"
                    )
                if shadow is not None and shadow.id != row.id:
                    shadow.stage, shadow.traffic_weight, shadow.stage_changed_at = "staging", 0.0, now
                row.stage, row.traffic_weight, row.stage_changed_at = "shadow", float(weight), now
            elif stage == "staging":
                if production is not None and production.id == row.id:
                    raise RegistryError(
                        "the production version cannot be moved to staging, promote another one or roll back"
                    )
                row.stage, row.traffic_weight, row.stage_changed_at = "staging", 0.0, now
            else:
                raise RegistryError("stage must be 'shadow', 'canary', 'ab', 'production' or 'staging'")
            session.add(
                Event(
                    model_name=name,
                    version=version,
                    type=f"promoted_{stage}",
                    actor=actor,
                    detail={"weight": row.traffic_weight, "forced": force},
                )
            )
            session.commit()
            self._after_change(name)
            return row

    def set_canary_weight(self, name: str, version: int, weight: float, actor: str = "monitor") -> None:
        with self._session_factory() as session:
            row = self.get_version(session, name, version)
            if row.stage != "canary":
                raise RegistryError("version is not a canary")
            row.traffic_weight, row.stage_changed_at = float(weight), utcnow()
            session.add(
                Event(
                    model_name=name,
                    version=version,
                    type="canary_advanced",
                    actor=actor,
                    detail={"weight": weight},
                )
            )
            session.commit()
        self._after_change(name)

    def rollback(self, name: str, reasons: list[str] | None = None, actor: str = "api") -> dict[str, Any]:
        """Remove the canary if there is one. Otherwise put the previous production version back."""
        with self._session_factory() as session:
            versions = session.execute(select(ModelVersion).where(ModelVersion.name == name)).scalars().all()
            if not versions:
                raise NotFound(f"unknown model '{name}'")
            now = utcnow()
            canary = next((m for m in versions if m.stage in ("canary", "ab")), None)
            production = next((m for m in versions if m.stage == "production"), None)
            if canary is not None:
                canary.stage, canary.traffic_weight, canary.stage_changed_at = "archived", 0.0, now
                result = {
                    "rolled_back": canary.version,
                    "serving": production.version if production else None,
                }
                event_type, event_version = "canary_rolled_back", canary.version
            else:
                previous = sorted(
                    (m for m in versions if m.stage == "archived" and m.promoted_at is not None),
                    key=lambda m: m.promoted_at,
                    reverse=True,
                )
                if production is None or not previous:
                    raise RegistryError("nothing to roll back to")
                target = previous[0]
                production.stage, production.traffic_weight, production.stage_changed_at = (
                    "archived",
                    0.0,
                    now,
                )
                target.stage, target.traffic_weight, target.stage_changed_at = "production", 1.0, now
                result = {"rolled_back": production.version, "serving": target.version}
                event_type, event_version = "production_rolled_back", production.version
            session.add(
                Event(
                    model_name=name,
                    version=event_version,
                    type=event_type,
                    actor=actor,
                    detail={"reasons": reasons or [], **result},
                )
            )
            session.commit()
        self._metrics.rollbacks.labels(name).inc()
        self._after_change(name)
        return result

    def invalidate_routes(self, name: str = "") -> None:
        """Forget cached routing for one model, or for all of them."""
        if name:
            self._routes.pop(name, None)
        else:
            self._routes.clear()

    def _after_change(self, name: str) -> None:
        self._routes.pop(name, None)
        self.routing_table(name)  # reload now, which also refreshes this replica's gauges
        if self._shared is not None:
            self._shared.publish("routes", name)

    async def aclose(self) -> None:
        for loaded in [*self._loaded.values(), *self._retired]:
            if loaded.batcher is not None:
                await loaded.batcher.aclose()
            if loaded.provider is not None:
                await loaded.provider.aclose()
        self._loaded.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)

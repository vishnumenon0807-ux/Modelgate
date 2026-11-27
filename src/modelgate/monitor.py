"""Continuous model testing on live traffic.

Each cycle, for every live version:
- live score from labelled feedback, compared with the holdout score recorded at registration
- input and output drift against the training reference
- flagged-answer rate for LLM versions
- canary analysis: advance the traffic weight, promote, or roll back
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, aliased, sessionmaker

from .config import Settings
from .db import Event, ModelVersion, PredictionLog, utcnow
from .experiment import compare
from .logwriter import LogWriter
from .metrics import Metrics
from .monitoring import drift
from .registry import Registry, RegistryError
from .webhook import deliver

log = logging.getLogger(__name__)


def outputs_match(output: Any, label: Any) -> bool:
    try:
        return float(output) == float(label)
    except (TypeError, ValueError):
        return str(output) == str(label)


def version_stats(
    session: Session, name: str, version: int, task: str, since: datetime | None = None, limit: int = 5000
) -> dict[str, Any]:
    """Traffic, latency and quality numbers for one version over its most recent rows."""
    P = PredictionLog
    # A shadow row has no label of its own. It is scored with the label of the production
    # request it mirrors, whenever that label arrives.
    primary = aliased(PredictionLog)
    query = (
        select(
            P.status,
            P.latency_ms,
            P.output,
            P.label,
            P.labelled_at,
            P.groundedness,
            P.flagged,
            P.agreement,
            primary.label.label("primary_label"),
            primary.labelled_at.label("primary_labelled_at"),
        )
        .outerjoin(primary, P.shadow_of == primary.request_id)
        .where(P.model_name == name, P.version == version)
    )
    if since is not None:
        query = query.where(P.created_at >= since)
    rows = session.execute(query.order_by(P.created_at.desc()).limit(limit)).all()
    n = len(rows)
    stats: dict[str, Any] = {
        "n": n,
        "errors": 0,
        "error_rate": 0.0,
        "p50_ms": None,
        "p95_ms": None,
        "labelled": 0,
    }
    if n == 0:
        return stats
    errors = sum(1 for r in rows if r.status != "ok")
    latencies = np.asarray([r.latency_ms for r in rows if r.status == "ok"], dtype=float)
    stats.update(errors=errors, error_rate=round(errors / n, 4))
    if latencies.size:
        stats["p50_ms"] = round(float(np.percentile(latencies, 50)), 3)
        stats["p95_ms"] = round(float(np.percentile(latencies, 95)), 3)

    labelled = [
        (r.output, r.label if r.labelled_at is not None else r.primary_label)
        for r in rows
        if r.status == "ok" and (r.labelled_at is not None or r.primary_labelled_at is not None)
    ]
    stats["labelled"] = len(labelled)
    if labelled and task == "classification":
        stats["score_metric"] = "accuracy"
        stats["score"] = round(sum(outputs_match(out, label) for out, label in labelled) / len(labelled), 4)
    elif labelled and task == "regression":
        stats["score_metric"] = "mae"
        stats["score"] = round(float(np.mean([abs(float(out) - float(label)) for out, label in labelled])), 6)

    compared = [r for r in rows if r.agreement is not None]
    if compared:
        stats["compared"] = len(compared)
        stats["agreement_rate"] = round(sum(1 for r in compared if r.agreement) / len(compared), 4)

    checked = [r for r in rows if r.groundedness is not None]
    if checked:
        stats["checked"] = len(checked)
        stats["mean_groundedness"] = round(float(np.mean([r.groundedness for r in checked])), 4)
        stats["flagged_rate"] = round(sum(1 for r in checked if r.flagged) / len(checked), 4)
    return stats


def performance_report(row: ModelVersion, stats: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Compare the live score with the holdout baseline recorded at registration."""
    report: dict[str, Any] = {"labelled": stats.get("labelled", 0), "status": "insufficient_labels"}
    if "score" not in stats or stats["labelled"] < settings.min_labelled:
        return report
    metric = stats["score_metric"]
    report.update(metric=metric, live=stats["score"], status="ok")
    baseline = ((row.eval_report or {}).get("holdout") or {}).get("metrics", {}).get(metric)
    if baseline is None:
        report["status"] = "no_baseline"
        return report
    report["baseline"] = baseline
    if metric == "accuracy":
        drop = baseline - stats["score"]
    else:  # mae, lower is better, measured as relative increase
        drop = (stats["score"] - baseline) / baseline if baseline else 0.0
    report["drop"] = round(drop, 4)
    if drop > settings.accuracy_drop_alert:
        report["status"] = "alert"
    return report


def drift_report(session: Session, row: ModelVersion, settings: Settings) -> dict[str, Any]:
    reference = row.reference_stats or {}
    if not reference.get("features"):
        return {"status": "no_reference"}
    P = PredictionLog
    rows = session.execute(
        select(P.inputs, P.output)
        .where(P.model_name == row.name, P.version == row.version, P.status == "ok", P.inputs.is_not(None))
        .order_by(P.created_at.desc())
        .limit(settings.drift_window)
    ).all()
    if len(rows) < settings.drift_min_rows:
        return {"status": "insufficient_data", "rows": len(rows)}
    X = np.asarray([r.inputs for r in rows], dtype=float)
    features = drift.feature_drift(
        reference["features"], X, list(row.feature_names), settings.psi_warn, settings.psi_alert
    )
    predictions = drift.prediction_drift(
        reference.get("predictions") or {}, [r.output for r in rows], settings.psi_warn, settings.psi_alert
    )
    statuses = [f["status"] for f in features.values()] + ([predictions["status"]] if predictions else [])
    return {
        "status": drift.worst_status(statuses),
        "rows": len(rows),
        "features": features,
        "predictions": predictions,
        "drifted_features": [k for k, v in features.items() if v["status"] == "alert"],
    }


@dataclass
class Decision:
    action: str  # wait | advance | promote | rollback
    reasons: list[str] = field(default_factory=list)
    next_weight: float | None = None


def analyse_canary(production: dict, canary: dict, weight: float, settings: Settings) -> Decision:
    """Compare the canary with production over the same time window."""
    if canary["n"] < settings.canary_min_requests:
        return Decision(
            "wait", [f"canary has {canary['n']} of {settings.canary_min_requests} requests needed"]
        )
    reasons = []
    if canary["error_rate"] > production["error_rate"] + settings.canary_max_error_rate_delta:
        reasons.append(f"error rate {canary['error_rate']:.3f} vs production {production['error_rate']:.3f}")
    if (
        canary["p95_ms"] is not None
        and production["p95_ms"] is not None
        and canary["p95_ms"] > max(production["p95_ms"] * settings.canary_max_latency_ratio, 5.0)
    ):
        reasons.append(f"p95 latency {canary['p95_ms']} ms vs production {production['p95_ms']} ms")
    both_scored = (
        "score" in canary
        and "score" in production
        and min(canary["labelled"], production["labelled"]) >= settings.min_labelled
    )
    if both_scored:
        if canary["score_metric"] == "accuracy":
            worse = canary["score"] < production["score"] - settings.canary_max_score_drop
        else:
            worse = canary["score"] > production["score"] * (1 + settings.canary_max_score_drop)
        if worse:
            reasons.append(
                f"live {canary['score_metric']} {canary['score']} vs production {production['score']}"
            )
    if "flagged_rate" in canary:
        baseline = production.get("flagged_rate", 0.0)
        if canary["flagged_rate"] > baseline + settings.canary_max_flagged_delta:
            reasons.append(f"flagged answer rate {canary['flagged_rate']:.3f} vs production {baseline:.3f}")
    if reasons:
        return Decision("rollback", reasons)
    later = [s for s in settings.canary_steps if s > weight + 1e-9]
    if later:
        return Decision("advance", ["canary is healthy at this traffic share"], next_weight=later[0])
    return Decision("promote", ["canary is healthy at the final traffic share"])


def ab_outcomes(
    session: Session, name: str, a: ModelVersion, b: ModelVersion, since: datetime
) -> tuple[str, bool, list[float], list[float]]:
    """Outcome per request for both arms of an A/B test: (metric, higher is better, A, B)."""
    P = PredictionLog

    def rows(version: int):
        return session.execute(
            select(P.output, P.label, P.labelled_at, P.reward)
            .where(
                P.model_name == name,
                P.version == version,
                P.created_at >= since,
                P.status == "ok",
                P.shadow_of.is_(None),
            )
            .order_by(P.created_at.desc())
            .limit(50_000)
        ).all()

    ra, rb = rows(a.version), rows(b.version)
    rewards_a = [float(r.reward) for r in ra if r.reward is not None]
    rewards_b = [float(r.reward) for r in rb if r.reward is not None]
    if rewards_a and rewards_b:
        return "reward", True, rewards_a, rewards_b
    labelled = lambda found: [r for r in found if r.labelled_at is not None]  # noqa: E731
    if a.task == "regression":
        return (
            "absolute error",
            False,
            [abs(float(r.output) - float(r.label)) for r in labelled(ra)],
            [abs(float(r.output) - float(r.label)) for r in labelled(rb)],
        )
    return (
        "correct predictions",
        True,
        [float(outputs_match(r.output, r.label)) for r in labelled(ra)],
        [float(outputs_match(r.output, r.label)) for r in labelled(rb)],
    )


def assess_shadow(production: dict, shadow: dict, settings: Settings) -> dict[str, Any]:
    """Would this shadow be safe to put in front of users? Advice only, nothing acts on it."""
    decision = analyse_canary(production, shadow, weight=1.0, settings=settings)
    if decision.action == "wait":
        return {"verdict": "collecting", "reasons": [r.replace("canary", "shadow") for r in decision.reasons]}
    if decision.action == "rollback":
        return {"verdict": "not_ready", "reasons": decision.reasons}
    reasons = ["no worse than production on errors, latency and live score over the same requests"]
    if "score" not in shadow or shadow.get("labelled", 0) < settings.min_labelled:
        reasons = ["errors and latency are fine, but there are too few labels to compare accuracy yet"]
        return {"verdict": "collecting", "reasons": reasons}
    return {"verdict": "ready_for_canary", "reasons": reasons}


class Monitor:
    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker,
        registry: Registry,
        metrics: Metrics,
        writer: LogWriter,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._registry = registry
        self._metrics = metrics
        self._writer = writer
        self._alerting: set[tuple[str, int, str]] = set()
        self.last: dict[str, Any] = {}

    def model_report(self, name: str) -> dict[str, Any]:
        """Monitoring snapshot for one model. Read only."""
        s = self._settings
        self._writer.flush()
        with self._session_factory() as session:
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
            report: dict[str, Any] = {
                "model": name,
                "versions": {},
                "canary": None,
                "shadow": None,
                "experiment": None,
            }
            for row in live:
                stats = version_stats(session, name, row.version, row.task, limit=s.performance_window)
                entry: dict[str, Any] = {
                    "stage": row.stage,
                    "traffic_weight": row.traffic_weight,
                    "traffic": stats,
                }
                if row.kind == "tabular":
                    entry["performance"] = performance_report(row, stats, s)
                    # a shadow sees the same inputs as production, so its drift would be a duplicate
                    entry["drift"] = (
                        drift_report(session, row, s) if row.stage != "shadow" else {"status": "n/a"}
                    )
                else:
                    flagged = stats.get("flagged_rate")
                    entry["hallucination"] = {
                        "checked": stats.get("checked", 0),
                        "mean_groundedness": stats.get("mean_groundedness"),
                        "flagged_rate": flagged,
                    }
                report["versions"][str(row.version)] = entry
            production = next((m for m in live if m.stage == "production"), None)
            canary = next((m for m in live if m.stage == "canary"), None)
            if production is not None and canary is not None:
                since = canary.stage_changed_at
                prod_stats = version_stats(session, name, production.version, production.task, since=since)
                canary_stats = version_stats(session, name, canary.version, canary.task, since=since)
                decision = analyse_canary(prod_stats, canary_stats, canary.traffic_weight, s)
                report["canary"] = {
                    "version": canary.version,
                    "weight": canary.traffic_weight,
                    "window_start": since.isoformat() + "Z",
                    "production": prod_stats,
                    "canary": canary_stats,
                    "decision": {
                        "action": decision.action,
                        "reasons": decision.reasons,
                        "next_weight": decision.next_weight,
                    },
                }
            shadow = next((m for m in live if m.stage == "shadow"), None)
            if production is not None and shadow is not None:
                since = shadow.stage_changed_at
                prod_stats = version_stats(session, name, production.version, production.task, since=since)
                shadow_stats = version_stats(session, name, shadow.version, shadow.task, since=since)
                report["shadow"] = {
                    "version": shadow.version,
                    "sample_rate": shadow.traffic_weight,
                    "window_start": since.isoformat() + "Z",
                    "production": prod_stats,
                    "shadow": shadow_stats,
                    "agreement_rate": shadow_stats.get("agreement_rate"),
                    "assessment": assess_shadow(prod_stats, shadow_stats, s),
                }
            challenger = next((m for m in live if m.stage == "ab"), None)
            if production is not None and challenger is not None:
                since = challenger.stage_changed_at
                metric, higher_is_better, a, b = ab_outcomes(session, name, production, challenger, since)
                report["experiment"] = {
                    "a": production.version,
                    "b": challenger.version,
                    "b_share": challenger.traffic_weight,
                    "started": since.isoformat() + "Z",
                    "metric": metric,
                    "higher_is_better": higher_is_better,
                    "result": compare(a, b, higher_is_better, s.ab_min_outcomes),
                }
            return report

    def history(self, name: str, hours: float, buckets: int) -> dict[str, Any]:
        """Per-version time series for charts, bucketed in Python so it works the same on every database."""
        self._writer.flush()
        end = utcnow()
        start = end - timedelta(hours=hours)
        width = hours * 3600 / buckets
        P = PredictionLog
        with self._session_factory() as session:
            tasks = dict(
                session.execute(
                    select(ModelVersion.version, ModelVersion.task).where(ModelVersion.name == name)
                ).all()
            )
            rows = session.execute(
                select(P.version, P.created_at, P.status, P.latency_ms, P.output, P.label, P.labelled_at)
                .where(P.model_name == name, P.created_at >= start, P.shadow_of.is_(None))
                .order_by(P.created_at.desc())
                .limit(100_000)
            ).all()
        series: dict[int, dict[str, list]] = {}
        for r in rows:
            index = min(int((r.created_at - start).total_seconds() // width), buckets - 1)
            entry = series.setdefault(
                r.version,
                {
                    "requests": [0] * buckets,
                    "errors": [0] * buckets,
                    "_lat": [[] for _ in range(buckets)],
                    "_right": [0] * buckets,
                    "_labelled": [0] * buckets,
                },
            )
            entry["requests"][index] += 1
            if r.status != "ok":
                entry["errors"][index] += 1
                continue
            entry["_lat"][index].append(r.latency_ms)
            if r.labelled_at is not None and tasks.get(r.version) == "classification":
                entry["_labelled"][index] += 1
                entry["_right"][index] += outputs_match(r.output, r.label)
        versions = {}
        for version, entry in sorted(series.items()):
            versions[str(version)] = {
                "requests": entry["requests"],
                "errors": entry["errors"],
                "p95_ms": [round(float(np.percentile(v, 95)), 2) if v else None for v in entry["_lat"]],
                "accuracy": [
                    round(right / labelled, 4) if labelled >= 5 else None
                    for right, labelled in zip(entry["_right"], entry["_labelled"])
                ],
            }
        return {
            "model": name,
            "start": start.isoformat() + "Z",
            "end": end.isoformat() + "Z",
            "bucket_seconds": round(width, 1),
            "buckets": buckets,
            "versions": versions,
            "truncated": len(rows) == 100_000,
        }

    def run_cycle(self) -> dict[str, Any]:
        """One monitoring pass over every model: update gauges, record alerts, act on canaries."""
        with self._session_factory() as session:
            names = (
                session.execute(
                    select(ModelVersion.name)
                    .where(ModelVersion.stage.in_(("production", "canary", "ab", "shadow")))
                    .distinct()
                )
                .scalars()
                .all()
            )
        summary: dict[str, Any] = {}
        for name in names:
            try:
                report = self.model_report(name)
                self._export(name, report)
                report["action"] = self._act(name, report)
                summary[name] = report
            except Exception:
                log.exception("monitor cycle failed for model %s", name)
        self.purge_old_logs()
        self.purge_guests()
        self.last = summary
        return summary

    def purge_guests(self) -> int:
        """Clean up after guest keys that have expired: delete their models and retire the keys."""
        from .db import ApiKey

        removed = 0
        try:
            self._writer.flush()
            with self._session_factory() as session:
                expired = (
                    session.execute(
                        select(ApiKey).where(
                            ApiKey.role == "guest", ApiKey.revoked_at.is_(None), ApiKey.expires_at < utcnow()
                        )
                    )
                    .scalars()
                    .all()
                )
                targets = [(key.id, list(key.models or [])) for key in expired]
            for key_id, models in targets:
                for model in models:
                    try:
                        self._registry.delete_model(model, actor="monitor")
                        removed += 1
                    except RegistryError:
                        pass  # the guest never uploaded anything
                with self._session_factory() as session:
                    key = session.get(ApiKey, key_id)
                    key.revoked_at = utcnow()
                    session.commit()
        except Exception:
            log.exception("guest cleanup failed")
        return removed

    def purge_old_logs(self) -> int:
        """Retention: delete prediction logs older than `log_retention_days`. 0 keeps everything."""
        days = self._settings.log_retention_days
        if days <= 0:
            return 0
        try:
            with self._session_factory() as session:
                result = session.execute(
                    delete(PredictionLog).where(PredictionLog.created_at < utcnow() - timedelta(days=days))
                )
                session.commit()
        except Exception:
            log.exception("log retention failed")
            return 0
        if result.rowcount:
            self._metrics.logs_purged.inc(result.rowcount)
        return result.rowcount or 0

    def _export(self, name: str, report: dict[str, Any]) -> None:
        m = self._metrics
        for version, entry in report["versions"].items():
            perf = entry.get("performance") or {}
            if "live" in perf:
                m.live_score.labels(name, version, perf["metric"]).set(perf["live"])
            if "drop" in perf:
                m.score_drop.labels(name, version).set(perf["drop"])
            self._alert(name, int(version), "performance_alert", perf.get("status") == "alert", perf)

            dr = entry.get("drift") or {}
            for feature, values in (dr.get("features") or {}).items():
                m.feature_psi.labels(name, version, feature).set(values["psi"])
            if dr.get("predictions"):
                m.prediction_psi.labels(name, version).set(dr["predictions"]["psi"])
            self._alert(
                name,
                int(version),
                "drift_alert",
                dr.get("status") == "alert",
                {"drifted_features": dr.get("drifted_features"), "prediction_drift": dr.get("predictions")},
            )

            agreement = (entry.get("traffic") or {}).get("agreement_rate")
            if agreement is not None:
                m.shadow_agreement.labels(name, version).set(agreement)

            hall = entry.get("hallucination") or {}
            flagged = hall.get("flagged_rate")
            self._alert(
                name,
                int(version),
                "hallucination_alert",
                flagged is not None
                and hall.get("checked", 0) >= self._settings.min_labelled
                and flagged > self._settings.flagged_rate_alert,
                hall,
            )

    def _alert(self, name: str, version: int, kind: str, firing: bool, detail: dict[str, Any]) -> None:
        """Write one event when an alert starts and one when it clears, not one per cycle."""
        key = (name, version, kind)
        recovered = kind.replace("_alert", "_recovered")
        if firing and key not in self._alerting:
            self._alerting.add(key)
            # After a restart the in-memory state is empty. Ask the audit trail whether this
            # alert is already open before writing it a second time.
            if self._last_alert_event(name, version, kind, recovered) != kind:
                self._event(name, version, kind, detail)
                if kind in ("performance_alert", "drift_alert"):
                    self._request_retraining(name, version, kind, detail)
        elif not firing and (
            key in self._alerting or self._last_alert_event(name, version, kind, recovered) == kind
        ):
            self._alerting.discard(key)
            self._event(name, version, recovered, {})

    def _last_alert_event(self, name: str, version: int, kind: str, recovered: str) -> str | None:
        with self._session_factory() as session:
            return session.execute(
                select(Event.type)
                .where(Event.model_name == name, Event.version == version, Event.type.in_((kind, recovered)))
                .order_by(Event.id.desc())
                .limit(1)
            ).scalar()

    def _request_retraining(self, name: str, version: int, reason: str, detail: dict[str, Any]) -> None:
        """Call the retraining webhook, at most once per model per cooldown."""
        s = self._settings
        if not s.retrain_webhook_url:
            return
        try:
            with self._session_factory() as session:
                last = session.execute(
                    select(Event.created_at)
                    .where(Event.model_name == name, Event.type == "retrain_requested")
                    .order_by(Event.id.desc())
                    .limit(1)
                ).scalar()
            if last is not None and (utcnow() - last).total_seconds() < s.retrain_webhook_cooldown_s:
                return
            payload = {
                "event": "retrain_requested",
                "reason": reason,
                "model": name,
                "version": version,
                "detail": detail,
                "time": utcnow().isoformat() + "Z",
            }
            delivered, response = deliver(s.retrain_webhook_url, s.retrain_webhook_secret, payload)
            self._metrics.webhooks.labels("delivered" if delivered else "failed").inc()
            self._event(
                name,
                version,
                "retrain_requested",
                {"reason": reason, "delivered": delivered, "response": response},
            )
        except Exception:
            log.exception("retraining webhook failed for %s", name)

    def _event(self, name: str, version: int, kind: str, detail: dict[str, Any]) -> None:
        with self._session_factory() as session:
            session.add(Event(model_name=name, version=version, type=kind, actor="monitor", detail=detail))
            session.commit()

    def _act(self, name: str, report: dict[str, Any]) -> dict[str, Any] | None:
        canary = report.get("canary")
        if not canary or not self._settings.auto_rollout:
            return None
        decision = canary["decision"]
        action, version = decision["action"], canary["version"]
        try:
            if action == "rollback":
                self._registry.rollback(name, reasons=decision["reasons"], actor="monitor")
            elif action == "advance":
                self._registry.set_canary_weight(name, version, decision["next_weight"])
            elif action == "promote":
                self._registry.promote(name, version, "production", force=True, actor="monitor")
            else:
                return None
        except RegistryError:
            log.exception("could not apply canary decision for %s v%s", name, version)
            return None
        return {"action": action, "version": version, "reasons": decision["reasons"]}

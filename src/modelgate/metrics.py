"""Prometheus metrics. Each app instance owns its registry so tests can build many apps."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "modelgate_requests_total", "Served instances", ["model", "version", "status"], registry=r
        )
        self.latency = Histogram(
            "modelgate_request_latency_seconds",
            "End to end request latency",
            ["model", "version"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
            registry=r,
        )
        self.batch_size = Histogram(
            "modelgate_batch_size",
            "Rows per inference call",
            ["model", "version"],
            buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256),
            registry=r,
        )
        self.traffic_weight = Gauge(
            "modelgate_traffic_weight",
            "Share of traffic routed to a version",
            ["model", "version"],
            registry=r,
        )
        self.feature_psi = Gauge(
            "modelgate_feature_psi",
            "Population stability index per feature",
            ["model", "version", "feature"],
            registry=r,
        )
        self.prediction_psi = Gauge(
            "modelgate_prediction_psi",
            "Population stability index of model outputs",
            ["model", "version"],
            registry=r,
        )
        self.live_score = Gauge(
            "modelgate_live_score",
            "Rolling score from labelled feedback",
            ["model", "version", "metric"],
            registry=r,
        )
        self.score_drop = Gauge(
            "modelgate_score_drop", "Baseline score minus live score", ["model", "version"], registry=r
        )
        self.groundedness = Histogram(
            "modelgate_groundedness_score",
            "Groundedness of generated answers",
            ["model", "version"],
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=r,
        )
        self.flagged = Counter(
            "modelgate_flagged_generations_total",
            "Answers flagged as likely hallucination",
            ["model", "version"],
            registry=r,
        )
        self.rollbacks = Counter(
            "modelgate_rollbacks_total", "Automatic and manual rollbacks", ["model"], registry=r
        )
        self.log_queue = Gauge(
            "modelgate_log_queue_size", "Prediction log rows waiting to be written", registry=r
        )
        self.log_dropped = Counter(
            "modelgate_log_dropped_total", "Prediction log rows dropped under pressure", registry=r
        )
        self.auth_failures = Counter(
            "modelgate_auth_failures_total", "Rejected requests by reason", ["reason"], registry=r
        )
        self.rate_limited = Counter(
            "modelgate_rate_limited_total", "Requests refused by the rate limiter", ["key"], registry=r
        )
        self.logs_purged = Counter(
            "modelgate_logs_purged_total", "Prediction log rows deleted by the retention policy", registry=r
        )
        self.shadow = Counter(
            "modelgate_shadow_requests_total",
            "Instances mirrored to a shadow version",
            ["model", "version", "status"],
            registry=r,
        )
        self.shadow_agreement = Gauge(
            "modelgate_shadow_agreement",
            "Share of shadow predictions equal to production's",
            ["model", "version"],
            registry=r,
        )
        self.redis_errors = Counter(
            "modelgate_redis_errors_total", "Failed Redis operations", ["operation"], registry=r
        )
        self.monitor_leader = Gauge(
            "modelgate_monitor_leader", "1 on the replica that runs the monitor loop", registry=r
        )
        self.webhooks = Counter(
            "modelgate_retrain_webhooks_total", "Retraining webhook calls", ["result"], registry=r
        )

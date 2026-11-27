"""Runtime settings, read from environment variables with the MODELGATE_ prefix."""

from __future__ import annotations

import os
from dataclasses import dataclass

_STRING_TUPLES = {"trusted_types", "llm_allowed_hosts"}


@dataclass(frozen=True)
class Settings:
    # Storage. Model artifacts live in the database, so the service needs no disk of its own.
    database_url: str = "sqlite:///./modelgate.db"
    auto_migrate: bool = True
    max_artifact_mb: int = 50
    max_json_mb: float = 5.0
    log_retention_days: int = 30
    # Set to false to stop storing request inputs (drift monitoring then has nothing to read).
    log_inputs: bool = True

    # Optional Redis for state shared between replicas: rate limits, cache invalidation, monitor lease.
    # redis://:password@host:6379/0, or rediss:// for TLS.
    redis_url: str | None = None

    # Authentication. On by default: the server refuses to start with auth on and no key.
    auth_enabled: bool = True
    # Bootstrap admin key, at least 16 characters. Use it to create per-service keys.
    admin_key: str | None = None
    key_cache_ttl_s: float = 10.0
    # Per-key request budget on predict, generate and feedback. 0 turns limiting off.
    rate_limit_rps: float = 50.0
    rate_limit_burst: int = 100
    metrics_public: bool = False
    docs_enabled: bool = True

    # Model artifacts
    # Pickle and joblib files run code when loaded. Off unless you set this.
    allow_pickle: bool = False
    # skops types accepted beyond the library's own safe list. Tree is bounds-checked after load.
    trusted_types: tuple[str, ...] = ("sklearn.tree._tree.Tree",)
    # When set, every artifact is signed with HMAC-SHA256 and the signature is verified on load.
    signing_key: str | None = None
    # Hosts an LLM version may call. Empty means any public host. Private addresses are always refused
    # unless listed here.
    llm_allowed_hosts: tuple[str, ...] = ()

    # Threads ONNX Runtime uses inside one model call. Parallelism across calls comes from
    # max_concurrent_batches, so 1 is right unless single calls are large.
    onnx_threads: int = 1

    # Dynamic batching
    max_batch_size: int = 64
    max_batch_wait_ms: float = 5.0
    max_concurrent_batches: int = 2

    # Guest keys for public demos. Off by default. When on, anyone can ask for a short-lived key that
    # is limited to one model name of its own, a low request rate and a few versions.
    guest_keys_enabled: bool = False
    guest_key_minutes: int = 60
    guest_keys_per_hour: int = 30
    guest_keys_per_ip_per_hour: int = 3
    guest_max_versions: int = 5
    guest_rate_limit_rps: float = 5.0

    # Retraining webhook. Called when live accuracy drops or inputs drift, at most once per model
    # per cooldown. The secret signs each call (X-Modelgate-Signature).
    retrain_webhook_url: str | None = None
    retrain_webhook_secret: str | None = None
    retrain_webhook_cooldown_s: float = 3600.0

    # A/B tests: outcomes each arm needs before a verdict is given.
    ab_min_outcomes: int = 30

    # Shadow deployments: mirrored requests waiting at once before new ones are dropped.
    shadow_max_pending: int = 500

    # Background monitor. 0 turns the loop off (cycles can still be triggered through the API).
    monitor_interval_s: float = 30.0
    performance_window: int = 2000
    min_labelled: int = 30
    accuracy_drop_alert: float = 0.05
    drift_window: int = 1000
    # PSI over ten bins is noisy on small samples, so drift is not judged on fewer rows than this
    drift_min_rows: int = 200
    psi_warn: float = 0.10
    psi_alert: float = 0.25

    # Evaluation gate applied before a version can take traffic
    gate_min_score: float = 0.70
    gate_max_generalisation_gap: float = 0.15
    gate_max_fairness_gap: float = 0.20

    # Canary analysis
    auto_rollout: bool = True
    canary_steps: tuple[float, ...] = (0.10, 0.25, 0.50)
    canary_min_requests: int = 200
    canary_max_error_rate_delta: float = 0.02
    canary_max_latency_ratio: float = 2.0
    canary_max_score_drop: float = 0.03
    canary_max_flagged_delta: float = 0.10

    # Hallucination checks for LLM models
    support_threshold: float = 0.60
    groundedness_threshold: float = 0.70
    consistency_threshold: float = 0.50
    flagged_rate_alert: float = 0.20
    # Folder with model.onnx, tokenizer.json and config.json for the NLI check (judge: "nli").
    nli_model_dir: str | None = None
    nli_entailment_threshold: float = 0.5
    nli_contradiction_threshold: float = 0.5

    # Logging
    log_json: bool = False


def _env(name: str) -> str | None:
    return os.getenv(f"MODELGATE_{name.upper()}")


def load_settings() -> Settings:
    """Build Settings from the environment. Unset variables keep their defaults."""
    defaults = Settings()
    values: dict = {}
    for field_name, default in defaults.__dict__.items():
        raw = _env(field_name)
        if raw is None or raw == "":
            continue
        annotation = Settings.__dataclass_fields__[field_name].type
        if isinstance(default, bool):
            values[field_name] = raw.strip().lower() in {"1", "true", "yes", "on"}
        elif isinstance(default, int):
            values[field_name] = int(raw)
        elif isinstance(default, float):
            values[field_name] = float(raw)
        elif field_name in _STRING_TUPLES:
            values[field_name] = tuple(x.strip() for x in raw.split(",") if x.strip())
        elif isinstance(default, tuple):
            values[field_name] = tuple(float(x) for x in raw.split(",") if x.strip())
        elif "str" in str(annotation):
            values[field_name] = raw
    return Settings(**values)

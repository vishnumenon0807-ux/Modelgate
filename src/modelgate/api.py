"""HTTP API. `create_app` wires storage, security, registry, batching, logging and the monitor together."""

import asyncio
import hashlib
import io
import json
import logging
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import sessionmaker

from . import __version__
from .config import Settings, load_settings
from .db import ApiKey, Base, Event, ModelVersion, PredictionLog, make_engine, migrate, utcnow
from .explain import sampled_shapley
from .llm import build_prompt
from .logwriter import LogWriter
from .metrics import Metrics
from .monitor import Monitor, outputs_match
from .monitoring.groundedness import consistency_score, judge_groundedness, score_groundedness
from .nli import NliChecker
from .registry import GateFailed, NotFound, Registry, RegistryError, RoutingTable
from .samples import build_iris
from .schemas import (
    ExplainRequest,
    FeedbackRequest,
    GenerateRequest,
    KeyCreateRequest,
    LLMVersionRequest,
    NoteRequest,
    PredictRequest,
    PromoteRequest,
)
from .security import (
    ANONYMOUS,
    ROLES,
    Authenticator,
    Principal,
    RateLimiter,
    SecurityMiddleware,
    generate_key,
    is_miss,
    page_csp,
)
from .shared import SharedState

log = logging.getLogger(__name__)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
DASHBOARD = Path(__file__).with_name("dashboard.html")
CONSOLE = Path(__file__).with_name("console.html")
SYSTEM = "_system"


def _version_dict(row: ModelVersion, full: bool = False) -> dict[str, Any]:
    data = {
        "name": row.name,
        "version": row.version,
        "kind": row.kind,
        "task": row.task,
        "stage": row.stage,
        "traffic_weight": row.traffic_weight,
        "artifact_format": row.artifact_format,
        "sha256": row.sha256,
        "signed": row.signature is not None,
        "description": row.description,
        "note": row.description,
        "created_by": row.created_by,
        "created_at": row.created_at.isoformat() + "Z",
        "diagnosis": (row.eval_report or {}).get("diagnosis"),
        "gate_failures": (row.eval_report or {}).get("gate_failures"),
    }
    if full:
        data["feature_names"] = row.feature_names
        data["evaluation"] = row.eval_report
        data["config"] = {k: v for k, v in (row.config or {}).items() if not k.startswith("mock_")}
    return data


def _key_dict(row: ApiKey) -> dict[str, Any]:
    def stamp(value):
        return value.isoformat() + "Z" if value else None

    return {
        "id": row.id,
        "name": row.name,
        "role": row.role,
        "prefix": row.prefix,
        "models": row.models,
        "rate_limit_rps": row.rate_limit_rps,
        "created_by": row.created_by,
        "created_at": stamp(row.created_at),
        "expires_at": stamp(row.expires_at),
        "revoked_at": stamp(row.revoked_at),
        "last_used_at": stamp(row.last_used_at),
    }


def check_startup(settings: Settings, session_factory: sessionmaker) -> None:
    """Refuse to start in a state where the API would be open by accident or locked out."""
    if not settings.auth_enabled:
        log.warning(
            "authentication is OFF (MODELGATE_AUTH_ENABLED=false). Do not expose this server to a network"
        )
        return
    if settings.admin_key:
        if len(settings.admin_key) < 16:
            raise RuntimeError("MODELGATE_ADMIN_KEY must be at least 16 characters")
        return
    with session_factory() as session:
        active = session.execute(
            select(func.count()).select_from(ApiKey).where(ApiKey.revoked_at.is_(None))
        ).scalar()
    if not active:
        raise RuntimeError(
            "authentication is on but there is no way in: set MODELGATE_ADMIN_KEY to a random value of at "
            'least 16 characters (for example the output of `python -c "import secrets; '
            'print(secrets.token_urlsafe(32))"`), or set MODELGATE_AUTH_ENABLED=false for local experiments'
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    engine = make_engine(settings.database_url)
    if settings.auto_migrate:
        migrate(engine)
    else:
        Base.metadata.create_all(engine)
    session_factory = sessionmaker(engine, expire_on_commit=False)
    check_startup(settings, session_factory)
    metrics = Metrics()
    writer = LogWriter(session_factory, metrics)
    shared = SharedState(settings, metrics)
    registry = Registry(settings, session_factory, metrics, shared)
    monitor = Monitor(settings, session_factory, registry, metrics, writer)
    authenticator = Authenticator(settings, session_factory)
    shared.on("routes", registry.invalidate_routes)
    shared.on("keys", lambda _argument: authenticator.invalidate())
    limiter = RateLimiter(settings)
    dashboard_html = DASHBOARD.read_text(encoding="utf-8")
    console_html = CONSOLE.read_text(encoding="utf-8")
    nli: NliChecker | None = None
    if settings.nli_model_dir:
        try:
            nli = NliChecker(
                settings.nli_model_dir,
                settings.nli_entailment_threshold,
                settings.nli_contradiction_threshold,
                threads=settings.onnx_threads,
            )
            log.info("NLI model %s loaded", nli.name)
        except Exception as exc:  # a broken optional model must not stop the server
            log.error("NLI model could not be loaded from %s: %s", settings.nli_model_dir, exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        writer.start()
        await shared.start()
        task = None
        if settings.monitor_interval_s > 0:

            async def loop() -> None:
                while True:
                    await asyncio.sleep(settings.monitor_interval_s)
                    try:
                        # With Redis, every replica runs this loop and only the lease holder acts.
                        # The lease outlives two missed cycles, then another replica takes over.
                        if await run_in_threadpool(shared.hold_lease, settings.monitor_interval_s * 3):
                            await run_in_threadpool(monitor.run_cycle)
                    except Exception:
                        log.exception("monitor cycle failed")

            task = asyncio.create_task(loop())
        yield
        if task is not None:
            task.cancel()
        for pending in list(shadow_tasks):
            pending.cancel()
        await shared.aclose()
        await registry.aclose()
        writer.close()
        engine.dispose()

    docs = {} if settings.docs_enabled else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="modelgate", version=__version__, lifespan=lifespan, **docs)
    app.add_middleware(
        SecurityMiddleware,
        settings=settings,
        page_csp={"/": page_csp(dashboard_html), "/console": page_csp(console_html)},
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.monitor = monitor
    app.state.writer = writer
    app.state.session_factory = session_factory
    app.state.authenticator = authenticator
    app.state.shared = shared
    shadow_tasks: set[asyncio.Task] = set()

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Say what is wrong and where, without echoing the caller's input back (it may be large,
        # private, or not even valid JSON, such as NaN).
        errors = [
            {"loc": [str(part) for part in e.get("loc", ())], "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()[:20]
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    # ------------------------------------------------------------ dependencies
    # These are async on purpose. FastAPI runs sync dependencies in a thread pool, and a thread
    # hop on every predict call costs more than the model does when inference threads hold the GIL.

    def require(permission: str, scoped: bool = False, whole_server: bool = False):
        """Dependency: the caller must hold `permission`, and access to the model in the path if `scoped`.

        `whole_server` endpoints show or touch every model, so keys limited to certain models are refused.
        """

        async def dependency(request: Request) -> Principal:
            if not settings.auth_enabled:
                return ANONYMOUS
            key = request.headers.get("x-api-key")
            if not key:
                scheme, _, token = request.headers.get("authorization", "").partition(" ")
                key = token.strip() if scheme.lower() == "bearer" else None
            if not key or len(key) > 200:
                metrics.auth_failures.labels("missing").inc()
                raise HTTPException(
                    status_code=401,
                    detail="send your API key in the X-API-Key header",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            principal = authenticator.cached(key)
            if is_miss(principal):
                principal = await run_in_threadpool(authenticator.lookup, key)
            if principal is None:
                metrics.auth_failures.labels("invalid").inc()
                log.warning("rejected API key with prefix %s on %s", key[:6], request.url.path)
                raise HTTPException(
                    status_code=401,
                    detail="invalid, expired or revoked API key",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            if not principal.can(permission):
                metrics.auth_failures.labels("forbidden").inc()
                raise HTTPException(status_code=403, detail=f"role '{principal.role}' may not do this")
            if scoped and not principal.allows_model(request.path_params.get("name", "")):
                metrics.auth_failures.labels("forbidden").inc()
                raise HTTPException(status_code=403, detail="this key has no access to this model")
            if whole_server and principal.models is not None:
                metrics.auth_failures.labels("forbidden").inc()
                raise HTTPException(
                    status_code=403, detail="this key is limited to certain models and cannot do this"
                )
            return principal

        return dependency

    async def throttle(principal: Principal) -> None:
        rps, burst = limiter.params(principal)
        if rps <= 0:
            return
        if shared.available:
            try:
                wait = await shared.rate_limit(principal.id, rps, burst)
            except Exception:
                wait = limiter.check(principal)  # Redis is down: limit per replica until it is back
        else:
            wait = limiter.check(principal)
        if wait is not None:
            metrics.rate_limited.labels(principal.name).inc()
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(max(1, round(wait + 0.5)))},
            )

    async def model_name(name: str) -> str:
        if not NAME_RE.match(name):
            raise HTTPException(status_code=422, detail="model name must match ^[a-z0-9][a-z0-9_-]{0,62}$")
        return name

    def _fail(exc: RegistryError) -> HTTPException:
        if isinstance(exc, NotFound):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, GateFailed):
            return HTTPException(
                status_code=409, detail={"message": "evaluation gate failed", "failures": exc.failures}
            )
        return HTTPException(status_code=400, detail=str(exc))

    def _read_upload(upload: UploadFile, label: str) -> bytes:
        limit = settings.max_artifact_mb * 1024 * 1024
        data = upload.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(
                status_code=413, detail=f"{label} is larger than {settings.max_artifact_mb} MB"
            )
        return data

    def _read_csv(upload: UploadFile | None, label: str) -> pd.DataFrame | None:
        if upload is None:
            return None
        try:
            return pd.read_csv(io.BytesIO(_read_upload(upload, label)))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{label} is not a readable CSV: {exc}") from exc

    def _system_event(kind: str, actor: str, detail: dict[str, Any]) -> None:
        with session_factory() as session:
            session.add(Event(model_name=SYSTEM, type=kind, actor=actor, detail=detail))
            session.commit()

    # ------------------------------------------------------------ health, metrics, dashboard

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        try:
            with session_factory() as session:
                session.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail="database unavailable") from exc
        return {"status": "ready", "redis": shared.status()}

    @app.get(
        "/metrics",
        dependencies=[] if settings.metrics_public else [Depends(require("read", whole_server=True))],
    )
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        return dashboard_html

    @app.get("/console", response_class=HTMLResponse)
    async def console() -> str:
        """Web console: upload a model, read its report, put it live, test it. Every action it takes
        is an ordinary API call made with the key the visitor enters, so it grants nothing extra."""
        return console_html

    # ------------------------------------------------------------ API keys

    @app.post("/v1/admin/keys", status_code=201)
    def create_key(body: KeyCreateRequest, principal: Principal = Depends(require("keys"))) -> dict[str, Any]:
        """Create a key. The key is in this response and nowhere else, so store it now."""
        for model in body.models or []:
            if not NAME_RE.match(model):
                raise HTTPException(status_code=422, detail=f"'{model}' is not a valid model name")
        key, prefix, digest = generate_key()
        with session_factory() as session:
            row = ApiKey(
                name=body.name,
                prefix=prefix,
                key_hash=digest,
                role=body.role,
                models=sorted(set(body.models)) if body.models else None,
                rate_limit_rps=body.rate_limit_rps,
                created_by=principal.name,
                expires_at=utcnow() + timedelta(days=body.expires_in_days) if body.expires_in_days else None,
            )
            session.add(row)
            session.commit()
            result = _key_dict(row)
        _system_event(
            "key_created", principal.name, {"key_id": result["id"], "name": body.name, "role": body.role}
        )
        return {**result, "key": key}

    @app.get("/v1/admin/keys", dependencies=[Depends(require("keys"))])
    def list_keys() -> dict[str, Any]:
        with session_factory() as session:
            rows = session.execute(select(ApiKey).order_by(ApiKey.id)).scalars().all()
        return {"keys": [_key_dict(r) for r in rows], "roles": {k: sorted(v) for k, v in ROLES.items()}}

    # ------------------------------------------------------------ guest keys

    def _guest_slots(request: Request) -> tuple[str, str | None]:
        """Who is asking (a hash of their address, never the address itself) and why they may be refused."""
        address = request.client.host if request.client else "unknown"
        origin = "guest:" + hashlib.sha256(address.encode()).hexdigest()[:16]
        since = utcnow() - timedelta(hours=1)
        with session_factory() as session:
            recent = (
                select(func.count())
                .select_from(ApiKey)
                .where(ApiKey.role == "guest", ApiKey.created_at >= since)
            )
            total = session.execute(recent).scalar()
            mine = session.execute(recent.where(ApiKey.created_by == origin)).scalar()
        if mine >= settings.guest_keys_per_ip_per_hour:
            return origin, "You have had several guest keys in the last hour. Try again later."
        if total >= settings.guest_keys_per_hour:
            return origin, "Guest keys are all taken for this hour. Try again later."
        return origin, None

    @app.get("/v1/guest")
    async def guest_info() -> dict[str, Any]:
        return {"enabled": settings.guest_keys_enabled, "minutes": settings.guest_key_minutes}

    @app.post("/v1/guest", status_code=201)
    def create_guest_key(request: Request) -> dict[str, Any]:
        """Hand out a short-lived key for trying the server: one model name, a low rate, a few versions."""
        if not settings.guest_keys_enabled or not settings.auth_enabled:
            raise HTTPException(status_code=404, detail="guest keys are not enabled on this server")
        origin, refusal = _guest_slots(request)
        if refusal:
            raise HTTPException(status_code=429, detail=refusal, headers={"Retry-After": "600"})
        key, prefix, digest = generate_key()
        model = "guest-" + secrets.token_hex(4)
        expires = utcnow() + timedelta(minutes=settings.guest_key_minutes)
        with session_factory() as session:
            session.add(
                ApiKey(
                    name=model,
                    prefix=prefix,
                    key_hash=digest,
                    role="guest",
                    models=[model],
                    rate_limit_rps=settings.guest_rate_limit_rps,
                    created_by=origin,
                    expires_at=expires,
                )
            )
            session.commit()
        _system_event("guest_key_created", "guest", {"model": model})
        return {
            "key": key,
            "model": model,
            "minutes": settings.guest_key_minutes,
            "expires_at": expires.isoformat() + "Z",
        }

    def _guest_limit(principal: Principal, name: str) -> None:
        if principal.role != "guest":
            return
        with session_factory() as session:
            count = session.execute(
                select(func.count()).select_from(ModelVersion).where(ModelVersion.name == name)
            ).scalar()
        if count >= settings.guest_max_versions:
            raise HTTPException(
                status_code=403,
                detail=f"a guest key can keep {settings.guest_max_versions} versions. Delete one to upload another",
            )

    @app.delete("/v1/admin/keys/{key_id}")
    def revoke_key(key_id: int, principal: Principal = Depends(require("keys"))) -> dict[str, Any]:
        with session_factory() as session:
            row = session.get(ApiKey, key_id)
            if row is None:
                raise HTTPException(status_code=404, detail="no such key")
            if row.revoked_at is None:
                row.revoked_at = utcnow()
                session.commit()
            result = _key_dict(row)
        authenticator.invalidate()
        shared.publish("keys")
        _system_event("key_revoked", principal.name, {"key_id": key_id, "name": result["name"]})
        return result

    # ------------------------------------------------------------ registry

    @app.post("/v1/models/{name}/versions", status_code=201)
    def register_version(
        name: str = Depends(model_name),
        principal: Principal = Depends(require("deploy", scoped=True)),
        artifact: UploadFile = File(...),
        metadata: str = Form(...),
        train_data: UploadFile | None = File(default=None),
        eval_data: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        _guest_limit(principal, name)
        try:
            meta = json.loads(metadata)
            if not isinstance(meta, dict):
                raise ValueError("metadata must be a JSON object")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"metadata is not valid JSON: {exc}") from exc
        try:
            row = registry.register_sklearn(
                name,
                _read_upload(artifact, "artifact"),
                meta,
                _read_csv(train_data, "train_data"),
                _read_csv(eval_data, "eval_data"),
                actor=principal.name,
            )
        except RegistryError as exc:
            raise _fail(exc) from exc
        return _version_dict(row, full=True)

    @app.post("/v1/models/{name}/sample", status_code=201)
    def register_sample(
        name: str = Depends(model_name), principal: Principal = Depends(require("deploy", scoped=True))
    ) -> dict[str, Any]:
        """Register the built-in example model (iris flower species) under this name, with its report."""
        _guest_limit(principal, name)
        artifact, metadata, train, test, rows = build_iris()
        try:
            row = registry.register_sklearn(name, artifact, metadata, train, test, actor=principal.name)
        except RegistryError as exc:
            raise _fail(exc) from exc
        return {**_version_dict(row, full=True), "sample_rows": rows, "target": metadata["target"]}

    @app.post("/v1/models/{name}/llm-versions", status_code=201)
    def register_llm_version(
        body: LLMVersionRequest,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("deploy", scoped=True)),
    ) -> dict[str, Any]:
        if principal.role == "guest":
            raise HTTPException(status_code=403, detail="guest keys cannot register LLM versions")
        if body.judge == "nli" and nli is None:
            raise HTTPException(
                status_code=400,
                detail="judge 'nli' needs an NLI model: set MODELGATE_NLI_MODEL_DIR (see scripts/fetch_nli_model.py)",
            )
        try:
            row = registry.register_llm(name, body.model_dump(exclude_none=True), actor=principal.name)
        except RegistryError as exc:
            raise _fail(exc) from exc
        return _version_dict(row, full=True)

    @app.get("/v1/models")
    def list_models(principal: Principal = Depends(require("read"))) -> dict[str, Any]:
        with session_factory() as session:
            rows = (
                session.execute(select(ModelVersion).order_by(ModelVersion.name, ModelVersion.version))
                .scalars()
                .all()
            )
        models: dict[str, list] = {}
        for row in rows:
            if principal.allows_model(row.name):
                models.setdefault(row.name, []).append(_version_dict(row))
        return {"models": models}

    @app.get("/v1/models/{name}/versions/{version}", dependencies=[Depends(require("read", scoped=True))])
    def get_version(version: int, name: str = Depends(model_name)) -> dict[str, Any]:
        with session_factory() as session:
            try:
                return _version_dict(registry.get_version(session, name, version), full=True)
            except RegistryError as exc:
                raise _fail(exc) from exc

    @app.patch("/v1/models/{name}/versions/{version}")
    def set_note(
        version: int,
        body: NoteRequest,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("deploy", scoped=True)),
    ) -> dict[str, Any]:
        """Attach a note to a version, such as what it was trained on."""
        try:
            return _version_dict(registry.set_note(name, version, body.note, actor=principal.name))
        except RegistryError as exc:
            raise _fail(exc) from exc

    @app.delete("/v1/models/{name}/versions/{version}")
    def delete_version(
        version: int,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("deploy", scoped=True)),
    ) -> dict[str, Any]:
        """Delete a version that takes no traffic, with its artifact and prediction logs."""
        writer.flush()  # rows still in the queue for this version must land first, or they would outlive it
        try:
            registry.delete_version(name, version, actor=principal.name)
        except RegistryError as exc:
            raise _fail(exc) from exc
        return {"deleted": {"model": name, "version": version}}

    @app.delete("/v1/models/{name}")
    def delete_model(
        confirm: str = "",
        name: str = Depends(model_name),
        principal: Principal = Depends(require("deploy", scoped=True)),
    ) -> dict[str, Any]:
        """Delete a model with every version, live ones included. Pass ?confirm=<model name> to show you mean it."""
        if confirm != name:
            raise HTTPException(
                status_code=400, detail=f"to delete this model and all its versions, add ?confirm={name}"
            )
        writer.flush()
        try:
            removed = registry.delete_model(name, actor=principal.name)
        except RegistryError as exc:
            raise _fail(exc) from exc
        return {"deleted": {"model": name, "versions": removed}}

    @app.post("/v1/models/{name}/versions/{version}/promote")
    def promote(
        version: int,
        body: PromoteRequest,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("deploy", scoped=True)),
    ) -> dict[str, Any]:
        try:
            weight = (
                body.weight if body.weight is not None else {"shadow": 1.0, "ab": 0.5}.get(body.stage, 0.10)
            )
            if body.stage != "staging":
                registry.get_loaded(name, version)  # verify and load the artifact before it can take traffic
            row = registry.promote(
                name, version, body.stage, weight=weight, force=body.force, actor=principal.name
            )
        except RegistryError as exc:
            raise _fail(exc) from exc
        return _version_dict(row)

    @app.post("/v1/models/{name}/rollback")
    def rollback(
        name: str = Depends(model_name), principal: Principal = Depends(require("deploy", scoped=True))
    ) -> dict[str, Any]:
        try:
            return registry.rollback(name, reasons=["manual rollback"], actor=principal.name)
        except RegistryError as exc:
            raise _fail(exc) from exc

    @app.get("/v1/models/{name}/events", dependencies=[Depends(require("read", scoped=True))])
    def events(name: str = Depends(model_name), limit: int = 50) -> dict[str, Any]:
        with session_factory() as session:
            rows = (
                session.execute(
                    select(Event)
                    .where(Event.model_name == name)
                    .order_by(Event.id.desc())
                    .limit(min(max(limit, 1), 500))
                )
                .scalars()
                .all()
            )
        return {
            "events": [
                {
                    "time": e.created_at.isoformat() + "Z",
                    "version": e.version,
                    "type": e.type,
                    "actor": e.actor,
                    "detail": e.detail,
                }
                for e in rows
            ]
        }

    # ------------------------------------------------------------ serving

    def _route(name: str, kind: str) -> RoutingTable:
        table = registry.routing_table(name)
        if table is None or table.production is None:
            raise HTTPException(status_code=404, detail=f"model '{name}' has no production version")
        if table.kind != kind:
            endpoint = "generate" if table.kind == "llm" else "predict"
            raise HTTPException(status_code=400, detail=f"model '{name}' is served through /{endpoint}")
        return table

    def _rows(instances: list, feature_names: list[str]) -> list[list[float]]:
        rows = []
        for i, instance in enumerate(instances):
            if isinstance(instance, dict):
                missing = [f for f in feature_names if f not in instance]
                if missing:
                    raise HTTPException(
                        status_code=422, detail=f"instance {i} is missing features: {missing}"
                    )
                rows.append([float(instance[f]) for f in feature_names])
            else:
                if len(instance) != len(feature_names):
                    raise HTTPException(
                        status_code=422,
                        detail=f"instance {i} has {len(instance)} values, the model takes {len(feature_names)}",
                    )
                rows.append([float(v) for v in instance])
        return rows

    def _log(
        name: str,
        version: int,
        inputs: Any,
        output: Any,
        latency_ms: float,
        status: str = "ok",
        groundedness: float | None = None,
        flagged: bool = False,
        shadow_of: str | None = None,
        agreement: bool | None = None,
    ) -> str:
        request_id = str(uuid.uuid4())
        writer.put(
            {
                "request_id": request_id,
                "model_name": name,
                "version": version,
                "inputs": inputs if settings.log_inputs else None,
                "output": output,
                "status": status,
                "latency_ms": latency_ms,
                "label": None,
                "labelled_at": None,
                "groundedness": groundedness,
                "flagged": flagged,
                "shadow_of": shadow_of,
                "agreement": agreement,
                "created_at": utcnow(),
            }
        )
        return request_id

    async def _mirror(name: str, version: int, rows: list, primary: list, primary_ids: list[str]) -> None:
        """Run a copy of a production request through the shadow version. Nothing here reaches the caller."""
        labels = (name, str(version))
        started = time.perf_counter()
        try:
            loaded = registry.peek(name, version) or await run_in_threadpool(
                registry.get_loaded, name, version
            )
            predictions, _ = await loaded.batcher.submit(rows)
        except Exception:
            log.warning("shadow inference failed for %s v%s", name, version, exc_info=True)
            metrics.shadow.labels(*labels, "error").inc(len(rows))
            latency_ms = (time.perf_counter() - started) * 1000
            for row, request_id in zip(rows, primary_ids):
                _log(name, version, row, None, latency_ms, status="error", shadow_of=request_id)
            return
        latency_ms = (time.perf_counter() - started) * 1000
        metrics.shadow.labels(*labels, "ok").inc(len(rows))
        for row, prediction, reference, request_id in zip(rows, predictions, primary, primary_ids):
            _log(
                name,
                version,
                row,
                prediction,
                latency_ms,
                shadow_of=request_id,
                agreement=outputs_match(prediction, reference),
            )

    def _schedule_mirror(name: str, version: int, rows: list, primary: list, primary_ids: list[str]) -> None:
        if len(shadow_tasks) >= settings.shadow_max_pending:  # the shadow is too slow, production comes first
            metrics.shadow.labels(name, str(version), "dropped").inc(len(rows))
            return
        task = asyncio.create_task(_mirror(name, version, rows, primary, primary_ids))
        shadow_tasks.add(task)
        task.add_done_callback(shadow_tasks.discard)

    @app.post("/v1/models/{name}/predict")
    async def predict(
        body: PredictRequest,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("predict", scoped=True)),
    ) -> dict[str, Any]:
        await throttle(principal)
        table = _route(name, "tabular")
        version = table.choose(body.routing_key)
        loaded = registry.peek(name, version)
        if loaded is None:
            try:
                loaded = await run_in_threadpool(registry.get_loaded, name, version)
            except RegistryError as exc:
                log.error("could not load %s v%s: %s", name, version, exc)
                raise HTTPException(status_code=503, detail="model version could not be loaded") from exc
        rows = _rows(body.instances, loaded.feature_names)
        labels = (name, str(version))
        started = time.perf_counter()
        try:
            predictions, confidences = await loaded.batcher.submit(rows)
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            log.exception("inference failed for %s v%s", name, version)
            metrics.requests.labels(*labels, "error").inc(len(rows))
            for row in rows:
                _log(name, version, row, None, latency_ms, status="error")
            raise HTTPException(status_code=500, detail="inference failed") from exc
        elapsed = time.perf_counter() - started
        metrics.requests.labels(*labels, "ok").inc(len(rows))
        metrics.latency.labels(*labels).observe(elapsed)
        request_ids = [_log(name, version, row, pred, elapsed * 1000) for row, pred in zip(rows, predictions)]
        if version == table.production:
            shadow_version = table.mirror(body.routing_key)
            if shadow_version is not None:
                _schedule_mirror(name, shadow_version, rows, predictions, request_ids)
        return {
            "model": name,
            "version": version,
            "predictions": predictions,
            "confidences": confidences,
            "request_ids": request_ids,
        }

    @app.post("/v1/models/{name}/explain")
    async def explain(
        body: ExplainRequest,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("predict", scoped=True)),
    ) -> dict[str, Any]:
        """Which inputs pushed this prediction, and by how much. See explain.py for the method."""
        await throttle(principal)
        version = _route(name, "tabular").production
        loaded = registry.peek(name, version) or await run_in_threadpool(registry.get_loaded, name, version)
        if loaded.baseline is None:
            raise HTTPException(
                status_code=400,
                detail="explanations compare a row with the training average, so the model must be registered with train_data",
            )
        if loaded.scorer is None:
            raise HTTPException(
                status_code=400, detail="this model does not expose scores, so it cannot be explained"
            )
        if len(loaded.feature_names) > 100:
            raise HTTPException(
                status_code=400, detail="explanations are limited to models with at most 100 features"
            )
        row = np.asarray(_rows([body.instance], loaded.feature_names)[0], dtype=float)
        baseline = np.asarray(loaded.baseline, dtype=float)

        def work() -> dict[str, Any]:
            own = loaded.scorer(row.reshape(1, -1))
            if own is None:
                raise ValueError("no scores")
            column = int(np.argmax(own[0])) if own.ndim == 2 else None

            def score(matrix: np.ndarray) -> np.ndarray:
                scores = loaded.scorer(matrix)
                return scores[:, column] if column is not None else scores

            contributions, base_value, value = sampled_shapley(score, row, baseline, body.permutations)
            return {"contributions": contributions, "base": base_value, "value": value}

        try:
            result = await run_in_threadpool(work)
            predictions, confidences = await loaded.batcher.submit([row.tolist()])
        except Exception as exc:
            log.exception("explanation failed for %s v%s", name, version)
            raise HTTPException(status_code=500, detail="the explanation could not be computed") from exc
        items = [
            {
                "feature": f,
                "value": float(row[i]),
                "average": round(float(baseline[i]), 6),
                "contribution": round(float(c), 6),
            }
            for i, (f, c) in enumerate(zip(loaded.feature_names, result["contributions"]))
        ]
        items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return {
            "model": name,
            "version": version,
            "prediction": predictions[0],
            "confidence": confidences[0] if confidences else None,
            "explains": "probability of the predicted class"
            if loaded.task == "classification"
            else "predicted value",
            "score": round(result["value"], 6),
            "average_score": round(result["base"], 6),
            "contributions": items,
            "method": f"Shapley values by permutation sampling ({body.permutations * 2} orderings) against the training average",
        }

    @app.post("/v1/models/{name}/generate")
    async def generate(
        body: GenerateRequest,
        name: str = Depends(model_name),
        principal: Principal = Depends(require("predict", scoped=True)),
    ) -> dict[str, Any]:
        await throttle(principal)
        version = _route(name, "llm").choose(body.routing_key)
        loaded = registry.peek(name, version) or await run_in_threadpool(registry.get_loaded, name, version)
        labels = (name, str(version))
        prompt = build_prompt(body.prompt, body.context)
        temperature = float(loaded.config.get("temperature", 0.0))
        inputs = {"prompt": body.prompt, "context": body.context}
        started = time.perf_counter()
        try:
            output = await loaded.provider.generate(prompt, temperature=temperature)
        except Exception as exc:
            log.exception("provider call failed for %s v%s", name, version)
            metrics.requests.labels(*labels, "error").inc()
            _log(name, version, inputs, None, (time.perf_counter() - started) * 1000, status="error")
            raise HTTPException(status_code=502, detail="the model provider failed") from exc

        check: dict[str, Any] | None = None
        flagged = False
        if body.context:
            judge = loaded.config.get("judge")
            if judge == "llm":
                try:
                    check = await judge_groundedness(loaded.provider, output, body.context)
                except Exception:
                    log.warning("LLM judge failed, falling back to the lexical check", exc_info=True)
            elif judge == "nli" and nli is not None:
                try:
                    check = await run_in_threadpool(nli.check, output, body.context)
                except Exception:
                    log.warning("NLI check failed, falling back to the lexical check", exc_info=True)
            if check is None:
                check = score_groundedness(output, body.context, settings.support_threshold)
            flagged = check["score"] < settings.groundedness_threshold
        elif body.consistency_samples >= 2:
            try:
                extra = await asyncio.gather(
                    *(
                        loaded.provider.generate(prompt, temperature=0.8)
                        for _ in range(body.consistency_samples - 1)
                    )
                )
                score = consistency_score([output, *extra])
                check = {"method": "self_consistency", "score": score, "samples": body.consistency_samples}
                flagged = score < settings.consistency_threshold
            except Exception:
                log.warning("self-consistency sampling failed", exc_info=True)

        elapsed = time.perf_counter() - started
        score = check["score"] if check else None
        metrics.requests.labels(*labels, "ok").inc()
        metrics.latency.labels(*labels).observe(elapsed)
        if score is not None:
            metrics.groundedness.labels(*labels).observe(score)
        if flagged:
            metrics.flagged.labels(*labels).inc()
        request_id = _log(name, version, inputs, output, elapsed * 1000, groundedness=score, flagged=flagged)
        return {
            "model": name,
            "version": version,
            "output": output,
            "hallucination_check": check,
            "flagged": flagged,
            "request_id": request_id,
        }

    @app.post("/v1/feedback")
    async def feedback(
        body: FeedbackRequest, principal: Principal = Depends(require("feedback"))
    ) -> dict[str, Any]:
        """Attach true labels to earlier predictions. This is what makes live accuracy measurable."""
        await throttle(principal)
        return await run_in_threadpool(_store_feedback, body, principal)

    def _store_feedback(body: FeedbackRequest, principal: Principal) -> dict[str, Any]:
        writer.flush()
        now = utcnow()
        updated, unknown = 0, []
        with session_factory() as session:
            for item in body.items:
                statement = update(PredictionLog).where(PredictionLog.request_id == item.request_id)
                if principal.models is not None:
                    statement = statement.where(PredictionLog.model_name.in_(principal.models))
                values: dict[str, Any] = {}
                if item.label is not None:
                    values.update(label=item.label, labelled_at=now)
                if item.reward is not None:
                    values["reward"] = item.reward
                result = session.execute(statement.values(**values))
                if result.rowcount:
                    updated += 1
                else:
                    unknown.append(item.request_id)
            session.commit()
        return {"updated": updated, "unknown_request_ids": unknown[:100]}

    # ------------------------------------------------------------ monitoring

    @app.get("/v1/models/{name}/monitoring", dependencies=[Depends(require("read", scoped=True))])
    def monitoring(name: str = Depends(model_name)) -> dict[str, Any]:
        report = monitor.model_report(name)
        if not report["versions"]:
            raise HTTPException(status_code=404, detail=f"model '{name}' has no live version")
        return report

    @app.get("/v1/models/{name}/experiment", dependencies=[Depends(require("read", scoped=True))])
    def experiment(name: str = Depends(model_name)) -> dict[str, Any]:
        """The running A/B test for this model: both arms and whether the difference is significant."""
        report = monitor.model_report(name).get("experiment")
        if report is None:
            raise HTTPException(status_code=404, detail=f"model '{name}' has no A/B test running")
        return report

    @app.get("/v1/models/{name}/history", dependencies=[Depends(require("read", scoped=True))])
    def history(name: str = Depends(model_name), hours: float = 24, buckets: int = 48) -> dict[str, Any]:
        """Requests, errors, latency and live accuracy per version over time, for charts."""
        return monitor.history(name, min(max(hours, 0.05), 24 * 30), min(max(buckets, 4), 200))

    @app.post("/v1/admin/monitor/run", dependencies=[Depends(require("deploy", whole_server=True))])
    def run_monitor() -> dict[str, Any]:
        """Run one monitoring cycle now, including automatic canary actions."""
        return monitor.run_cycle()

    @app.get("/v1/overview")
    def overview(principal: Principal = Depends(require("read"))) -> dict[str, Any]:
        with session_factory() as session:
            names = (
                session.execute(select(ModelVersion.name).distinct().order_by(ModelVersion.name))
                .scalars()
                .all()
            )
            recent = session.execute(select(Event).order_by(Event.id.desc()).limit(50)).scalars().all()
        visible = [n for n in names if principal.allows_model(n)]
        return {
            "models": [monitor.model_report(n) for n in visible],
            "events": [
                {
                    "time": e.created_at.isoformat() + "Z",
                    "model": e.model_name,
                    "version": e.version,
                    "type": e.type,
                    "actor": e.actor,
                    "detail": e.detail,
                }
                for e in recent
                if e.model_name in visible or (e.model_name == SYSTEM and principal.can("keys"))
            ][:25],
        }

    return app

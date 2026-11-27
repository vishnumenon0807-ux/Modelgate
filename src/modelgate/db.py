"""Database tables and migrations. SQLite by default, PostgreSQL through MODELGATE_DATABASE_URL."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    LargeBinary,
    String,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

MIGRATIONS = Path(__file__).with_name("migrations")


def utcnow() -> datetime:
    """Naive UTC timestamp. Stored naive so SQLite and PostgreSQL behave the same."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int]
    kind: Mapped[str] = mapped_column(String(16))  # tabular | llm
    task: Mapped[str] = mapped_column(String(16))  # classification | regression | generation
    stage: Mapped[str] = mapped_column(
        String(16), default="staging"
    )  # staging | shadow | canary | ab | production | archived
    traffic_weight: Mapped[float] = mapped_column(default=0.0)
    artifact_format: Mapped[str | None] = mapped_column(String(8), default=None)  # skops | pickle
    sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    signature: Mapped[str | None] = mapped_column(String(64), default=None)
    feature_names: Mapped[list[str]] = mapped_column(JSON, default=list)
    reference_stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    eval_report: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    description: Mapped[str] = mapped_column(String(500), default="")
    created_by: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    stage_changed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)


class Artifact(Base):
    """Model bytes. Kept in the database so any replica on any host can load any version."""

    __tablename__ = "artifacts"

    version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), primary_key=True
    )
    data: Mapped[bytes] = mapped_column(LargeBinary)


class PredictionLog(Base):
    """One row per served instance. Labels are attached later through the feedback endpoint."""

    __tablename__ = "prediction_logs"
    __table_args__ = (
        Index("ix_logs_model_version_time", "model_name", "version", "created_at"),
        Index("ix_logs_created_at", "created_at"),
        Index("ix_logs_shadow_of", "shadow_of"),
    )

    request_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64))
    version: Mapped[int]
    inputs: Mapped[Any] = mapped_column(JSON(none_as_null=True), default=None, nullable=True)
    output: Mapped[Any] = mapped_column(JSON(none_as_null=True), default=None, nullable=True)
    status: Mapped[str] = mapped_column(String(8), default="ok")  # ok | error
    latency_ms: Mapped[float] = mapped_column(default=0.0)
    label: Mapped[Any] = mapped_column(JSON(none_as_null=True), default=None, nullable=True)
    labelled_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    groundedness: Mapped[float | None] = mapped_column(default=None)
    flagged: Mapped[bool] = mapped_column(default=False)
    # Shadow rows: the request_id of the production prediction this one mirrors, and whether
    # the shadow version gave the same answer.
    # Outcome reported by the caller for A/B tests: 1 or 0 for a conversion, or any number such as revenue.
    reward: Mapped[float | None] = mapped_column(default=None)
    shadow_of: Mapped[str | None] = mapped_column(String(36), default=None)
    agreement: Mapped[bool | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Event(Base):
    """Audit trail: registrations, stage changes, rollbacks, key changes and monitoring alerts."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int | None] = mapped_column(default=None)
    type: Mapped[str] = mapped_column(String(40))
    actor: Mapped[str] = mapped_column(String(64), default="api")
    detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ApiKey(Base):
    """An API key. Only the SHA-256 of the key is stored, the key itself is shown once at creation."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    prefix: Mapped[str] = mapped_column(String(12))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    role: Mapped[str] = mapped_column(String(16))
    models: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None, nullable=True)
    rate_limit_rps: Mapped[float | None] = mapped_column(default=None)
    created_by: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)


def normalise_url(url: str) -> str:
    """Hosting providers hand out postgres:// or postgresql:// URLs. Point them at the psycopg 3 driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


def make_engine(url: str) -> Engine:
    url = normalise_url(url)
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return engine
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10, pool_recycle=1800)


def migrate(engine: Engine) -> None:
    """Bring the schema to the latest revision. Safe to call from several replicas at once."""
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            # One replica migrates, the others wait here and then find nothing to do.
            connection.execute(text("SELECT pg_advisory_xact_lock(7274001)"))
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

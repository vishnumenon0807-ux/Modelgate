"""Authentication, authorisation, rate limiting, artifact integrity and HTTP hardening."""

from __future__ import annotations

import hashlib
import hmac
import io
import ipaddress
import re
import secrets
import socket
import time
import uuid
import zipfile
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

from .config import Settings
from .db import ApiKey, utcnow

# ---------------------------------------------------------------- roles

# What each role may do. Keys get one role, and can be narrowed to a list of model names.
#   deploy    register versions, promote, roll back, run the monitor
#   read      list models, read evaluations, monitoring and events
#   predict   call predict and generate
#   feedback  attach true labels (kept apart from predict: whoever can post labels can
#             make a healthy model look bad and trigger a rollback)
#   keys      create and revoke API keys
ROLES: dict[str, frozenset[str]] = {
    "admin": frozenset({"keys", "deploy", "read", "predict", "feedback"}),
    "deployer": frozenset({"deploy", "read", "predict"}),
    "client": frozenset({"predict"}),
    "labeler": frozenset({"feedback"}),
    "viewer": frozenset({"read"}),
    # issued by POST /v1/guest when guest keys are on: everything a demo visitor needs, on one model only
    "guest": frozenset({"deploy", "read", "predict", "feedback"}),
}


@dataclass(frozen=True)
class Principal:
    id: str
    name: str
    role: str
    models: frozenset[str] | None = None
    rate_limit_rps: float | None = None

    def can(self, permission: str) -> bool:
        return permission in ROLES.get(self.role, frozenset())

    def allows_model(self, model: str) -> bool:
        return self.models is None or model in self.models


ANONYMOUS = Principal(id="anonymous", name="anonymous", role="admin")
BOOTSTRAP = Principal(id="bootstrap", name="bootstrap-admin", role="admin")
_MISS = object()


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def generate_key() -> tuple[str, str, str]:
    """Return (key, display prefix, hash). 256 bits of randomness, so a plain SHA-256 is enough."""
    key = "mg_" + secrets.token_urlsafe(32)
    return key, key[:10], hash_key(key)


class Authenticator:
    """Resolves a presented key to a Principal, with a short cache so predict never waits on the database."""

    def __init__(self, settings: Settings, session_factory: sessionmaker) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._bootstrap_hash = hash_key(settings.admin_key) if settings.admin_key else None
        self._cache: dict[str, tuple[float, Principal | None]] = {}

    def cached(self, key: str) -> Any:
        """Principal, None (known bad key) or the _MISS marker when the database must be asked."""
        entry = self._cache.get(hash_key(key))
        if entry is None or entry[0] < time.monotonic():
            return _MISS
        return entry[1]

    def lookup(self, key: str) -> Principal | None:
        digest = hash_key(key)
        principal: Principal | None = None
        if self._bootstrap_hash is not None and hmac.compare_digest(digest, self._bootstrap_hash):
            principal = BOOTSTRAP
        else:
            now = utcnow()
            with self._session_factory() as session:
                row = session.execute(select(ApiKey).where(ApiKey.key_hash == digest)).scalar_one_or_none()
                if (
                    row is not None
                    and row.revoked_at is None
                    and (row.expires_at is None or row.expires_at > now)
                ):
                    principal = Principal(
                        id=f"key-{row.id}",
                        name=row.name,
                        role=row.role,
                        models=frozenset(row.models) if row.models else None,
                        rate_limit_rps=row.rate_limit_rps,
                    )
                    session.execute(update(ApiKey).where(ApiKey.id == row.id).values(last_used_at=now))
                    session.commit()
        if len(self._cache) > 10_000:  # a flood of random keys must not grow memory without bound
            self._cache.clear()
        self._cache[digest] = (time.monotonic() + self._settings.key_cache_ttl_s, principal)
        return principal

    def invalidate(self) -> None:
        self._cache.clear()


def is_miss(value: Any) -> bool:
    return value is _MISS


class RateLimiter:
    """Token bucket per key, in this process. Used alone without Redis, and as the fallback when Redis is down.

    Without Redis the effective limit is this times the replica count.
    """

    def __init__(self, settings: Settings) -> None:
        self._rps = settings.rate_limit_rps
        self._burst = max(1, settings.rate_limit_burst)
        self._buckets: dict[str, list[float]] = {}

    def params(self, principal: Principal) -> tuple[float, float]:
        """(requests per second, burst) for this key. A rate of 0 means unlimited."""
        rps = principal.rate_limit_rps if principal.rate_limit_rps is not None else self._rps
        return rps, max(self._burst, rps)

    def check(self, principal: Principal, cost: float = 1.0) -> float | None:
        """None when allowed, otherwise the number of seconds to wait."""
        rps, burst = self.params(principal)
        if rps <= 0:
            return None
        now = time.monotonic()
        bucket = self._buckets.get(principal.id)
        if bucket is None:
            if len(self._buckets) > 50_000:
                self._buckets.clear()
            bucket = self._buckets[principal.id] = [float(burst), now]
        tokens = min(burst, bucket[0] + (now - bucket[1]) * rps)
        bucket[1] = now
        if tokens >= cost:
            bucket[0] = tokens - cost
            return None
        bucket[0] = tokens
        return (cost - tokens) / rps


# ---------------------------------------------------------------- artifacts


class ArtifactRejected(Exception):
    pass


def sign(signing_key: str, data: bytes) -> str:
    return hmac.new(signing_key.encode(), data, hashlib.sha256).hexdigest()


def verify_artifact(data: bytes, sha256: str | None, signature: str | None, signing_key: str | None) -> None:
    """Refuse bytes that differ from what was registered."""
    if sha256 is None or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), sha256):
        raise ArtifactRejected("artifact checksum does not match the registry")
    if signing_key:
        if signature is None:
            raise ArtifactRejected("artifact was registered without a signature, register it again")
        if not hmac.compare_digest(sign(signing_key, data), signature):
            raise ArtifactRejected("artifact signature is invalid")
    elif signature is not None:
        raise ArtifactRejected("artifact is signed but MODELGATE_SIGNING_KEY is not set, cannot verify it")


def detect_format(data: bytes) -> str:
    """skops files are zip archives, pickles start with the PROTO opcode, anything else is tried as ONNX."""
    if data[:2] == b"PK":
        return "skops"
    if data[:1] == b"\x80":
        return "pickle"
    return "onnx"


def load_estimator(data: bytes, settings: Settings, meta: dict[str, Any] | None = None) -> Any:
    """Turn artifact bytes into an estimator without running code from the file.

    ONNX files are operator graphs and are handed to ONNX Runtime after static checks, see
    onnx_backend.inspect_model. `meta` carries what an ONNX model cannot say about itself
    (n_features, task, classes).

    skops files are a zip of JSON and arrays. Loading rebuilds objects only from types on an
    allowlist, so a file cannot name an arbitrary callable the way a pickle can. Pickle and
    joblib files are refused unless MODELGATE_ALLOW_PICKLE is set.
    """
    kind = detect_format(data)
    if kind == "onnx":
        from .onnx_backend import OnnxEstimator, OnnxRejected

        meta = meta or {}
        try:
            return OnnxEstimator(
                data,
                n_features=int(meta.get("n_features", 0)),
                task=meta.get("task"),
                classes=meta.get("classes"),
                threads=settings.onnx_threads,
            )
        except OnnxRejected as exc:
            raise ArtifactRejected(str(exc)) from exc
    if kind == "pickle":
        if not settings.allow_pickle:
            raise ArtifactRejected(
                "pickle and joblib artifacts are disabled because loading them runs code from the file. "
                "Save the model with skops.io.dump(model, 'model.skops'), or set MODELGATE_ALLOW_PICKLE=true "
                "if every uploader is fully trusted"
            )
        import joblib

        try:
            return joblib.load(io.BytesIO(data))
        except Exception as exc:
            raise ArtifactRejected(f"artifact could not be loaded with joblib: {exc}") from exc

    import skops.io as sio

    limit = settings.max_artifact_mb * 1024 * 1024 * 8
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > limit:
                raise ArtifactRejected("artifact expands to more than the allowed size")
        untrusted = sio.get_untrusted_types(data=data)
    except ArtifactRejected:
        raise
    except Exception as exc:
        raise ArtifactRejected(f"artifact is not a readable skops file: {exc}") from exc
    refused = sorted(t for t in untrusted if t not in settings.trusted_types)
    if refused:
        raise ArtifactRejected(
            f"artifact contains types that are not on the allowlist: {refused}. "
            "Add reviewed types to MODELGATE_TRUSTED_TYPES"
        )
    try:
        estimator = sio.loads(data, trusted=list(untrusted))
    except Exception as exc:
        raise ArtifactRejected(f"artifact could not be loaded with skops: {exc}") from exc
    validate_trees(estimator)
    return estimator


def validate_trees(estimator: Any) -> int:
    """Bounds-check every decision tree inside an estimator. Returns the number of trees checked.

    scikit-learn walks tree node arrays without bounds checks, so a crafted file with child or
    feature indices out of range could crash the process or read stray memory at predict time.
    Children must also come after their parent, which rules out cycles.
    """
    from sklearn.tree._tree import Tree

    seen: set[int] = set()
    count = 0

    def check(tree: Tree) -> None:
        n = tree.node_count
        left, right, feature = tree.children_left, tree.children_right, tree.feature
        index = np.arange(n)
        leaf = left == -1
        if n < 1 or len(left) != n or len(right) != n or len(feature) != n:
            raise ArtifactRejected("decision tree has inconsistent node arrays")
        if not np.array_equal(leaf, right == -1):
            raise ArtifactRejected("decision tree has a node with only one child")
        inner = ~leaf
        ok = (
            (left[inner] > index[inner]).all()
            and (left[inner] < n).all()
            and (right[inner] > index[inner]).all()
            and (right[inner] < n).all()
            and (feature[inner] >= 0).all()
            and (feature[inner] < tree.n_features).all()
        )
        if not ok:
            raise ArtifactRejected("decision tree has out-of-range node or feature indices")

    def walk(obj: Any, depth: int) -> None:
        nonlocal count
        if depth > 12 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, Tree):
            check(obj)
            count += 1
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item, depth + 1)
        elif isinstance(obj, dict):
            for item in obj.values():
                walk(item, depth + 1)
        elif isinstance(obj, np.ndarray):
            if obj.dtype == object:
                for item in obj.ravel():
                    walk(item, depth + 1)
        elif type(obj).__module__.startswith("sklearn") and hasattr(obj, "__dict__"):
            for item in vars(obj).values():
                walk(item, depth + 1)

    walk(estimator, 0)
    return count


# ---------------------------------------------------------------- outbound calls


def check_llm_url(base_url: str, allowed_hosts: tuple[str, ...]) -> None:
    """Stop an LLM version from being pointed at internal services (server-side request forgery)."""
    parts = urlsplit(base_url)
    host = parts.hostname
    if parts.scheme not in {"http", "https"} or not host:
        raise ValueError("base_url must be an http or https URL")
    if host in allowed_hosts:
        return
    if allowed_hosts:
        raise ValueError(f"host '{host}' is not in MODELGATE_LLM_ALLOWED_HOSTS")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except socket.gaierror as exc:
        raise ValueError(f"host '{host}' does not resolve") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(
                f"host '{host}' resolves to a private address. List it in MODELGATE_LLM_ALLOWED_HOSTS to allow it"
            )


# ---------------------------------------------------------------- HTTP middleware

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


class SecurityMiddleware:
    """Request size cap, request ids and security headers. Plain ASGI, so it adds almost nothing per request."""

    def __init__(self, app, settings: Settings, page_csp: dict[str, str]) -> None:
        self.app = app
        self._json_limit = int(settings.max_json_mb * 1024 * 1024)
        self._upload_limit = settings.max_artifact_mb * 1024 * 1024 * 4
        self._page_csp = {path: policy.encode() for path, policy in page_csp.items()}

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: str = scope["path"]
        headers = dict(scope["headers"])
        limit = self._upload_limit if path.endswith("/versions") else self._json_limit
        declared = headers.get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > limit):
            await self._reject(send, 413, b'{"detail":"request body too large"}')
            return

        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        https = scope.get("scheme") == "https" or headers.get(b"x-forwarded-proto") == b"https"
        received = 0
        rejected = False

        async def limited_receive():
            # Chunked uploads carry no Content-Length, so count the bytes as they arrive.
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request" and not rejected:
                received += len(message.get("body", b""))
                if received > limit:
                    rejected = True
                    await self._reject(send, 413, b'{"detail":"request body too large"}')
                    return {"type": "http.disconnect"}
            return message

        async def send_with_headers(message) -> None:
            if rejected:
                return
            if message["type"] == "http.response.start":
                extra = [
                    (b"x-request-id", request_id.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                ]
                if path in self._page_csp:
                    extra.append((b"content-security-policy", self._page_csp[path]))
                elif path.startswith("/v1/"):
                    extra.append((b"cache-control", b"no-store"))
                    extra.append((b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"))
                if https:
                    extra.append((b"strict-transport-security", b"max-age=31536000; includeSubDomains"))
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        try:
            await self.app(scope, limited_receive, send_with_headers)
        except Exception:
            if not rejected:  # the app only failed because we cut the upload off
                raise

    @staticmethod
    async def _reject(send, status: int, body: bytes) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def page_csp(html: str) -> str:
    """A strict policy for a built-in page: only its own inline script and style, by hash."""
    import base64

    def source(tag: str) -> str:
        match = re.search(rf"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
        digest = hashlib.sha256(match.group(1).encode()).digest() if match else b""
        return f"'sha256-{base64.b64encode(digest).decode()}'"

    return (
        f"default-src 'none'; script-src {source('script')}; style-src {source('style')}; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )

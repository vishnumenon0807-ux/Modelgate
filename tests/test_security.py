from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import replace
from datetime import timedelta

import joblib
import numpy as np
import pytest
import skops.io as sio
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import select, update

from modelgate.api import create_app
from modelgate.db import ApiKey, Artifact, Base, ModelVersion, PredictionLog, utcnow
from modelgate.security import ArtifactRejected, Principal, RateLimiter, check_llm_url, validate_trees

from .conftest import FEATURES, csv_bytes, dump

ADMIN = "test-admin-key-0123456789"
ROW = [0.1, -0.2, 0.3, 0.4, -0.5]


def auth(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


@pytest.fixture
def secure_settings(settings):
    return replace(settings, auth_enabled=True, admin_key=ADMIN, rate_limit_rps=0)


@pytest.fixture
def secure(secure_settings):
    with TestClient(create_app(secure_settings)) as client:
        yield client


def make_key(client, role: str, **extra) -> str:
    response = client.post(
        "/v1/admin/keys", json={"name": f"{role}-key", "role": role, **extra}, headers=auth(ADMIN)
    )
    assert response.status_code == 201, response.text
    return response.json()["key"]


def register(client, data, model_key="good", name="credit", key=ADMIN, artifact: bytes | None = None):
    files = {
        "artifact": ("model.skops", artifact or dump(data[model_key]), "application/octet-stream"),
        "train_data": ("train.csv", csv_bytes(data["train"]), "text/csv"),
        "eval_data": ("eval.csv", csv_bytes(data["eval"]), "text/csv"),
    }
    meta = {"feature_names": FEATURES, "target": "target", "bias_variance_rounds": 3}
    return client.post(
        f"/v1/models/{name}/versions", files=files, data={"metadata": json.dumps(meta)}, headers=auth(key)
    )


def deploy(client, data, name="credit"):
    assert register(client, data, name=name).status_code == 201
    response = client.post(
        f"/v1/models/{name}/versions/1/promote", json={"stage": "production"}, headers=auth(ADMIN)
    )
    assert response.status_code == 200, response.text


def predict(client, key=None, name="credit", headers=None):
    return client.post(
        f"/v1/models/{name}/predict", json={"instances": [ROW]}, headers=headers or (auth(key) if key else {})
    )


# ------------------------------------------------------------------ authentication


def test_everything_except_health_and_the_dashboard_shell_needs_a_key(secure, data):
    deploy(secure, data)
    assert predict(secure).status_code == 401
    assert predict(secure, "mg_not-a-real-key").status_code == 401
    for path in ("/v1/models", "/v1/overview", "/metrics", "/v1/models/credit/monitoring", "/v1/admin/keys"):
        assert secure.get(path).status_code == 401, path
    assert secure.post("/v1/feedback", json={"items": [{"request_id": "x", "label": 1}]}).status_code == 401
    assert secure.get("/healthz").status_code == 200
    assert secure.get("/readyz").status_code == 200
    assert secure.get("/").status_code == 200  # static page, shows nothing until a key is entered
    assert "invalid" in secure.get("/metrics", headers=auth(ADMIN)).text  # auth failures are counted


def test_bootstrap_key_works_in_both_header_forms(secure, data):
    deploy(secure, data)
    assert predict(secure, ADMIN).status_code == 200
    assert predict(secure, headers={"Authorization": f"Bearer {ADMIN}"}).status_code == 200
    assert predict(secure, headers={"Authorization": f"Basic {ADMIN}"}).status_code == 401


def test_server_refuses_to_start_without_a_way_in(secure_settings):
    with pytest.raises(RuntimeError, match="MODELGATE_ADMIN_KEY"):
        create_app(replace(secure_settings, admin_key=None))
    with pytest.raises(RuntimeError, match="at least 16"):
        create_app(replace(secure_settings, admin_key="short"))


# ------------------------------------------------------------------ roles and scopes


def test_each_role_can_do_its_job_and_nothing_else(secure, data):
    deploy(secure, data)
    client, labeler, viewer, deployer = (
        make_key(secure, r) for r in ("client", "labeler", "viewer", "deployer")
    )

    served = predict(secure, client)
    assert served.status_code == 200
    labels = {"items": [{"request_id": served.json()["request_ids"][0], "label": 1}]}

    # client: predict only
    assert secure.post("/v1/feedback", json=labels, headers=auth(client)).status_code == 403
    assert secure.get("/v1/models", headers=auth(client)).status_code == 403
    assert register(secure, data, key=client).status_code == 403
    assert secure.post("/v1/models/credit/rollback", headers=auth(client)).status_code == 403

    # labeler: feedback only
    assert secure.post("/v1/feedback", json=labels, headers=auth(labeler)).json()["updated"] == 1
    assert predict(secure, labeler).status_code == 403

    # viewer: read only
    assert secure.get("/v1/models/credit/monitoring", headers=auth(viewer)).status_code == 200
    assert secure.get("/metrics", headers=auth(viewer)).status_code == 200
    assert predict(secure, viewer).status_code == 403
    assert secure.post("/v1/admin/monitor/run", headers=auth(viewer)).status_code == 403

    # deployer: ships models, cannot mint keys
    assert register(secure, data, key=deployer).status_code == 201
    assert (
        secure.post("/v1/admin/keys", json={"name": "x", "role": "admin"}, headers=auth(deployer)).status_code
        == 403
    )
    assert secure.get("/v1/admin/keys", headers=auth(deployer)).status_code == 403


def test_a_key_scoped_to_one_model_cannot_touch_another(secure, data):
    deploy(secure, data, name="credit")
    deploy(secure, data, name="fraud")
    client = make_key(secure, "client", models=["credit"])
    viewer = make_key(secure, "viewer", models=["fraud"])
    labeler = make_key(secure, "labeler", models=["fraud"])

    assert predict(secure, client, name="credit").status_code == 200
    assert predict(secure, client, name="fraud").status_code == 403
    assert set(secure.get("/v1/models", headers=auth(viewer)).json()["models"]) == {"fraud"}
    assert secure.get("/v1/models/credit/monitoring", headers=auth(viewer)).status_code == 403
    assert [m["model"] for m in secure.get("/v1/overview", headers=auth(viewer)).json()["models"]] == [
        "fraud"
    ]

    # a labeler for fraud cannot label credit predictions (that would let it trigger a credit rollback)
    request_id = predict(secure, client).json()["request_ids"][0]
    result = secure.post(
        "/v1/feedback", json={"items": [{"request_id": request_id, "label": 0}]}, headers=auth(labeler)
    )
    assert result.json() == {"updated": 0, "unknown_request_ids": [request_id]}


def test_keys_are_stored_hashed_and_shown_once(secure):
    key = make_key(secure, "client")
    assert key.startswith("mg_") and len(key) > 40
    listing = secure.get("/v1/admin/keys", headers=auth(ADMIN)).json()
    assert "key" not in listing["keys"][0] and key not in json.dumps(listing)
    with secure.app.state.session_factory() as session:
        row = session.execute(select(ApiKey)).scalar_one()
    assert row.key_hash == hashlib.sha256(key.encode()).hexdigest()
    assert key not in (row.name, row.prefix, row.key_hash) and row.prefix == key[:10]


def test_revoked_and_expired_keys_stop_working(secure, data):
    deploy(secure, data)
    revoked, expiring = make_key(secure, "client"), make_key(secure, "client", expires_in_days=1)
    assert predict(secure, revoked).status_code == 200 and predict(secure, expiring).status_code == 200

    assert secure.delete("/v1/admin/keys/1", headers=auth(ADMIN)).json()["revoked_at"] is not None
    assert predict(secure, revoked).status_code == 401

    with secure.app.state.session_factory() as session:
        session.execute(
            update(ApiKey).where(ApiKey.id == 2).values(expires_at=utcnow() - timedelta(minutes=1))
        )
        session.commit()
    secure.app.state.authenticator.invalidate()
    assert predict(secure, expiring).status_code == 401
    assert secure.delete("/v1/admin/keys/99", headers=auth(ADMIN)).status_code == 404


def test_actions_are_recorded_under_the_key_that_made_them(secure, data):
    deployer = make_key(secure, "deployer")
    assert register(secure, data, key=deployer).status_code == 201
    secure.post("/v1/models/credit/versions/1/promote", json={"stage": "production"}, headers=auth(deployer))
    events = secure.get("/v1/models/credit/events", headers=auth(ADMIN)).json()["events"]
    assert {e["actor"] for e in events} == {"deployer-key"}
    system = [
        e for e in secure.get("/v1/overview", headers=auth(ADMIN)).json()["events"] if e["model"] == "_system"
    ]
    assert system[0]["type"] == "key_created" and system[0]["actor"] == "bootstrap-admin"


# ------------------------------------------------------------------ rate limiting


def test_rate_limit_returns_429_with_retry_after(secure_settings, data):
    with TestClient(create_app(replace(secure_settings, rate_limit_rps=50, rate_limit_burst=3))) as client:
        deploy(client, data)
        slow = make_key(client, "client", rate_limit_rps=1)
        codes = [predict(client, slow).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        assert int(predict(client, slow).headers["retry-after"]) >= 1
        assert predict(client, make_key(client, "client")).status_code == 200  # other keys are unaffected


def test_token_bucket_refills_over_time(monkeypatch, secure_settings):
    clock = [100.0]
    monkeypatch.setattr("modelgate.security.time.monotonic", lambda: clock[0])
    limiter = RateLimiter(replace(secure_settings, rate_limit_rps=2, rate_limit_burst=2))
    user = Principal(id="k", name="k", role="client")
    assert [limiter.check(user) for _ in range(3)] == [None, None, pytest.approx(0.5)]
    clock[0] += 1.0
    assert limiter.check(user) is None


# ------------------------------------------------------------------ model artifacts


def test_pickle_is_refused_by_default_and_allowed_only_by_setting(secure, secure_settings, data):
    buffer = io.BytesIO()
    joblib.dump(data["good"], buffer)
    refused = register(secure, data, artifact=buffer.getvalue())
    assert refused.status_code == 400 and "pickle" in refused.json()["detail"]
    with TestClient(create_app(replace(secure_settings, allow_pickle=True))) as permissive:
        accepted = register(permissive, data, artifact=buffer.getvalue())
        assert accepted.status_code == 201 and accepted.json()["artifact_format"] == "pickle"


class NotOnTheAllowlist:
    def __init__(self):
        self.payload = "anything"


def test_skops_file_with_an_unknown_type_is_refused(secure, data):
    response = register(
        secure, data, artifact=sio.dumps({"model": data["good"], "extra": NotOnTheAllowlist()})
    )
    assert response.status_code == 400
    assert "allowlist" in response.json()["detail"] and "NotOnTheAllowlist" in response.json()["detail"]


def test_tree_with_out_of_range_nodes_is_refused(secure, data):
    X, y = data["train"][FEATURES].to_numpy(), data["train"]["target"].to_numpy()
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    assert validate_trees(tree) == 1
    tree.tree_.children_left[0] = 10**6  # would send predict() reading far outside the node array
    with pytest.raises(ArtifactRejected, match="out-of-range"):
        validate_trees(tree)
    response = register(secure, data, artifact=sio.dumps(tree))
    assert response.status_code == 400 and "out-of-range" in response.json()["detail"]

    looping = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    looping.tree_.children_right[0] = 0  # a node that is its own child would loop forever
    with pytest.raises(ArtifactRejected):
        validate_trees(looping)


def test_zip_bomb_artifact_is_refused(secure_settings, data):
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("schema.json", b"0" * (20 * 1024 * 1024))  # 20 MB that compresses to a few KB
    assert len(bomb.getvalue()) < 100_000
    with TestClient(create_app(replace(secure_settings, max_artifact_mb=1))) as client:
        response = register(client, data, artifact=bomb.getvalue())
        assert response.status_code == 400 and "expands" in response.json()["detail"]


def test_tampered_artifact_is_caught_by_checksum_and_by_signature(secure_settings, data):
    with TestClient(create_app(replace(secure_settings, signing_key="a-long-signing-secret"))) as client:
        body = register(client, data).json()
        assert body["signed"] is True and body["artifact_format"] == "skops"
        other = dump(data["bad"])
        factory = client.app.state.session_factory

        with factory() as session:  # attacker swaps the bytes
            session.execute(update(Artifact).values(data=other))
            session.commit()
        blocked = client.post(
            "/v1/models/credit/versions/1/promote", json={"stage": "production"}, headers=auth(ADMIN)
        )
        assert blocked.status_code == 400 and "checksum" in blocked.json()["detail"]

        with factory() as session:  # attacker also rewrites the checksum, but cannot forge the HMAC
            session.execute(update(ModelVersion).values(sha256=hashlib.sha256(other).hexdigest()))
            session.commit()
        blocked = client.post(
            "/v1/models/credit/versions/1/promote", json={"stage": "production"}, headers=auth(ADMIN)
        )
        assert blocked.status_code == 400 and "signature" in blocked.json()["detail"]


# ------------------------------------------------------------------ input and HTTP hardening


def test_security_headers_and_request_ids(secure, data):
    deploy(secure, data)
    response = predict(secure, ADMIN)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    assert len(response.headers["x-request-id"]) == 32
    echoed = secure.get("/healthz", headers={"X-Request-ID": "trace-12345678"})
    assert echoed.headers["x-request-id"] == "trace-12345678"
    page = secure.get("/")
    assert "script-src 'sha256-" in page.headers["content-security-policy"]
    assert "unsafe-inline" not in page.headers["content-security-policy"]
    console = secure.get("/console")
    assert (
        console.status_code == 200 and "modelgate console" in console.text
    )  # the page itself is public, its data is not
    assert "script-src 'sha256-" in console.headers["content-security-policy"]
    assert "unsafe-inline" not in console.headers["content-security-policy"]
    assert console.headers["content-security-policy"] != page.headers["content-security-policy"]
    tls = secure.get("/healthz", headers={"X-Forwarded-Proto": "https"})
    assert "max-age" in tls.headers["strict-transport-security"]


def test_oversized_bodies_are_cut_off(secure_settings, data):
    with TestClient(create_app(replace(secure_settings, max_json_mb=0.01))) as client:
        deploy(client, data)
        big = json.dumps({"instances": [ROW] * 1000}).encode()
        declared = client.post("/v1/models/credit/predict", content=big, headers=auth(ADMIN))
        assert declared.status_code == 413

        def chunks():  # no Content-Length header
            for i in range(0, len(big), 4096):
                yield big[i : i + 4096]

        streamed = client.post("/v1/models/credit/predict", content=chunks(), headers=auth(ADMIN))
        assert streamed.status_code == 413
        assert predict(client, ADMIN).status_code == 200


def test_nan_and_infinity_are_rejected(secure, data):
    deploy(secure, data)
    headers = {**auth(ADMIN), "Content-Type": "application/json"}
    for bad in (b"NaN", b"Infinity", b"1e999"):
        body = b'{"instances": [[' + bad + b", 0.1, 0.2, 0.3, 0.4]]}"
        assert secure.post("/v1/models/credit/predict", content=body, headers=headers).status_code == 422, bad


def test_llm_versions_cannot_point_at_internal_addresses(secure, secure_settings):
    def register_llm(client, url):
        body = {"provider": "openai_compatible", "model": "m", "base_url": url}
        return client.post("/v1/models/bot/llm-versions", json=body, headers=auth(ADMIN))

    for url in (
        "http://127.0.0.1:9000/v1",
        "http://169.254.169.254/latest",
        "http://10.0.0.5/v1",
        "file:///etc/passwd",
    ):
        response = register_llm(secure, url)
        assert response.status_code == 400, url
    with pytest.raises(ValueError, match="not in"):
        check_llm_url("https://api.example.com/v1", ("llm.internal",))
    with TestClient(create_app(replace(secure_settings, llm_allowed_hosts=("127.0.0.1",)))) as client:
        assert register_llm(client, "http://127.0.0.1:9000/v1").status_code == 201
        assert register_llm(client, "http://10.0.0.5/v1").status_code == 400


def test_docs_can_be_switched_off(secure_settings):
    with TestClient(create_app(replace(secure_settings, docs_enabled=False))) as client:
        assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


# ------------------------------------------------------------------ data handling


def test_inputs_are_not_stored_when_logging_them_is_off(secure_settings, data):
    with TestClient(create_app(replace(secure_settings, log_inputs=False))) as client:
        deploy(client, data)
        assert predict(client, ADMIN).status_code == 200
        client.app.state.writer.flush()
        with client.app.state.session_factory() as session:
            row = session.execute(select(PredictionLog)).scalar_one()
        assert row.inputs is None and row.output is not None
        drift = client.get("/v1/models/credit/monitoring", headers=auth(ADMIN)).json()["versions"]["1"][
            "drift"
        ]
        assert drift["status"] == "insufficient_data"


def test_old_prediction_logs_are_purged(secure, data):
    deploy(secure, data)
    for _ in range(3):
        predict(secure, ADMIN)
    secure.app.state.writer.flush()
    factory = secure.app.state.session_factory
    with factory() as session:
        oldest = session.execute(select(PredictionLog.request_id).limit(1)).scalar()
        session.execute(
            update(PredictionLog)
            .where(PredictionLog.request_id == oldest)
            .values(created_at=utcnow() - timedelta(days=45))
        )
        session.commit()
    assert secure.app.state.monitor.purge_old_logs() == 1
    with factory() as session:
        assert len(session.execute(select(PredictionLog)).all()) == 2


# ------------------------------------------------------------------ migrations


def test_migrations_build_exactly_the_schema_the_code_expects(secure):
    engine = secure.app.state.session_factory.kw["bind"]
    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        assert context.get_current_revision() is not None
        assert compare_metadata(context, Base.metadata) == []


def test_starting_twice_on_the_same_database_is_safe(secure_settings, data):
    with TestClient(create_app(secure_settings)) as first:
        deploy(first, data)
    with TestClient(create_app(secure_settings)) as second:  # a restart: schema and model survive
        assert predict(second, ADMIN).status_code == 200
        metrics = second.get("/metrics", headers=auth(ADMIN)).text
        assert (
            'modelgate_traffic_weight{model="credit",version="1"} 1.0' in metrics
        )  # gauges survive a restart
        assert np.isfinite(predict(second, ADMIN).json()["confidences"][0])

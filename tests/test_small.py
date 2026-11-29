"""Version notes, deletion and guest keys."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update

from modelgate.api import create_app
from modelgate.db import ApiKey, Artifact, ModelVersion, PredictionLog, utcnow

from .conftest import send_traffic
from .test_features import promote

ADMIN = "test-admin-key-0123456789"


def stages(client, name="credit", headers=None):
    models = client.get("/v1/models", headers=headers or {}).json()["models"]
    return {v["version"]: v["stage"] for v in models.get(name, [])}


# ------------------------------------------------------------------ notes


def test_a_note_can_be_set_at_upload_and_changed_later(client, register):
    body = register("good", description="trained on September data")
    assert body["note"] == "trained on September data" and body["config"]["target"] == "target"
    changed = client.patch("/v1/models/credit/versions/1", json={"note": "retrained on October data"})
    assert changed.status_code == 200 and changed.json()["note"] == "retrained on October data"
    assert client.get("/v1/models").json()["models"]["credit"][0]["note"] == "retrained on October data"
    assert client.patch("/v1/models/credit/versions/1", json={"note": "x" * 501}).status_code == 422
    assert client.patch("/v1/models/credit/versions/9", json={"note": "x"}).status_code == 404


# ------------------------------------------------------------------ deletion


def test_only_versions_without_traffic_can_be_deleted(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("good")
    promote(client, 2, "shadow")
    register("good")
    send_traffic(client, data["live"], n=20, label=False)

    for version, stage in ((1, "production"), (2, "shadow")):
        refused = client.delete(f"/v1/models/credit/versions/{version}")
        assert refused.status_code == 400 and stage in refused.json()["detail"]
    assert client.delete("/v1/models/credit/versions/3").json() == {
        "deleted": {"model": "credit", "version": 3}
    }
    assert stages(client) == {1: "production", 2: "shadow"}
    assert client.delete("/v1/models/credit/versions/3").status_code == 404

    promote(client, 2, "staging")
    assert client.delete("/v1/models/credit/versions/2").status_code == 200
    factory = client.app.state.session_factory
    client.app.state.writer.flush()
    with factory() as session:
        assert (
            session.execute(select(func.count()).select_from(Artifact)).scalar() == 1
        )  # only v1's bytes are left
        assert (
            session.execute(
                select(func.count()).select_from(PredictionLog).where(PredictionLog.version == 2)
            ).scalar()
            == 0
        )
        assert (
            session.execute(
                select(func.count()).select_from(PredictionLog).where(PredictionLog.version == 1)
            ).scalar()
            == 20
        )

    # a deleted number is never reused, so the audit trail stays unambiguous
    assert register("good")["version"] == 4
    types = [e["type"] for e in client.get("/v1/models/credit/events").json()["events"]]
    assert types.count("version_deleted") == 2


def test_deleting_a_model_needs_confirmation_and_removes_everything(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("good")
    send_traffic(client, data["live"], n=10, label=False)
    assert client.delete("/v1/models/credit").status_code == 400
    assert client.delete("/v1/models/credit?confirm=wrong").status_code == 400
    assert client.delete("/v1/models/credit?confirm=credit").json() == {
        "deleted": {"model": "credit", "versions": 2}
    }
    assert stages(client) == {}
    assert client.post("/v1/models/credit/predict", json={"instances": [[0.1] * 5]}).status_code == 404
    assert client.delete("/v1/models/credit?confirm=credit").status_code == 404
    with client.app.state.session_factory() as session:
        for table in (ModelVersion, Artifact, PredictionLog):
            assert session.execute(select(func.count()).select_from(table)).scalar() == 0
    events = client.get("/v1/models/credit/events").json()["events"]
    assert events[0]["type"] == "model_deleted"  # the audit trail outlives the model
    assert register("good")["version"] == 3


# ------------------------------------------------------------------ guest keys


@pytest.fixture
def guest_server(settings):
    config = replace(
        settings,
        auth_enabled=True,
        admin_key=ADMIN,
        guest_keys_enabled=True,
        guest_max_versions=2,
        rate_limit_rps=0,
    )
    with TestClient(create_app(config)) as client:
        yield client


def test_guest_keys_are_off_unless_switched_on(settings):
    with TestClient(create_app(replace(settings, auth_enabled=True, admin_key=ADMIN))) as client:
        assert client.get("/v1/guest").json() == {"enabled": False, "minutes": 60}
        assert client.post("/v1/guest").status_code == 404


def test_a_guest_can_use_its_own_model_and_nothing_else(guest_server, data):
    client = guest_server
    admin = {"X-API-Key": ADMIN}
    assert client.post("/v1/models/secret/sample", headers=admin).status_code == 201
    promote(client, 1, "production", name="secret", headers=admin)

    guest = client.post("/v1/guest").json()
    key, model = {"X-API-Key": guest["key"]}, guest["model"]
    assert model.startswith("guest-") and guest["minutes"] == 60

    # the whole demo flow works on the guest's own model
    sample = client.post(f"/v1/models/{model}/sample", headers=key).json()
    assert promote(client, 1, "production", name=model, headers=key).status_code == 200
    row = {k: v for k, v in sample["sample_rows"][0].items() if k != "species"}
    served = client.post(f"/v1/models/{model}/predict", json={"instances": [row]}, headers=key).json()
    feedback = {
        "items": [{"request_id": served["request_ids"][0], "label": sample["sample_rows"][0]["species"]}]
    }
    assert client.post("/v1/feedback", json=feedback, headers=key).json()["updated"] == 1
    assert client.post(f"/v1/models/{model}/explain", json={"instance": row}, headers=key).status_code == 200
    assert (
        client.patch(f"/v1/models/{model}/versions/1", json={"note": "mine"}, headers=key).status_code == 200
    )

    # and nothing reaches beyond it
    assert set(client.get("/v1/models", headers=key).json()["models"]) == {model}
    assert [m["model"] for m in client.get("/v1/overview", headers=key).json()["models"]] == [model]
    for method, path in (
        ("post", "/v1/models/secret/predict"),
        ("post", "/v1/models/secret/sample"),
        ("get", "/v1/models/secret/monitoring"),
        ("delete", "/v1/models/secret?confirm=secret"),
        ("post", "/v1/models/other-name/sample"),
        ("post", "/v1/admin/monitor/run"),
        ("get", "/metrics"),
        ("get", "/v1/admin/keys"),
        ("post", "/v1/admin/keys"),
    ):
        response = getattr(client, method)(path, headers=key, **({"json": {}} if method == "post" else {}))
        assert response.status_code == 403, (path, response.status_code)
    llm = client.post(f"/v1/models/{model}/llm-versions", json={"provider": "mock"}, headers=key)
    assert llm.status_code == 403 and "guest" in llm.json()["detail"]

    # a guest can keep only a few versions
    assert client.post(f"/v1/models/{model}/sample", headers=key).status_code == 201
    capped = client.post(f"/v1/models/{model}/sample", headers=key)
    assert capped.status_code == 403 and "2 versions" in capped.json()["detail"]
    assert client.delete(f"/v1/models/{model}/versions/2", headers=key).status_code == 200
    assert client.post(f"/v1/models/{model}/sample", headers=key).status_code == 201


def test_guest_keys_are_rationed_expire_and_are_cleaned_up(guest_server):
    client = guest_server
    guests = [client.post("/v1/guest") for _ in range(4)]
    assert [g.status_code for g in guests] == [201, 201, 201, 429]  # three per address per hour
    assert "Retry-After" in guests[3].headers

    first = guests[0].json()
    key, model = {"X-API-Key": first["key"]}, first["model"]
    client.post(f"/v1/models/{model}/sample", headers=key)
    promote(client, 1, "production", name=model, headers=key)

    factory = client.app.state.session_factory
    with factory() as session:
        row = session.execute(select(ApiKey).where(ApiKey.name == model)).scalar_one()
        assert row.role == "guest" and row.models == [model] and row.rate_limit_rps == 5.0
        assert (
            row.created_by.startswith("guest:") and "testclient" not in row.created_by
        )  # the address is stored hashed
        session.execute(
            update(ApiKey).where(ApiKey.id == row.id).values(expires_at=utcnow() - timedelta(minutes=1))
        )
        session.commit()
    client.app.state.authenticator.invalidate()
    assert client.get("/v1/models", headers=key).status_code == 401  # expired

    assert client.app.state.monitor.purge_guests() == 1
    admin = {"X-API-Key": ADMIN}
    assert model not in client.get("/v1/models", headers=admin).json()["models"]
    assert client.app.state.monitor.purge_guests() == 0  # nothing left to clean
    with factory() as session:
        assert session.execute(select(ApiKey.revoked_at).where(ApiKey.name == model)).scalar() is not None


def test_scoped_keys_cannot_use_whole_server_endpoints(guest_server):
    client = guest_server
    admin = {"X-API-Key": ADMIN}
    scoped = client.post(
        "/v1/admin/keys", json={"name": "narrow", "role": "deployer", "models": ["one"]}, headers=admin
    ).json()["key"]
    wide = client.post("/v1/admin/keys", json={"name": "wide", "role": "deployer"}, headers=admin).json()[
        "key"
    ]
    assert client.post("/v1/admin/monitor/run", headers={"X-API-Key": scoped}).status_code == 403
    assert client.get("/metrics", headers={"X-API-Key": scoped}).status_code == 403
    assert client.post("/v1/admin/monitor/run", headers={"X-API-Key": wide}).status_code == 200
    assert client.get("/metrics", headers={"X-API-Key": wide}).status_code == 200

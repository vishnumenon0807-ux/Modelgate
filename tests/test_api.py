from __future__ import annotations

import json

from .conftest import FEATURES, dump, send_traffic


def promote(client, version, stage="production", name="credit", **body):
    return client.post(f"/v1/models/{name}/versions/{version}/promote", json={"stage": stage, **body})


def test_registration_runs_the_offline_evaluation(register):
    body = register("good")
    report = body["evaluation"]
    assert body["version"] == 1 and body["stage"] == "staging" and body["task"] == "classification"
    assert report["holdout"]["metrics"]["accuracy"] > 0.7
    assert {"bias", "variance", "expected_loss"} <= set(report["bias_variance"])
    assert set(report["fairness"]["groups"]) == {"A", "B"}
    assert report["gate_failures"] == []
    assert "balanced" in report["diagnosis"]


def test_overfit_model_is_blocked_by_the_gate_unless_forced(client, register):
    register("good")
    assert promote(client, 1).status_code == 200
    register("overfit")
    blocked = promote(client, 2, "canary")
    assert blocked.status_code == 409
    assert any("overfitting" in f for f in blocked.json()["detail"]["failures"])
    events = client.get("/v1/models/credit/events").json()["events"]
    assert events[0]["type"] == "gate_blocked"
    assert promote(client, 2, "canary", force=True).status_code == 200


def test_version_without_evaluation_data_cannot_be_promoted(client, register):
    register("good", with_data=False, sensitive=False)
    response = promote(client, 1)
    assert response.status_code == 409
    assert "no evaluation data" in response.json()["detail"]["failures"][0]


def test_predict_accepts_lists_and_dicts_and_validates_shape(client, register, data):
    register("good")
    promote(client, 1)
    row = [float(v) for v in data["live"][FEATURES].iloc[0]]
    as_list = client.post("/v1/models/credit/predict", json={"instances": [row, row]}).json()
    as_dict = client.post("/v1/models/credit/predict", json={"instances": [dict(zip(FEATURES, row))]}).json()
    assert as_list["predictions"][0] == as_dict["predictions"][0] == int(data["good"].predict([row])[0])
    assert len(as_list["request_ids"]) == 2 and 0.5 <= as_list["confidences"][0] <= 1
    assert client.post("/v1/models/credit/predict", json={"instances": [[1.0, 2.0]]}).status_code == 422
    assert client.post("/v1/models/credit/predict", json={"instances": [{"f0": 1.0}]}).status_code == 422
    assert client.post("/v1/models/unknown/predict", json={"instances": [row]}).status_code == 404


def test_feedback_gives_live_accuracy_close_to_the_holdout_baseline(client, register, data):
    register("good")
    promote(client, 1)
    send_traffic(client, data["live"], n=200)
    report = client.get("/v1/models/credit/monitoring").json()["versions"]["1"]
    perf = report["performance"]
    assert perf["status"] == "ok" and perf["labelled"] == 200
    assert abs(perf["live"] - perf["baseline"]) < 0.08
    assert report["drift"]["status"] in {"ok", "warn"}
    unknown = client.post("/v1/feedback", json={"items": [{"request_id": "nope", "label": 1}]}).json()
    assert unknown == {"updated": 0, "unknown_request_ids": ["nope"]}


def test_accuracy_alert_fires_when_labels_show_the_model_is_wrong(client, register, data):
    register("good")
    promote(client, 1)
    flipped = data["live"].assign(target=1 - data["live"]["target"])
    send_traffic(client, flipped, n=150)
    summary = client.post("/v1/admin/monitor/run").json()
    assert summary["credit"]["versions"]["1"]["performance"]["status"] == "alert"
    types = [e["type"] for e in client.get("/v1/models/credit/events").json()["events"]]
    assert "performance_alert" in types


def test_drift_alert_fires_when_inputs_shift(client, register, data):
    register("good")
    promote(client, 1)
    send_traffic(client, data["live"], n=150, label=False, shift=4.0)
    summary = client.post("/v1/admin/monitor/run").json()
    drift = summary["credit"]["versions"]["1"]["drift"]
    assert drift["status"] == "alert" and "f0" in drift["drifted_features"]
    assert drift["features"]["f1"]["status"] != "alert"
    assert "modelgate_feature_psi" in client.get("/metrics").text

    def alert_events():
        return [
            e["type"] for e in client.get("/v1/models/credit/events").json()["events"] if "drift" in e["type"]
        ]

    assert alert_events() == ["drift_alert"]
    client.post("/v1/admin/monitor/run")
    client.app.state.monitor._alerting.clear()  # what a restart of the monitor process does
    client.post("/v1/admin/monitor/run")
    assert alert_events() == ["drift_alert"]  # still one event, not one per cycle or per restart
    send_traffic(client, data["live"], n=1000, label=False)  # inputs go back to normal
    client.post("/v1/admin/monitor/run")
    assert alert_events() == ["drift_recovered", "drift_alert"]


def test_bad_canary_is_rolled_back_automatically(client, register, data):
    register("good")
    promote(client, 1)
    register("bad")
    assert promote(client, 2, "canary", weight=0.5, force=True).status_code == 200
    seen = send_traffic(client, data["live"], n=400)
    assert seen.get(1, 0) > 100 and seen.get(2, 0) > 100
    summary = client.post("/v1/admin/monitor/run").json()
    assert summary["credit"]["action"]["action"] == "rollback"
    assert "accuracy" in summary["credit"]["action"]["reasons"][0]
    versions = {v["version"]: v for v in client.get("/v1/models").json()["models"]["credit"]}
    assert versions[2]["stage"] == "archived" and versions[1]["stage"] == "production"
    assert set(send_traffic(client, data["live"], n=50, label=False)) == {1}


def test_healthy_canary_advances_then_becomes_production(client, register, data):
    register("good")
    promote(client, 1)
    register("good")
    promote(client, 2, "canary", weight=0.5)
    send_traffic(client, data["live"], n=300)
    first = client.post("/v1/admin/monitor/run").json()["credit"]["action"]
    # 0.5 is the last configured step, so a healthy canary is promoted
    assert first["action"] == "promote"
    versions = {v["version"]: v["stage"] for v in client.get("/v1/models").json()["models"]["credit"]}
    assert versions == {1: "archived", 2: "production"}
    # manual rollback restores the previous production version
    assert client.post("/v1/models/credit/rollback").json() == {"rolled_back": 2, "serving": 1}
    assert set(send_traffic(client, data["live"], n=20, label=False)) == {1}


def test_canary_weight_steps_up_when_healthy(client, register, data):
    register("good")
    promote(client, 1)
    register("good")
    promote(client, 2, "canary", weight=0.25)
    send_traffic(client, data["live"], n=400)
    action = client.post("/v1/admin/monitor/run").json()["credit"]["action"]
    assert action["action"] == "advance"
    canary = client.get("/v1/models/credit/monitoring").json()["canary"]
    assert canary["weight"] == 0.5 and canary["decision"]["action"] == "wait"


def test_llm_answers_are_checked_for_hallucination(client):
    context = ["The warranty on the X200 laptop lasts 24 months and covers the battery."]
    config = {
        "provider": "mock",
        "mock_responses": {
            "how long": "The warranty on the X200 laptop lasts 24 months.",
            "water": "The warranty lasts 60 months. It also covers water damage and theft worldwide.",
            "capital": ["Canberra.", "Sydney is the capital.", "Probably Melbourne, founded 1835."],
        },
    }
    assert client.post("/v1/models/support-bot/llm-versions", json=config).status_code == 201
    assert promote(client, 1, name="support-bot").status_code == 200

    grounded = client.post(
        "/v1/models/support-bot/generate", json={"prompt": "How long is the warranty?", "context": context}
    ).json()
    assert grounded["flagged"] is False and grounded["hallucination_check"]["score"] == 1.0

    invented = client.post(
        "/v1/models/support-bot/generate", json={"prompt": "Does it cover water damage?", "context": context}
    ).json()
    assert invented["flagged"] is True
    assert "60" in invented["hallucination_check"]["sentences"][0]["numbers_not_in_context"]

    unstable = client.post(
        "/v1/models/support-bot/generate", json={"prompt": "What is the capital?", "consistency_samples": 3}
    ).json()
    assert unstable["hallucination_check"]["method"] == "self_consistency" and unstable["flagged"] is True

    hall = client.get("/v1/models/support-bot/monitoring").json()["versions"]["1"]["hallucination"]
    assert hall["checked"] == 3 and hall["flagged_rate"] == round(2 / 3, 4)
    assert client.post("/v1/models/support-bot/predict", json={"instances": [[1.0]]}).status_code == 400
    assert "modelgate_flagged_generations_total" in client.get("/metrics").text


def test_bad_inputs_are_rejected(client, data):
    form = {"metadata": json.dumps({"feature_names": FEATURES})}
    not_a_model = {"artifact": ("m.joblib", b"this is not a pickle", "application/octet-stream")}
    assert client.post("/v1/models/credit/versions", files=not_a_model, data=form).status_code == 400
    good = {"artifact": ("m.joblib", dump(data["good"]), "application/octet-stream")}
    wrong_width = {"metadata": json.dumps({"feature_names": ["a", "b"]})}
    assert client.post("/v1/models/credit/versions", files=good, data=wrong_width).status_code == 400
    assert client.post("/v1/models/Bad..Name/versions", files=good, data=form).status_code == 422
    assert client.get("/v1/models/credit/versions/9").status_code == 404


def test_dashboard_and_overview_load(client, register):
    register("good")
    promote(client, 1)
    assert "modelgate" in client.get("/").text
    overview = client.get("/v1/overview").json()
    assert overview["models"][0]["model"] == "credit"
    assert client.get("/readyz").json() == {"status": "ready", "redis": "not configured"}

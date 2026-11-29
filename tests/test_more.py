"""Explanations, the sample model, A/B tests, the retraining webhook and history."""

from __future__ import annotations

import hashlib
import hmac
import http.server
import json
import threading
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from modelgate.api import create_app
from modelgate.experiment import compare
from modelgate.explain import sampled_shapley

from .conftest import FEATURES, send_traffic
from .test_features import promote, to_onnx_bytes, upload

# ------------------------------------------------------------------ explanations


def test_sampled_shapley_is_exact_for_a_linear_model():
    weights = np.array([2.0, -1.0, 0.5, 0.0])
    row, baseline = np.array([3.0, 1.0, -2.0, 9.0]), np.array([1.0, 1.0, 0.0, 0.0])
    contributions, base, value = sampled_shapley(lambda m: m @ weights + 4, row, baseline, permutations=4)
    assert np.allclose(contributions, weights * (row - baseline))  # for a linear model the answer is known
    assert base == pytest.approx(baseline @ weights + 4) and value == pytest.approx(row @ weights + 4)


def test_contributions_always_add_up_to_the_score_gap():
    def interacting(m):  # features that only matter together
        return m[:, 0] * m[:, 1] + np.maximum(m[:, 2], 0) ** 2

    row, baseline = np.array([2.0, 3.0, 1.5]), np.zeros(3)
    contributions, base, value = sampled_shapley(interacting, row, baseline, permutations=16)
    assert contributions.sum() == pytest.approx(value - base)
    assert contributions[0] == pytest.approx(
        contributions[1]
    )  # the two interacting features share the credit equally


@pytest.mark.parametrize("fmt", ["skops", "onnx"])
def test_explain_endpoint(client, register, data, fmt):
    if fmt == "skops":
        register("good")
    else:
        assert upload(client, data, to_onnx_bytes(data["good"])).status_code == 201
    promote(client, 1, "production")
    row = {f: float(v) for f, v in zip(FEATURES, data["live"][FEATURES].iloc[0])}
    body = client.post("/v1/models/credit/explain", json={"instance": row}).json()
    served = client.post("/v1/models/credit/predict", json={"instances": [row]}).json()
    assert body["prediction"] == served["predictions"][0]
    assert body["score"] == pytest.approx(
        served["confidences"][0], abs=1e-4
    )  # the score explained is the confidence shown
    total = sum(item["contribution"] for item in body["contributions"])
    assert total == pytest.approx(body["score"] - body["average_score"], abs=1e-4)
    assert [item["feature"] for item in body["contributions"]] != [] and len(body["contributions"]) == len(
        FEATURES
    )
    sizes = [abs(item["contribution"]) for item in body["contributions"]]
    assert sizes == sorted(sizes, reverse=True)
    assert body["contributions"][0]["value"] == row[body["contributions"][0]["feature"]]


def test_explain_needs_training_data(client, register):
    register("good", with_data=False, sensitive=False)
    promote(client, 1, "production", force=True)
    response = client.post("/v1/models/credit/explain", json={"instance": [0.1] * len(FEATURES)})
    assert response.status_code == 400 and "train_data" in response.json()["detail"]


# ------------------------------------------------------------------ sample model


def test_sample_model_can_be_registered_served_explained_and_scored(client):
    body = client.post("/v1/models/flowers/sample").json()
    assert body["task"] == "classification" and body["artifact_format"] == "skops"
    assert (
        body["evaluation"]["gate_failures"] == []
        and body["evaluation"]["holdout"]["metrics"]["accuracy"] > 0.85
    )
    assert len(body["sample_rows"]) == 45 and body["target"] == "species"
    assert promote(client, 1, "production", name="flowers").status_code == 200

    species = {"setosa", "versicolor", "virginica"}
    items, right = [], 0
    for row in body["sample_rows"][:12]:
        features = {k: v for k, v in row.items() if k != "species"}
        served = client.post("/v1/models/flowers/predict", json={"instances": [features]}).json()
        assert served["predictions"][0] in species
        right += served["predictions"][0] == row["species"]
        items.append({"request_id": served["request_ids"][0], "label": row["species"]})
    assert right >= 10
    assert client.post("/v1/feedback", json={"items": items}).json()["updated"] == 12
    explained = client.post("/v1/models/flowers/explain", json={"instance": features}).json()
    assert {c["feature"] for c in explained["contributions"]} == set(features)
    traffic = client.get("/v1/models/flowers/monitoring").json()["versions"]["1"]["traffic"]
    assert traffic["labelled"] == 12 and traffic["score"] == round(
        right / 12, 4
    )  # text labels are scored too


# ------------------------------------------------------------------ A/B tests


def test_compare_statistics():
    rng = np.random.default_rng(0)
    same = compare(rng.binomial(1, 0.5, 400).tolist(), rng.binomial(1, 0.5, 400).tolist())
    assert same["verdict"] == "no_difference_yet" and same["test"] == "two-proportion z-test"
    better = compare([1] * 120 + [0] * 280, [1] * 180 + [0] * 220)  # 30% against 45%
    assert better["verdict"] == "b_wins" and better["difference"] == pytest.approx(0.15)
    assert better["p_value"] < 0.001 and better["confidence_interval"][0] > 0
    assert compare([1] * 180 + [0] * 220, [1] * 120 + [0] * 280)["verdict"] == "a_wins"
    assert compare([1.0] * 10, [0.0] * 10)["verdict"] == "collecting"
    revenue = compare(rng.normal(10, 3, 300).tolist(), rng.normal(11, 3, 300).tolist())
    assert revenue["verdict"] == "b_wins" and revenue["test"] == "Welch's t-test"
    errors = compare(rng.normal(5, 1, 200).tolist(), rng.normal(4, 1, 200).tolist(), higher_is_better=False)
    assert errors["verdict"] == "b_wins"  # lower error wins


def test_ab_test_on_accuracy_never_acts_on_its_own(client, register, data):
    register("good")
    promote(client, 1, "production")
    assert client.get("/v1/models/credit/experiment").status_code == 404
    register("bad")
    assert promote(client, 2, "ab").status_code == 409  # an A/B arm answers real users, so the gate applies
    assert promote(client, 2, "ab", force=True).json()["traffic_weight"] == 0.5

    seen = send_traffic(client, data["live"], n=400)
    assert seen[1] > 120 and seen[2] > 120
    assert set(send_traffic(client, data["live"], n=40, label=False).keys()) <= {1, 2}

    report = client.get("/v1/models/credit/experiment").json()
    assert (report["a"], report["b"], report["metric"]) == (1, 2, "correct predictions")
    result = report["result"]
    assert (
        result["verdict"] == "a_wins" and result["significant"] and result["a"]["mean"] > result["b"]["mean"]
    )

    summary = client.post("/v1/admin/monitor/run").json()["credit"]
    assert (
        summary["action"] is None and summary["canary"] is None
    )  # unlike a canary, nothing is rolled back for you
    stages = {v["version"]: v["stage"] for v in client.get("/v1/models").json()["models"]["credit"]}
    assert stages == {1: "production", 2: "ab"}
    assert client.post("/v1/models/credit/rollback").json() == {"rolled_back": 2, "serving": 1}


def test_ab_test_on_a_reported_reward(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("good")
    promote(client, 2, "ab", weight=0.5)
    rng = np.random.default_rng(1)
    items = []
    for i, (_, row) in enumerate(data["live"].iloc[:500].iterrows()):
        body = client.post(
            "/v1/models/credit/predict",
            json={"instances": [[float(row[f]) for f in FEATURES]], "routing_key": f"u{i}"},
        ).json()
        buys = rng.random() < (0.55 if body["version"] == 2 else 0.25)  # users who saw B bought more often
        items.append({"request_id": body["request_ids"][0], "reward": 1.0 if buys else 0.0})
    assert client.post("/v1/feedback", json={"items": items}).json()["updated"] == 500

    report = client.get("/v1/models/credit/experiment").json()
    assert report["metric"] == "reward" and report["result"]["verdict"] == "b_wins"
    assert report["result"]["difference"] > 0.15 and "Decide how many" in report["result"]["note"]
    assert (
        client.post("/v1/feedback", json={"items": [{"request_id": "x"}]}).status_code == 422
    )  # nothing to store

    # a canary and an A/B test both split live traffic, so starting one ends the other
    register("good")
    promote(client, 3, "canary")
    stages = {v["version"]: v["stage"] for v in client.get("/v1/models").json()["models"]["credit"]}
    assert stages == {1: "production", 2: "staging", 3: "canary"}


# ------------------------------------------------------------------ retraining webhook


class Receiver:
    def __init__(self, status: int = 200):
        calls = self.calls = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                calls.append((dict(self.headers), body))
                self.send_response(status)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/retrain"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def test_accuracy_drop_calls_the_retraining_webhook_once(settings, register, data):
    receiver = Receiver()
    config = replace(settings, retrain_webhook_url=receiver.url, retrain_webhook_secret="hook-secret")
    try:
        with TestClient(create_app(config)) as client:
            from .conftest import dump
            from .test_features import upload as raw_upload

            assert raw_upload(client, data, dump(data["good"])).status_code == 201
            promote(client, 1, "production")
            flipped = data["live"].assign(target=1 - data["live"]["target"])
            send_traffic(client, flipped, n=150)
            client.post("/v1/admin/monitor/run")
            client.post("/v1/admin/monitor/run")  # still alerting: no second call
            client.app.state.monitor._alerting.clear()
            client.post("/v1/admin/monitor/run")  # after a restart: still no second call

            assert len(receiver.calls) == 1
            headers, body = receiver.calls[0]
            expected = "sha256=" + hmac.new(b"hook-secret", body, hashlib.sha256).hexdigest()
            assert headers["X-Modelgate-Signature"] == expected
            payload = json.loads(body)
            assert (payload["event"], payload["reason"], payload["model"], payload["version"]) == (
                "retrain_requested",
                "performance_alert",
                "credit",
                1,
            )
            assert payload["detail"]["live"] < payload["detail"]["baseline"]
            events = client.get("/v1/models/credit/events").json()["events"]
            requested = [e for e in events if e["type"] == "retrain_requested"]
            assert len(requested) == 1 and requested[0]["detail"]["delivered"] is True
            assert "modelgate_retrain_webhooks_total" in client.get("/metrics").text

            # drift on the same model inside the cooldown does not call again
            send_traffic(client, data["live"], n=150, label=False, shift=4.0)
            summary = client.post("/v1/admin/monitor/run").json()["credit"]
            assert summary["versions"]["1"]["drift"]["status"] == "alert" and len(receiver.calls) == 1
    finally:
        receiver.close()


def test_a_broken_webhook_is_recorded_and_does_not_stop_the_monitor(settings, register, data, monkeypatch):
    monkeypatch.setattr("modelgate.webhook.time.sleep", lambda _s: None)
    rejecting = Receiver(status=400)
    try:
        with TestClient(create_app(replace(settings, retrain_webhook_url=rejecting.url))) as client:
            from .conftest import dump

            upload(client, data, dump(data["good"]))
            promote(client, 1, "production")
            send_traffic(client, data["live"], n=150, label=False, shift=4.0)
            summary = client.post("/v1/admin/monitor/run").json()
            assert summary["credit"]["versions"]["1"]["drift"]["status"] == "alert"
            event = next(
                e
                for e in client.get("/v1/models/credit/events").json()["events"]
                if e["type"] == "retrain_requested"
            )
            assert event["detail"] == {"reason": "drift_alert", "delivered": False, "response": "HTTP 400"}
            assert (
                len(rejecting.calls) == 1 and "X-Modelgate-Signature" not in rejecting.calls[0][0]
            )  # 4xx is not retried
    finally:
        rejecting.close()
    from modelgate.webhook import deliver

    delivered, detail = deliver(
        "http://127.0.0.1:9/nothing-listens-here", None, {"event": "x"}, attempts=2, timeout_s=0.5
    )
    assert delivered is False and detail == "ConnectError"


# ------------------------------------------------------------------ history


def test_history_buckets_traffic_and_accuracy_per_version(client, register, data):
    register("good")
    promote(client, 1, "production")
    send_traffic(client, data["live"], n=120)
    history = client.get("/v1/models/credit/history?hours=1&buckets=12").json()
    series = history["versions"]["1"]
    assert history["buckets"] == 12 and len(series["requests"]) == 12 and history["bucket_seconds"] == 300.0
    assert sum(series["requests"]) == 120 and series["requests"][-1] == 120  # everything just happened
    assert series["errors"][-1] == 0 and series["p95_ms"][-1] > 0 and series["p95_ms"][0] is None
    assert 0.6 < series["accuracy"][-1] <= 1.0
    assert client.get("/v1/models/credit/history?hours=1&buckets=9999").json()["buckets"] == 200

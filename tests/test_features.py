"""ONNX backend, shadow deployments and Redis shared state."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import time
from dataclasses import replace

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper
from skl2onnx import to_onnx
from sklearn.linear_model import LinearRegression
from sqlalchemy import select

from modelgate.api import create_app
from modelgate.db import PredictionLog
from modelgate.metrics import Metrics
from modelgate.shared import SharedState

from .conftest import FEATURES, csv_bytes, dump, send_traffic

ADMIN = "test-admin-key-0123456789"


def to_onnx_bytes(model, zipmap: bool = False) -> bytes:
    sample = np.zeros((1, len(FEATURES)), dtype=np.float32)
    options = {"zipmap": zipmap} if hasattr(model, "predict_proba") else None
    return to_onnx(model, sample, options=options, target_opset=17).SerializeToString()


def upload(client, data, artifact: bytes, name="credit", headers=None, with_data=True, **meta):
    files = {"artifact": ("model.bin", artifact, "application/octet-stream")}
    if with_data:
        files["train_data"] = ("train.csv", csv_bytes(data["train"]), "text/csv")
        files["eval_data"] = ("eval.csv", csv_bytes(data["eval"]), "text/csv")
    metadata = {"feature_names": FEATURES, "target": "target", "bias_variance_rounds": 3, **meta}
    return client.post(
        f"/v1/models/{name}/versions",
        files=files,
        data={"metadata": json.dumps(metadata)},
        headers=headers or {},
    )


def promote(client, version, stage, name="credit", headers=None, **body):
    return client.post(
        f"/v1/models/{name}/versions/{version}/promote", json={"stage": stage, **body}, headers=headers or {}
    )


def wait_for(condition, timeout=5.0, message="condition not met in time"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError(message)


# ------------------------------------------------------------------ ONNX


@pytest.mark.parametrize("zipmap", [False, True])
def test_onnx_classifier_is_evaluated_served_and_matches_the_original(client, data, zipmap):
    body = upload(client, data, to_onnx_bytes(data["good"], zipmap)).json()
    assert body["artifact_format"] == "onnx" and body["task"] == "classification"
    report = body["evaluation"]
    assert report["holdout"]["metrics"]["accuracy"] > 0.7 and report["gate_failures"] == []
    assert "bias_variance" not in report and "ONNX" in report["bias_variance_note"]
    assert promote(client, 1, "production").status_code == 200

    rows = data["live"][FEATURES].iloc[:200].to_numpy()
    served = client.post("/v1/models/credit/predict", json={"instances": rows.tolist()}).json()
    expected = data["good"].predict(rows)
    assert (
        np.asarray(served["predictions"]) == expected
    ).mean() >= 0.99  # float32 rounding may flip a boundary row
    assert np.allclose(served["confidences"], data["good"].predict_proba(rows).max(axis=1), atol=1e-4)


def test_onnx_regression_model(client, data):
    X, y = data["train"][FEATURES].to_numpy(), data["train"]["f0"].to_numpy() * 2 + 1
    model = LinearRegression().fit(X, y)
    body = upload(client, data, to_onnx_bytes(model), name="reg", with_data=False).json()
    assert body["task"] == "regression" and body["artifact_format"] == "onnx"
    assert promote(client, 1, "production", name="reg", force=True).status_code == 200
    rows = X[:5]
    served = client.post("/v1/models/reg/predict", json={"instances": rows.tolist()}).json()
    assert (
        np.allclose(served["predictions"], model.predict(rows), atol=1e-3) and served["confidences"] is None
    )


def logits_model(n_features=5, n_classes=3, batch=None, external=False, domain=None) -> bytes:
    """A hand-built graph, the kind a PyTorch export produces: one float input, raw class scores out."""
    rng = np.random.default_rng(0)
    weights = numpy_helper.from_array(rng.normal(size=(n_features, n_classes)).astype(np.float32), "W")
    if external:
        weights.data_location = TensorProto.EXTERNAL
        entry = weights.external_data.add()
        entry.key, entry.value = "location", "../../../etc/passwd"
        weights.ClearField("raw_data")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["logits"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, n_features])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [batch, n_classes])],
        [weights],
    )
    opsets = [helper.make_opsetid("", 17)]
    if domain:
        opsets.append(helper.make_opsetid(domain, 1))
    model = helper.make_model(graph, opset_imports=opsets, ir_version=8)
    return model.SerializeToString()


def test_onnx_model_with_raw_scores_gets_labels_from_metadata(client, data):
    body = upload(
        client,
        data,
        logits_model(),
        name="scores",
        with_data=False,
        task="classification",
        classes=["low", "mid", "high"],
    )
    assert body.status_code == 201, body.text
    promote(client, 1, "production", name="scores", force=True)
    served = client.post(
        "/v1/models/scores/predict", json={"instances": [[1, 0, 0, 0, 0], [0, 3, 0, 0, 0]]}
    ).json()
    assert set(served["predictions"]) <= {"low", "mid", "high"}
    assert all(1 / 3 <= c <= 1 for c in served["confidences"])  # softmax of the scores


@pytest.mark.parametrize(
    ("artifact", "reason"),
    [
        (logits_model(external=True), "external data"),
        (logits_model(domain="evil.custom.ops"), "custom operator domains"),
        (logits_model(batch=4), "fixed batch size"),
        (logits_model(n_features=9), "9 features"),
        (b"\x08\x08 definitely not a model", "not a readable ONNX"),
    ],
)
def test_unsafe_or_unusable_onnx_files_are_refused(client, data, artifact, reason):
    response = upload(client, data, artifact, with_data=False, task="classification")
    assert response.status_code == 400 and reason in response.json()["detail"], response.text


def test_onnx_model_is_reloaded_from_the_database_after_a_restart(settings, data):
    with TestClient(create_app(settings)) as first:
        upload(first, data, to_onnx_bytes(data["good"]))
        promote(first, 1, "production")
    with TestClient(create_app(settings)) as second:
        row = [float(v) for v in data["live"][FEATURES].iloc[0]]
        assert second.post("/v1/models/credit/predict", json={"instances": [row]}).status_code == 200


def test_onnx_external_data_check_reads_nested_graphs():
    from modelgate.onnx_backend import OnnxRejected, inspect_model

    inspect_model(logits_model())
    with pytest.raises(OnnxRejected):
        inspect_model(logits_model(external=True))
    assert onnx.load_from_string(logits_model()).graph.initializer[0].data_location != TensorProto.EXTERNAL


# ------------------------------------------------------------------ shadow deployments


def shadow_rows(client):
    client.app.state.writer.flush()
    with client.app.state.session_factory() as session:
        return (
            session.execute(select(PredictionLog).where(PredictionLog.shadow_of.is_not(None))).scalars().all()
        )


def shadow_report(client, expected: int):
    def ready():
        report = client.get("/v1/models/credit/monitoring").json()
        return report if (report["shadow"] or {}).get("shadow", {}).get("n", 0) >= expected else None

    return wait_for(ready, message=f"shadow did not receive {expected} mirrored rows")


def test_shadow_gets_a_copy_of_traffic_and_never_answers(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("bad")  # fails the gate, and that is fine for a shadow
    assert promote(client, 2, "canary").status_code == 409
    assert promote(client, 2, "shadow").status_code == 200

    seen = send_traffic(client, data["live"], n=120)
    assert set(seen) == {1}  # every caller was answered by production

    report = shadow_report(client, 120)
    shadow = report["shadow"]
    assert shadow["version"] == 2 and shadow["shadow"]["n"] == 120 and shadow["shadow"]["errors"] == 0
    assert report["versions"]["2"]["stage"] == "shadow"

    rows = shadow_rows(client)
    assert len(rows) == 120 and {r.version for r in rows} == {2}
    assert all(r.label is None for r in rows)  # a shadow row is scored through the production row's label
    assert shadow["shadow"]["labelled"] == 120

    # the "bad" model predicts the opposite class, so it almost never agrees with production
    assert shadow["agreement_rate"] < 0.2
    assert "modelgate_shadow_requests_total" in client.get("/metrics").text


def test_feedback_scores_the_shadow_and_the_assessment_says_not_ready(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("bad")
    promote(client, 2, "shadow")
    live = data["live"].iloc[:150]
    items = []
    for i, (_, row) in enumerate(live.iterrows()):
        body = client.post(
            "/v1/models/credit/predict",
            json={"instances": [[float(row[f]) for f in FEATURES]], "routing_key": f"u{i}"},
        ).json()
        items.append({"request_id": body["request_ids"][0], "label": int(row["target"])})
    shadow_report(client, 150)
    client.app.state.writer.flush()
    assert client.post("/v1/feedback", json={"items": items}).json()["updated"] == 150

    report = client.post("/v1/admin/monitor/run").json()["credit"]
    shadow = report["shadow"]
    assert (
        shadow["shadow"]["labelled"] == 150
        and shadow["shadow"]["score"] < 0.4 < shadow["production"]["score"]
    )
    assert shadow["assessment"]["verdict"] == "not_ready" and "accuracy" in shadow["assessment"]["reasons"][0]
    assert report["action"] is None  # the monitor reports on a shadow, it never acts on one
    stages = {v["version"]: v["stage"] for v in client.get("/v1/models").json()["models"]["credit"]}
    assert stages == {1: "production", 2: "shadow"}


def test_identical_shadow_agrees_and_becomes_ready_for_canary(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("good")
    assert promote(client, 2, "shadow", weight=0.5).status_code == 200
    live = data["live"].iloc[:300]
    items = []
    for i, (_, row) in enumerate(live.iterrows()):
        body = client.post(
            "/v1/models/credit/predict",
            json={"instances": [[float(row[f]) for f in FEATURES]], "routing_key": f"u{i}"},
        ).json()
        items.append({"request_id": body["request_ids"][0], "label": int(row["target"])})
    report = shadow_report(client, 100)
    mirrored = report["shadow"]["shadow"]["n"]
    assert 100 <= mirrored <= 200  # a 50% sample of 300 requests
    client.post("/v1/feedback", json={"items": items})
    shadow = client.get("/v1/models/credit/monitoring").json()["shadow"]
    assert shadow["agreement_rate"] == 1.0
    assert shadow["assessment"]["verdict"] == "ready_for_canary"

    # stopping the shadow stops the mirroring
    assert promote(client, 2, "staging").status_code == 200
    send_traffic(client, data["live"], n=30, label=False)
    time.sleep(0.3)
    assert len(shadow_rows(client)) == mirrored


def test_a_failing_shadow_never_hurts_production(client, register, data):
    register("good")
    promote(client, 1, "production")
    register("good")
    promote(client, 2, "shadow")

    def explode(_matrix):
        raise RuntimeError("shadow model is broken")

    client.app.state.registry.peek("credit", 2).batcher._predict_fn = explode
    assert set(send_traffic(client, data["live"], n=60, label=False)) == {1}
    report = shadow_report(client, 60)
    assert report["shadow"]["shadow"]["error_rate"] == 1.0
    assert report["shadow"]["assessment"]["verdict"] == "not_ready"
    assert report["versions"]["1"]["traffic"]["errors"] == 0


def test_shadow_rules(client, register, data):
    register("good")
    assert promote(client, 1, "shadow").status_code == 400  # nothing to mirror yet
    promote(client, 1, "production")
    assert promote(client, 1, "shadow").status_code == 400  # production cannot shadow itself
    assert promote(client, 1, "staging").status_code == 400
    other = upload(client, data, dump(data["good"]), with_data=False, feature_names=FEATURES[::-1])
    assert other.status_code == 201
    mismatch = promote(client, 2, "shadow")
    assert mismatch.status_code == 400 and "same features" in mismatch.json()["detail"]


# ------------------------------------------------------------------ Redis shared state


@pytest.fixture(scope="module")
def redis_url():
    """A real Redis: MODELGATE_TEST_REDIS_URL, or a throwaway local server if redis-server is installed."""
    configured = os.getenv("MODELGATE_TEST_REDIS_URL")
    if configured:
        yield configured
        return
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.skip("no Redis available: set MODELGATE_TEST_REDIS_URL or install redis-server")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [binary, "--port", str(port), "--save", "", "--appendonly", "no", "--bind", "127.0.0.1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        import redis

        client = redis.from_url(f"redis://127.0.0.1:{port}/0")
        wait_for(lambda: _ping(client), message="redis-server did not start")
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        process.terminate()
        process.wait(timeout=5)


def _ping(client) -> bool:
    try:
        return bool(client.ping())
    except Exception:
        return False


@pytest.fixture
def replicas(settings, redis_url, data):
    """Two app instances sharing one database and one Redis, like two replicas behind a load balancer."""
    import redis

    redis.from_url(redis_url).flushdb()
    shared = replace(
        settings,
        auth_enabled=True,
        admin_key=ADMIN,
        redis_url=redis_url,
        rate_limit_rps=0,
        rate_limit_burst=4,
        key_cache_ttl_s=300,
    )
    with TestClient(create_app(shared)) as a, TestClient(create_app(shared)) as b:
        for app in (a.app, b.app):
            app.state.registry._route_ttl_s = (
                300  # only a pub/sub message can refresh the caches in this test
            )
        headers = {"X-API-Key": ADMIN}
        assert upload(a, data, dump(data["good"]), headers=headers).status_code == 201
        assert promote(a, 1, "production", headers=headers).status_code == 200
        time.sleep(0.3)  # let both subscribers connect
        yield a, b


def new_key(client, role="client", **extra) -> tuple[int, str]:
    body = client.post(
        "/v1/admin/keys", json={"name": f"{role}-key", "role": role, **extra}, headers={"X-API-Key": ADMIN}
    ).json()
    return body["id"], body["key"]


def call(client, key):
    return client.post(
        "/v1/models/credit/predict",
        json={"instances": [[0.1, -0.2, 0.3, 0.4, -0.5]]},
        headers={"X-API-Key": key},
    )


def test_rate_limit_is_shared_between_replicas(replicas):
    a, b = replicas
    _, key = new_key(a, rate_limit_rps=1)  # with the fixture's burst of 4
    codes = [call(client, key).status_code for client in (a, b) * 4]  # alternate between the replicas
    # Separate limiters would allow all 8 (4 each). One shared bucket allows the burst of 4, plus at
    # most one token that refills while the test runs.
    assert codes[:4] == [200] * 4
    assert codes.count(200) <= 5 and codes.count(429) >= 3
    assert int(call(b, key).headers["retry-after"]) >= 1


def test_revoking_a_key_on_one_replica_locks_it_out_of_the_other_at_once(replicas):
    a, b = replicas
    key_id, key = new_key(a)
    assert (
        call(a, key).status_code == 200 and call(b, key).status_code == 200
    )  # b now has the key cached for 300 s
    assert a.delete(f"/v1/admin/keys/{key_id}", headers={"X-API-Key": ADMIN}).status_code == 200
    wait_for(
        lambda: call(b, key).status_code == 401, timeout=3, message="replica b kept accepting a revoked key"
    )


def test_a_promotion_on_one_replica_changes_routing_on_the_other_at_once(replicas, data):
    a, b = replicas
    headers = {"X-API-Key": ADMIN}
    assert call(b, ADMIN).json()["version"] == 1  # b caches the route for 300 s
    assert upload(a, data, dump(data["good"]), headers=headers).status_code == 201
    assert promote(a, 2, "production", headers=headers).status_code == 200
    wait_for(lambda: call(b, ADMIN).json()["version"] == 2, timeout=3, message="replica b kept routing to v1")
    assert b.get("/readyz").json()["redis"] == "ok"


def test_only_one_replica_holds_the_monitor_lease(redis_url, settings):
    import redis

    redis.from_url(redis_url).flushdb()
    config = replace(settings, redis_url=redis_url)
    first, second = SharedState(config, Metrics()), SharedState(config, Metrics())
    assert first.hold_lease(30) is True
    assert second.hold_lease(30) is False
    assert first.hold_lease(30) is True  # the holder renews
    asyncio.run(first.aclose())  # a clean shutdown hands the lease over
    assert second.hold_lease(30) is True
    asyncio.run(second.aclose())

    expiring, waiting = SharedState(config, Metrics()), SharedState(config, Metrics())
    assert expiring.hold_lease(0.2) is True and waiting.hold_lease(30) is False
    time.sleep(0.3)  # the holder crashed without releasing
    assert waiting.hold_lease(30) is True


def test_shared_bucket_refills_at_the_configured_rate(redis_url, settings):
    import redis

    redis.from_url(redis_url).flushdb()

    async def scenario():
        shared = SharedState(replace(settings, redis_url=redis_url), Metrics())
        first = [await shared.rate_limit("k", rps=5, burst=2) for _ in range(3)]
        await asyncio.sleep(0.45)  # two tokens come back at 5 per second
        second = [await shared.rate_limit("k", rps=5, burst=2) for _ in range(3)]
        await shared.aclose()
        return first, second

    first, second = asyncio.run(scenario())
    assert first[:2] == [None, None] and 0 < first[2] <= 0.2
    assert second[:2] == [None, None] and second[2] is not None


def test_serving_survives_redis_being_down(settings, data):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"redis://127.0.0.1:{probe.getsockname()[1]}/0"
    config = replace(
        settings, auth_enabled=True, admin_key=ADMIN, redis_url=dead, rate_limit_rps=1, rate_limit_burst=3
    )
    with TestClient(create_app(config)) as client:
        headers = {"X-API-Key": ADMIN}
        assert upload(client, data, dump(data["good"]), headers=headers).status_code == 201
        assert promote(client, 1, "production", headers=headers).status_code == 200
        codes = [call(client, ADMIN).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]  # the local limiter took over
        assert client.get("/readyz").json() == {"status": "ready", "redis": "unreachable"}
        assert (
            client.app.state.shared.hold_lease(30) is False
        )  # no lease without Redis, so no automatic actions
        assert "modelgate_redis_errors_total" in client.get("/metrics", headers=headers).text


# ------------------------------------------------------------------ NLI hallucination check


def build_toy_nli_model(directory) -> str:
    """A stand-in NLI model with the same files and tensor layout as a real export.

    It is not a language model: each word carries a fixed vote for contradiction, entailment or
    neutral, and the votes are summed. That is enough to test tokenising premise/hypothesis pairs,
    batching, padding, label mapping, thresholds and how sentence verdicts are combined.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.normalizers import Lowercase
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    votes = {  # contradiction, entailment, neutral
        "[PAD]": (0, 0, 0),
        "[UNK]": (0, 0, 0.2),
        "[CLS]": (0, 0, 0),
        "[SEP]": (0, 0, 0),
        "lasts": (0, 4, 0),
        "covers": (0, 4, 0),
        "never": (30, 0, 0),
        "worldwide": (0, 0, 30),
    }
    vocab = {word: i for i, word in enumerate(votes)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = Lowercase()
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "config.json").write_text(
        json.dumps({"id2label": {"0": "CONTRADICTION", "1": "ENTAILMENT", "2": "NEUTRAL"}})
    )

    table = numpy_helper.from_array(np.asarray(list(votes.values()), dtype=np.float32), "table")
    axes = numpy_helper.from_array(np.asarray([2], dtype=np.int64), "axes")
    sum_axes = numpy_helper.from_array(np.asarray([1], dtype=np.int64), "sum_axes")
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["table", "input_ids"], ["embedded"]),
            helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["mask", "axes"], ["mask3"]),
            helper.make_node("Mul", ["embedded", "mask3"], ["masked"]),
            helper.make_node("ReduceSum", ["masked", "sum_axes"], ["logits"], keepdims=0),
        ],
        "toy_nli",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [None, None]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [None, None]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 3])],
        [table, axes, sum_axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    (directory / "model.onnx").write_bytes(model.SerializeToString())
    return str(directory)


WARRANTY = ["The warranty lasts 24 months and covers the battery."]


def test_nli_checker_gives_each_sentence_a_verdict(tmp_path):
    from modelgate.nli import NliChecker, NliUnavailable

    checker = NliChecker(build_toy_nli_model(tmp_path / "nli"))
    result = checker.check(
        "The warranty lasts 24 months. It never covers the battery. Shipping is free worldwide. It lasts 60 months.",
        WARRANTY,
    )
    verdicts = [s["verdict"] for s in result["sentences"]]
    assert verdicts == ["supported", "contradicted", "unsupported", "unsupported"]
    assert result["method"] == "nli" and result["score"] == 0.25
    assert result["contradicted"] == ["It never covers the battery."]
    assert result["sentences"][3]["numbers_not_in_context"] == [
        "60"
    ]  # entailed by the toy model, but 60 is invented
    assert all(0 <= s["entailment"] <= 1 and 0 <= s["contradiction"] <= 1 for s in result["sentences"])

    long_passage = " ".join(f"Sentence number {i} talks about something else." for i in range(60))
    assert len(checker._premises([long_passage])) > 10  # long context is cut into overlapping windows
    assert checker.check("", WARRANTY)["score"] == 1.0
    with pytest.raises(NliUnavailable, match="missing"):
        NliChecker(tmp_path / "empty")


def test_llm_version_with_nli_judge(settings, tmp_path):
    config = {
        "provider": "mock",
        "judge": "nli",
        "mock_responses": {
            "how long": "The warranty lasts 24 months.",
            "battery": "The warranty never covers the battery.",
        },
    }
    with TestClient(
        create_app(replace(settings, nli_model_dir=build_toy_nli_model(tmp_path / "nli")))
    ) as client:
        assert client.post("/v1/models/bot/llm-versions", json=config).status_code == 201
        promote(client, 1, "production", name="bot")
        good = client.post(
            "/v1/models/bot/generate", json={"prompt": "How long?", "context": WARRANTY}
        ).json()
        assert good["hallucination_check"]["method"] == "nli" and good["flagged"] is False
        bad = client.post("/v1/models/bot/generate", json={"prompt": "Battery?", "context": WARRANTY}).json()
        assert bad["flagged"] is True and bad["hallucination_check"]["contradicted"]
        # the lexical check alone would have passed this answer: every word of it is in the context
        from modelgate.monitoring.groundedness import score_groundedness

        assert score_groundedness("The warranty covers the battery never.", WARRANTY)["score"] == 1.0


def test_nli_judge_needs_a_configured_model(settings, tmp_path):
    config = {"provider": "mock", "judge": "nli"}
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/models/bot/llm-versions", json=config)
        assert response.status_code == 400 and "MODELGATE_NLI_MODEL_DIR" in response.json()["detail"]
    with TestClient(create_app(replace(settings, nli_model_dir=str(tmp_path / "nothing-here")))) as client:
        assert client.get("/healthz").status_code == 200  # a missing optional model does not stop the server
        assert client.post("/v1/models/bot/llm-versions", json=config).status_code == 400

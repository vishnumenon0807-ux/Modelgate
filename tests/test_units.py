from __future__ import annotations

import asyncio

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from modelgate.batching import DynamicBatcher
from modelgate.config import Settings
from modelgate.llm import MockProvider
from modelgate.monitor import analyse_canary
from modelgate.monitoring import drift, evaluation
from modelgate.monitoring.groundedness import consistency_score, judge_groundedness, score_groundedness
from modelgate.registry import RoutingTable

from .conftest import FEATURES

# ------------------------------------------------------------------ drift


def test_psi_is_near_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    reference = drift.build_feature_reference(rng.normal(size=(5000, 1)), ["x"])
    same = drift.feature_drift(reference, rng.normal(size=(1000, 1)), ["x"])
    shifted = drift.feature_drift(reference, rng.normal(loc=1.5, size=(1000, 1)), ["x"])
    assert same["x"]["psi"] < 0.05 and same["x"]["status"] == "ok"
    assert shifted["x"]["psi"] > 0.25 and shifted["x"]["status"] == "alert"
    assert shifted["x"]["ks_pvalue"] < 1e-6


def test_constant_feature_does_not_break_the_reference():
    reference = drift.build_feature_reference(np.ones((100, 1)), ["x"])
    report = drift.feature_drift(reference, np.ones((60, 1)), ["x"])
    assert report["x"]["psi"] == 0.0


def test_prediction_drift_on_class_proportions():
    reference = drift.build_prediction_reference(np.array([0] * 500 + [1] * 500), "classification")
    assert drift.prediction_drift(reference, [0, 1] * 100)["status"] == "ok"
    assert drift.prediction_drift(reference, [1] * 200)["status"] == "alert"


# ------------------------------------------------------------------ evaluation


def test_overfit_tree_fails_the_gate_and_good_model_passes(data):
    Xt, yt = data["train"][FEATURES].to_numpy(), data["train"]["target"].to_numpy()
    Xe, ye = data["eval"][FEATURES].to_numpy(), data["eval"]["target"].to_numpy()
    tree = {"holdout": evaluation.evaluate_holdout(data["overfit"], "classification", Xe, ye, Xt, yt)}
    good = {"holdout": evaluation.evaluate_holdout(data["good"], "classification", Xe, ye, Xt, yt)}
    assert tree["holdout"]["generalisation_gap"] > 0.10
    assert any("overfitting" in f for f in evaluation.gate_check(tree, 0.7, 0.10, 0.2))
    assert evaluation.gate_check(good, 0.7, 0.10, 0.2) == []
    assert "high variance" in evaluation.diagnose(tree, 0.7, 0.10)
    assert "balanced" in evaluation.diagnose(good, 0.7, 0.10)


def test_bias_variance_ranks_a_tree_as_higher_variance_than_logistic_regression(data):
    Xt, yt = data["train"][FEATURES].to_numpy(), data["train"]["target"].to_numpy()
    Xe, ye = data["eval"][FEATURES].to_numpy(), data["eval"]["target"].to_numpy()
    tree = evaluation.bias_variance(
        DecisionTreeClassifier(random_state=0), "classification", Xt, yt, Xe, ye, rounds=8
    )
    logreg = evaluation.bias_variance(
        LogisticRegression(max_iter=1000), "classification", Xt, yt, Xe, ye, rounds=8
    )
    assert tree["variance"] > logreg["variance"] * 2
    assert 0 <= logreg["bias"] <= 1


def test_squared_loss_decomposition_adds_up():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.5, size=600)
    result = evaluation.bias_variance(
        LinearRegression(), "regression", X[:400], y[:400], X[400:], y[400:], rounds=10
    )
    assert result["expected_loss"] == pytest.approx(result["bias"] + result["variance"], rel=1e-3)


def test_fairness_reports_a_gap_when_one_group_is_never_selected():
    y_true = np.array([1, 0] * 100)
    groups = np.array(["A"] * 100 + ["B"] * 100)
    y_pred = y_true.copy()
    y_pred[100:] = 0  # group B never gets the positive outcome
    report = evaluation.fairness(y_true, y_pred, groups)
    assert report["demographic_parity_difference"] == pytest.approx(0.5)
    assert report["equal_opportunity_difference"] == pytest.approx(1.0)
    failures = evaluation.gate_check(
        {"holdout": {"primary": {"metric": "accuracy", "value": 0.9}}, "fairness": report}, 0.7, 0.15, 0.2
    )
    assert len(failures) == 2


# ------------------------------------------------------------------ hallucination checks

CONTEXT = [
    "The Companies Act 2013 received presidential assent on 29 August 2013.",
    "Section 149 requires every listed public company to have at least one third of its directors as independent directors.",
]


def test_grounded_answer_scores_one():
    result = score_groundedness(
        "The Companies Act 2013 received presidential assent on 29 August 2013.", CONTEXT
    )
    assert result["score"] == 1.0 and result["unsupported"] == []


def test_invented_number_and_off_context_claim_are_flagged():
    answer = (
        "Section 149 requires listed public companies to have independent directors. "
        "The penalty for non-compliance is a fine of 750000 rupees. "
        "Most startups in Bengaluru ignore this rule entirely."
    )
    result = score_groundedness(answer, CONTEXT)
    assert len(result["unsupported"]) == 2
    assert result["score"] == pytest.approx(1 / 3, abs=0.01)
    assert result["sentences"][1]["numbers_not_in_context"] == ["750000"]


def test_consistency_score_is_high_for_agreeing_samples_and_low_otherwise():
    assert consistency_score(["Paris is the capital of France."] * 3) == 1.0
    assert (
        consistency_score(
            ["The answer is Paris.", "It was founded in 1802 by monks.", "Nobody knows for sure."]
        )
        < 0.2
    )


def test_llm_judge_parses_reply_and_rejects_garbage():
    answer = "First claim. Second claim."
    good = MockProvider({"mock_default": 'Here you go: {"unsupported": ["Second claim."]}'})
    result = asyncio.run(judge_groundedness(good, answer, CONTEXT))
    assert result["score"] == 0.5 and result["method"] == "llm_judge"
    with pytest.raises(ValueError):
        asyncio.run(judge_groundedness(MockProvider({"mock_default": "no idea"}), answer, CONTEXT))


# ------------------------------------------------------------------ batching


def test_concurrent_requests_are_merged_and_results_go_back_to_the_right_caller():
    calls: list[int] = []

    def predict(matrix: np.ndarray):
        calls.append(len(matrix))
        return (matrix[:, 0] * 2).tolist(), None

    async def scenario():
        batcher = DynamicBatcher(predict, max_batch_size=64, max_wait_ms=20, max_concurrent_batches=1)
        results = await asyncio.gather(*(batcher.submit([[float(i)], [float(i) + 0.5]]) for i in range(40)))
        await batcher.aclose()
        return results

    results = asyncio.run(scenario())
    for i, (predictions, confidences) in enumerate(results):
        assert predictions == [i * 2.0, i * 2.0 + 1.0]
        assert confidences is None
    assert sum(calls) == 80
    assert len(calls) < 10  # 40 requests collapsed into a handful of model calls


def test_batch_size_one_disables_merging():
    calls: list[int] = []

    def predict(matrix: np.ndarray):
        calls.append(len(matrix))
        return matrix[:, 0].tolist(), None

    async def scenario():
        batcher = DynamicBatcher(predict, max_batch_size=1, max_wait_ms=0)
        await asyncio.gather(*(batcher.submit([[1.0]]) for _ in range(10)))
        await batcher.aclose()

    asyncio.run(scenario())
    assert calls == [1] * 10


def test_a_failing_batch_fails_every_caller_in_it_and_the_batcher_keeps_working():
    state = {"fail": True}

    def predict(matrix: np.ndarray):
        if state["fail"]:
            raise RuntimeError("boom")
        return matrix[:, 0].tolist(), None

    async def scenario():
        batcher = DynamicBatcher(predict, max_wait_ms=10)
        failed = await asyncio.gather(*(batcher.submit([[1.0]]) for _ in range(5)), return_exceptions=True)
        state["fail"] = False
        ok = await batcher.submit([[7.0]])
        await batcher.aclose()
        return failed, ok

    failed, ok = asyncio.run(scenario())
    assert all(isinstance(f, RuntimeError) for f in failed)
    assert ok == ([7.0], None)


# ------------------------------------------------------------------ routing and canary analysis


def test_routing_is_sticky_per_key_and_close_to_the_weight():
    table = RoutingTable(kind="tabular", production=1, canary=2, canary_weight=0.2)
    picks = [table.choose(f"user-{i}") for i in range(5000)]
    assert picks == [table.choose(f"user-{i}") for i in range(5000)]
    assert 0.17 < picks.count(2) / len(picks) < 0.23
    assert RoutingTable("tabular", 1, None, 0.0).choose("anyone") == 1


def _stats(**overrides):
    base = {
        "n": 500,
        "error_rate": 0.0,
        "p95_ms": 10.0,
        "labelled": 200,
        "score": 0.85,
        "score_metric": "accuracy",
    }
    return {**base, **overrides}


def test_canary_decisions():
    s = Settings(canary_min_requests=100, canary_steps=(0.1, 0.25, 0.5))
    assert analyse_canary(_stats(), _stats(n=20), 0.1, s).action == "wait"
    advance = analyse_canary(_stats(), _stats(), 0.1, s)
    assert advance.action == "advance" and advance.next_weight == 0.25
    assert analyse_canary(_stats(), _stats(), 0.5, s).action == "promote"
    assert analyse_canary(_stats(), _stats(score=0.70), 0.1, s).action == "rollback"
    assert analyse_canary(_stats(), _stats(error_rate=0.10), 0.1, s).action == "rollback"
    assert analyse_canary(_stats(), _stats(p95_ms=80.0), 0.1, s).action == "rollback"
    assert analyse_canary(_stats(flagged_rate=0.05), _stats(flagged_rate=0.40), 0.1, s).action == "rollback"

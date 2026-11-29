"""End to end walk-through against a running server.

    python scripts/train_example.py
    export MODELGATE_ADMIN_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
    MODELGATE_MONITOR_INTERVAL_S=0 MODELGATE_CANARY_MIN_REQUESTS=150 MODELGATE_RATE_LIMIT_RPS=0 uvicorn modelgate.main:app
    python scripts/demo.py            # in a second terminal with the same MODELGATE_ADMIN_KEY

The monitor loop is switched off above so the demo can trigger each cycle itself and print
what the monitor decided. Use a fresh database (delete modelgate.db) before running it again.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
from pathlib import Path

import httpx
import joblib
import pandas as pd
import skops.io as sio

OUT = Path(__file__).resolve().parent.parent / "examples" / "out"
MODEL = "credit-risk"


def step(title: str) -> None:
    print(f"\n=== {title}")


def key_header(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


async def register(client: httpx.AsyncClient, artifact: str, metadata: dict) -> dict:
    files = {
        "artifact": (artifact, (OUT / artifact).read_bytes(), "application/octet-stream"),
        "train_data": ("train.csv", (OUT / "train.csv").read_bytes(), "text/csv"),
        "eval_data": ("eval.csv", (OUT / "eval.csv").read_bytes(), "text/csv"),
    }
    response = await client.post(
        f"/v1/models/{MODEL}/versions", files=files, data={"metadata": json.dumps(metadata)}
    )
    response.raise_for_status()
    body = response.json()
    report = body["evaluation"]
    print(
        f"registered v{body['version']} from {artifact} (format {body['artifact_format']}, by {body['created_by']})"
    )
    print(
        f"  holdout: {report['holdout']['metrics']}  train/holdout gap: {report['holdout']['generalisation_gap']}"
    )
    print(f"  bias-variance: {report.get('bias_variance')}")
    fair = report.get("fairness", {})
    print(
        f"  fairness: parity diff {fair.get('demographic_parity_difference')}, "
        f"equal opportunity diff {fair.get('equal_opportunity_difference')}"
    )
    print(f"  diagnosis: {report['diagnosis']}")
    return body


async def promote(client: httpx.AsyncClient, version: int, stage: str, **extra) -> None:
    response = await client.post(
        f"/v1/models/{MODEL}/versions/{version}/promote", json={"stage": stage, **extra}
    )
    if response.status_code == 409:
        print(f"v{version} -> {stage}: BLOCKED by the gate: {response.json()['detail']['failures']}")
    else:
        response.raise_for_status()
        print(f"v{version} -> {stage} (weight {response.json()['traffic_weight']})")


async def traffic(
    client: httpx.AsyncClient, keys: dict, live: pd.DataFrame, features: list[str], n: int, shift=0.0
):
    """Send n single-row requests with the client key, then post the true labels with the labeler key."""
    rows = live.sample(n=n, replace=True, random_state=n)
    semaphore = asyncio.Semaphore(32)
    seen: dict[int, int] = {}
    feedback = []

    async def one(i: int, row: pd.Series) -> None:
        values = [float(row[f]) for f in features]
        values[0] += shift
        async with semaphore:
            response = await client.post(
                f"/v1/models/{MODEL}/predict",
                json={"instances": [values], "routing_key": f"u{i}-{n}-{shift}"},
                headers=key_header(keys["client"]),
            )
        response.raise_for_status()
        body = response.json()
        seen[body["version"]] = seen.get(body["version"], 0) + 1
        feedback.append({"request_id": body["request_ids"][0], "label": int(row["target"])})

    await asyncio.gather(*(one(i, row) for i, (_, row) in enumerate(rows.iterrows())))
    response = await client.post(
        "/v1/feedback", json={"items": feedback}, headers=key_header(keys["labeler"])
    )
    response.raise_for_status()
    print(f"  sent {n} requests, served by {dict(sorted(seen.items()))}")
    return seen


async def monitor(client: httpx.AsyncClient) -> dict:
    response = await client.post("/v1/admin/monitor/run")
    response.raise_for_status()
    report = response.json().get(MODEL, {})
    for version, entry in report.get("versions", {}).items():
        perf, drift = entry.get("performance", {}), entry.get("drift", {})
        print(
            f"  v{version} [{entry['stage']}] live {perf.get('metric')}={perf.get('live')} "
            f"baseline={perf.get('baseline')} ({perf.get('status')}), drift={drift.get('status')} "
            f"{drift.get('drifted_features') or ''}"
        )
    if report.get("action"):
        action = report["action"]
        print(f"  monitor action: {action['action']} v{action['version']}: {action['reasons']}")
    return report


async def main(url: str, admin_key: str) -> None:
    metadata = json.loads((OUT / "metadata.json").read_text())
    features = metadata["feature_names"]
    live = pd.read_csv(OUT / "live.csv")
    async with httpx.AsyncClient(base_url=url, headers=key_header(admin_key), timeout=180) as client:
        step("0. Create one key per job, each with the least access it needs")
        keys = {}
        for role in ("client", "labeler", "viewer"):
            body = {"name": f"demo-{role}", "role": role, "models": [MODEL]}
            response = await client.post("/v1/admin/keys", json=body)
            response.raise_for_status()
            keys[role] = response.json()["key"]
            print(f"  {role:8s} key {response.json()['prefix']}... limited to model {MODEL}")

        step("1. Register the baseline and put it in production")
        await register(client, "v1_logreg.skops", metadata)
        await promote(client, 1, "production")

        step("2. An overfit model is stopped before it gets traffic")
        await register(client, "v2_tree.skops", metadata)
        await promote(client, 2, "canary")

        step("3. A better model goes out as a canary and is promoted step by step")
        await register(client, "v3_forest.skops", metadata)
        await promote(client, 3, "canary", weight=0.25)
        for _ in range(3):
            await traffic(client, keys, live, features, 900)
            report = await monitor(client)
            if (report.get("action") or {}).get("action") == "promote":
                break

        step("4. A broken release is forced past the gate and caught on live traffic")
        await register(client, "v4_broken.skops", metadata)
        await promote(client, 4, "canary")
        await promote(client, 4, "canary", weight=0.25, force=True)
        await traffic(client, keys, live, features, 900)
        await monitor(client)

        step("5. Input drift is detected without any labels")
        await traffic(client, keys, live, features, 600, shift=3.0)
        await monitor(client)

        step("6. An LLM version has every answer checked against its context")
        llm = "support-bot"
        config = {
            "provider": "mock",
            "mock_responses": {
                "how long": "The warranty on the X200 laptop lasts 24 months.",
                "water": "The warranty lasts 60 months. It also covers water damage and theft worldwide.",
            },
        }
        (await client.post(f"/v1/models/{llm}/llm-versions", json=config)).raise_for_status()
        (
            await client.post(f"/v1/models/{llm}/versions/1/promote", json={"stage": "production"})
        ).raise_for_status()
        context = ["The warranty on the X200 laptop lasts 24 months and covers the battery."]
        for question in ("How long is the warranty?", "Does it cover water damage?"):
            body = (
                await client.post(f"/v1/models/{llm}/generate", json={"prompt": question, "context": context})
            ).json()
            print(f"  Q: {question}\n  A: {body['output']}")
            print(
                f"     groundedness {body['hallucination_check']['score']}, flagged={body['flagged']}, "
                f"unsupported={body['hallucination_check']['unsupported']}"
            )

        step("7. Security checks")
        row = [float(v) for v in live[features].iloc[0]]
        anonymous = httpx.AsyncClient(base_url=url, timeout=60)
        checks = [
            ("no key", await anonymous.post(f"/v1/models/{MODEL}/predict", json={"instances": [row]})),
            (
                "wrong key",
                await anonymous.post(
                    f"/v1/models/{MODEL}/predict", json={"instances": [row]}, headers=key_header("mg_guess")
                ),
            ),
            (
                "client key on another model",
                await anonymous.post(
                    f"/v1/models/{llm}/generate", json={"prompt": "hi"}, headers=key_header(keys["client"])
                ),
            ),
            (
                "client key tries to roll back",
                await anonymous.post(f"/v1/models/{MODEL}/rollback", headers=key_header(keys["client"])),
            ),
            (
                "client key posts labels",
                await anonymous.post(
                    "/v1/feedback",
                    json={"items": [{"request_id": "x", "label": 1}]},
                    headers=key_header(keys["client"]),
                ),
            ),
            (
                "viewer key tries to predict",
                await anonymous.post(
                    f"/v1/models/{MODEL}/predict",
                    json={"instances": [row]},
                    headers=key_header(keys["viewer"]),
                ),
            ),
        ]
        pickle_bytes = io.BytesIO()
        joblib.dump(sio.load(OUT / "v1_logreg.skops"), pickle_bytes)
        files = {"artifact": ("model.joblib", pickle_bytes.getvalue(), "application/octet-stream")}
        checks.append(
            (
                "pickle upload",
                await client.post(
                    f"/v1/models/{MODEL}/versions", files=files, data={"metadata": json.dumps(metadata)}
                ),
            )
        )
        await anonymous.aclose()
        for label, response in checks:
            print(f"  {label:32s} -> HTTP {response.status_code}")

        if (OUT / "v5_forest.onnx").exists():
            step("8. An ONNX export of the forest runs as a shadow: it sees real traffic and answers nobody")
            body = await register(client, "v5_forest.onnx", metadata)
            await promote(client, body["version"], "shadow")
            seen = await traffic(client, keys, live, features, 600)
            await asyncio.sleep(1.0)  # mirrored requests are written just after the real ones
            report = (await client.get(f"/v1/models/{MODEL}/monitoring")).json()
            shadow = report["shadow"]
            print(
                f"  callers were answered by {dict(sorted(seen.items()))}, never by the shadow v{shadow['version']}"
            )
            print(
                f"  shadow handled {shadow['shadow']['n']} mirrored requests, agrees with production on "
                f"{100 * shadow['agreement_rate']:.1f}% of them"
            )
            print(
                f"  p95 latency: production {shadow['production']['p95_ms']} ms, shadow {shadow['shadow']['p95_ms']} ms; "
                f"live accuracy: production {shadow['production'].get('score')}, shadow {shadow['shadow'].get('score')}"
            )
            print(
                f"  assessment: {shadow['assessment']['verdict']} ({'; '.join(shadow['assessment']['reasons'])})"
            )

        step("Event log")
        events = (await client.get(f"/v1/models/{MODEL}/events")).json()["events"]
        for event in reversed(events):
            print(f"  {event['time'][11:19]} v{event['version']} {event['type']} by {event['actor']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--api-key", default=os.getenv("MODELGATE_ADMIN_KEY"), help="defaults to $MODELGATE_ADMIN_KEY"
    )
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("pass --api-key or set MODELGATE_ADMIN_KEY to the server's admin key")
    asyncio.run(main(args.url, args.api_key))

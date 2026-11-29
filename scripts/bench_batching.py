"""Benchmark the dynamic batcher on its own, with no HTTP layer in the way.

Runs the example forest behind the batcher with many concurrent callers, once with batching
switched off and once with it on. This isolates what batching buys from what the web server
and the load generator cost.

    python scripts/bench_batching.py --callers 64 --requests 4000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio

from modelgate.batching import DynamicBatcher
from modelgate.registry import _predict_fn

OUT = Path(__file__).resolve().parent.parent / "examples" / "out"


async def run(label: str, predict, rows: list, total: int, callers: int, **batcher_args) -> None:
    sizes: list[int] = []
    executor = ThreadPoolExecutor(max_workers=2)
    batcher = DynamicBatcher(predict, executor=executor, on_batch=sizes.append, **batcher_args)
    latencies: list[float] = []
    counter = iter(range(total))

    async def caller() -> None:
        for i in counter:
            started = time.perf_counter()
            await batcher.submit([rows[i % len(rows)]])
            latencies.append((time.perf_counter() - started) * 1000)

    started = time.perf_counter()
    await asyncio.gather(*(caller() for _ in range(callers)))
    elapsed = time.perf_counter() - started
    await batcher.aclose()
    executor.shutdown()
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(
        f"{label:28s} {total / elapsed:8,.0f} req/s   p50 {p50:6.1f} ms   p95 {p95:6.1f} ms   p99 {p99:6.1f} ms   "
        f"rows per model call {np.mean(sizes):5.1f}"
    )


async def main(total: int, callers: int) -> None:
    features = json.loads((OUT / "metadata.json").read_text())["feature_names"]
    rows = pd.read_csv(OUT / "live.csv")[features].to_numpy().tolist()
    model = sio.load(OUT / "v3_forest.skops", trusted=["sklearn.tree._tree.Tree"])
    predict = _predict_fn(model, "classification", features)
    off = {"max_batch_size": 1, "max_wait_ms": 0, "max_concurrent_batches": 2}
    on = {"max_batch_size": 64, "max_wait_ms": 5, "max_concurrent_batches": 2}
    print(f"{callers} concurrent callers, {total} single-row requests, random forest with 60 trees")
    await run("sklearn, no batching", predict, rows, min(total, 4000), callers, **off)
    await run("sklearn, batching (64, 5 ms)", predict, rows, total, callers, **on)
    if (OUT / "v5_forest.onnx").exists():
        from modelgate.onnx_backend import OnnxEstimator

        session = OnnxEstimator((OUT / "v5_forest.onnx").read_bytes(), n_features=len(features))
        await run("onnx, no batching", session.predict_with_confidence, rows, total, callers, **off)
        await run("onnx, batching (64, 5 ms)", session.predict_with_confidence, rows, total, callers, **on)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=4000)
    parser.add_argument("--callers", type=int, default=64)
    args = parser.parse_args()
    asyncio.run(main(args.requests, args.callers))

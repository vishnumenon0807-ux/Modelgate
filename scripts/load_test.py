"""Closed-loop load test for the predict endpoint.

Registers the example forest under its own model name, then keeps `--concurrency` requests
in flight until `--requests` single-row predictions are done.

    python scripts/load_test.py --requests 5000 --concurrency 64

Start the server with MODELGATE_RATE_LIMIT_RPS=0, otherwise the per-key rate limit is what you measure.
The API key is read from --api-key or the MODELGATE_ADMIN_KEY environment variable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "examples" / "out"
MODEL = "loadtest"


async def setup(client: httpx.AsyncClient, artifact: str) -> None:
    models = (await client.get("/v1/models")).json()["models"]
    if MODEL in models:
        return
    metadata = json.loads((OUT / "metadata.json").read_text())
    files = {"artifact": (artifact, (OUT / artifact).read_bytes(), "application/octet-stream")}
    response = await client.post(
        f"/v1/models/{MODEL}/versions", files=files, data={"metadata": json.dumps(metadata)}
    )
    response.raise_for_status()
    response = await client.post(
        f"/v1/models/{MODEL}/versions/1/promote", json={"stage": "production", "force": True}
    )
    response.raise_for_status()


class RawConnection:
    """Keep-alive HTTP/1.1 connection on plain asyncio streams.

    A general purpose client such as httpx spends more CPU per request than the server does,
    which makes the load generator the bottleneck. This sends prebuilt bytes and reads only
    the status line and the body length.
    """

    def __init__(self, host: str, port: int, path: str, headers: dict[str, str], tls: bool = False) -> None:
        self._host, self._port, self._tls = host, port, tls
        extra = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        self._head = (
            f"POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n{extra}"
        )
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None

    async def open(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(
            self._host, self._port, ssl=self._tls or None
        )

    async def post(self, body: bytes) -> int:
        assert self._reader is not None and self._writer is not None
        self._writer.write(self._head.encode() + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        await self._writer.drain()
        head = await self._reader.readuntil(b"\r\n\r\n")
        status = int(head[9:12])
        length = 0
        for line in head.split(b"\r\n")[1:]:
            if line[:15].lower() == b"content-length:":
                length = int(line[15:])
        if length:
            await self._reader.readexactly(length)
        return status

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


async def run(url: str, total: int, concurrency: int, api_key: str | None, artifact: str) -> None:
    global MODEL
    MODEL = "loadtest-" + artifact.rsplit(".", 1)[-1]
    live = pd.read_csv(OUT / "live.csv")
    features = json.loads((OUT / "metadata.json").read_text())["feature_names"]
    bodies = [json.dumps({"instances": [row]}).encode() for row in live[features].to_numpy().tolist()]
    headers = {"X-API-Key": api_key} if api_key else {}
    target = urlsplit(url)
    tls = target.scheme == "https"
    path = f"/v1/models/{MODEL}/predict"

    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=60) as client:
        await setup(client, artifact)
        for body in bodies[:50]:  # warm up
            await client.post(path, content=body, headers={"Content-Type": "application/json"})

        connections = [
            RawConnection(target.hostname, target.port or (443 if tls else 80), path, headers, tls)
            for _ in range(concurrency)
        ]
        await asyncio.gather(*(c.open() for c in connections))
        latencies: list[float] = []
        errors = 0
        counter = iter(range(total))

        async def worker(connection: RawConnection) -> None:
            nonlocal errors
            for i in counter:
                started = time.perf_counter()
                status = await connection.post(bodies[i % len(bodies)])
                latencies.append((time.perf_counter() - started) * 1000)
                errors += status != 200

        started = time.perf_counter()
        await asyncio.gather(*(worker(c) for c in connections))
        elapsed = time.perf_counter() - started
        for connection in connections:
            connection.close()

        metrics = (await client.get("/metrics")).text
        batches = rows_served = 0.0
        for line in metrics.splitlines():
            if line.startswith("modelgate_batch_size_count") and f'model="{MODEL}"' in line:
                batches = float(line.rsplit(" ", 1)[1])
            if line.startswith("modelgate_batch_size_sum") and f'model="{MODEL}"' in line:
                rows_served = float(line.rsplit(" ", 1)[1])

    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(f"requests {total}  concurrency {concurrency}  errors {errors}")
    if errors > total / 10:
        print(
            "many requests failed. If the server has rate limiting on, restart it with MODELGATE_RATE_LIMIT_RPS=0"
        )
    print(f"throughput {total / elapsed:,.0f} req/s")
    print(f"latency ms  p50 {p50:.1f}  p95 {p95:.1f}  p99 {p99:.1f}")
    if batches:
        print(f"mean rows per model call {rows_served / batches:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument(
        "--artifact", default="v3_forest.skops", help="file in examples/out, e.g. v5_forest.onnx"
    )
    parser.add_argument(
        "--api-key", default=os.getenv("MODELGATE_ADMIN_KEY"), help="defaults to $MODELGATE_ADMIN_KEY"
    )
    args = parser.parse_args()
    asyncio.run(run(args.url, args.requests, args.concurrency, args.api_key, args.artifact))

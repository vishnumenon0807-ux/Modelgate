"""Dynamic batching: concurrent requests for one model are merged into a single predict call.

Calling a model once per request wastes most of the time on fixed per-call overhead. The
batcher holds the first request for at most `max_wait_ms`, collects whatever else arrives,
runs one vectorised call in a worker thread and hands each caller its slice of the result.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np

PredictFn = Callable[[np.ndarray], tuple[list, list | None]]


@dataclass
class _Item:
    rows: list[list[float]]
    future: asyncio.Future


class DynamicBatcher:
    def __init__(
        self,
        predict_fn: PredictFn,
        max_batch_size: int = 64,
        max_wait_ms: float = 5.0,
        max_concurrent_batches: int = 2,
        executor: Executor | None = None,
        on_batch: Callable[[int], None] | None = None,
    ) -> None:
        self._predict_fn = predict_fn
        self._max_batch_size = max(1, max_batch_size)
        self._max_wait = max(0.0, max_wait_ms) / 1000.0
        self._max_concurrent = max(1, max_concurrent_batches)
        self._executor = executor
        self._on_batch = on_batch
        self._queue: asyncio.Queue[_Item] | None = None
        self._collector: asyncio.Task | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._running: set[asyncio.Task] = set()

    async def submit(self, rows: list[list[float]]) -> tuple[list, list | None]:
        """Queue rows for inference and wait for their predictions."""
        if self._collector is None or self._collector.done():
            self._queue = asyncio.Queue()
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
            self._collector = asyncio.create_task(self._collect())
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        assert self._queue is not None
        self._queue.put_nowait(_Item(rows, future))
        return await future

    async def _collect(self) -> None:
        assert self._queue is not None and self._semaphore is not None
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            # Waiting for a free inference slot lets the queue fill, so batches grow under load.
            await self._semaphore.acquire()
            batch = [first]
            size = len(first.rows)
            deadline = loop.time() + self._max_wait
            while size < self._max_batch_size:
                try:
                    item = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    try:
                        item = await asyncio.wait_for(self._queue.get(), remaining)
                    except asyncio.TimeoutError:
                        break
                batch.append(item)
                size += len(item.rows)
            task = asyncio.create_task(self._run(batch))
            self._running.add(task)
            task.add_done_callback(self._running.discard)

    async def _run(self, batch: list[_Item]) -> None:
        assert self._semaphore is not None
        loop = asyncio.get_running_loop()
        try:
            matrix = np.asarray([row for item in batch for row in item.rows], dtype=float)
            if self._on_batch is not None:
                self._on_batch(len(matrix))
            predictions, confidences = await loop.run_in_executor(self._executor, self._predict_fn, matrix)
        except Exception as exc:  # the whole batch shares the failure
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)
        else:
            offset = 0
            for item in batch:
                end = offset + len(item.rows)
                if not item.future.done():
                    item.future.set_result(
                        (
                            predictions[offset:end],
                            confidences[offset:end] if confidences is not None else None,
                        )
                    )
                offset = end
        finally:
            self._semaphore.release()

    async def aclose(self) -> None:
        if self._collector is not None:
            self._collector.cancel()
            try:
                await self._collector
            except (asyncio.CancelledError, Exception):
                pass
        for task in list(self._running):
            task.cancel()
        self._collector = None

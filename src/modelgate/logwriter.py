"""Prediction logging off the request path.

Requests put rows on an in-memory queue. One background thread writes them in bulk, so a
slow database adds no latency to predictions. If the queue fills, rows are dropped and
counted. Serving stays up at the cost of some monitoring data.
"""

from __future__ import annotations

import logging
import queue
import threading

from sqlalchemy import insert
from sqlalchemy.orm import sessionmaker

from .db import PredictionLog
from .metrics import Metrics

log = logging.getLogger(__name__)


class LogWriter:
    def __init__(
        self,
        session_factory: sessionmaker,
        metrics: Metrics,
        flush_interval_s: float = 0.2,
        max_rows: int = 500,
    ):
        self._session_factory = session_factory
        self._metrics = metrics
        self._interval = flush_interval_s
        self._max_rows = max_rows
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=200_000)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="modelgate-log-writer", daemon=True)
        self._thread.start()

    def put(self, row: dict) -> None:
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self._metrics.log_dropped.inc()

    def flush(self) -> None:
        """Block until every queued row is in the database."""
        if self._thread is not None and self._thread.is_alive():
            self._wake.set()
            self._queue.join()
            self._wake.clear()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while True:
            try:
                rows = [self._queue.get(timeout=self._interval)]
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            # Let rows pile up for one interval so the database sees a few large transactions
            # instead of a stream of tiny ones competing with request handling for the GIL.
            if self._queue.qsize() < self._max_rows:
                self._wake.wait(self._interval)
            while len(rows) < self._max_rows:
                try:
                    rows.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            try:
                with self._session_factory() as session:
                    session.execute(insert(PredictionLog), rows)
                    session.commit()
            except Exception:
                log.exception("failed to write %d prediction log rows", len(rows))
            finally:
                for _ in rows:
                    self._queue.task_done()
                self._metrics.log_queue.set(self._queue.qsize())

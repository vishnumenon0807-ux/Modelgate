"""State shared between replicas, kept in Redis. Optional: without MODELGATE_REDIS_URL every
replica works alone, which is correct for a single process and approximate beyond that.

With Redis:
- Rate limits are enforced across all replicas (one token bucket per key, updated atomically).
- A promotion, rollback or key revocation reaches every replica at once through pub/sub,
  with no wait for local caches to expire.
- One replica at a time holds the monitor lease, so every replica can run the monitor loop
  and exactly one acts on canaries.

Redis is treated as helpful, never as required for serving. If it is slow or down, rate
limiting falls back to the local limiter and a circuit breaker stops requests from waiting on it.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable

from .config import Settings
from .metrics import Metrics

log = logging.getLogger(__name__)

CHANNEL = "modelgate:invalidate"
LEADER_KEY = "modelgate:monitor:leader"

# Token bucket. Uses the Redis server clock so replicas with drifting clocks agree.
RATE_LIMIT_LUA = """
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil then
  tokens = burst
  ts = now
end
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate)
local wait = 0
if tokens >= cost then
  tokens = tokens - cost
else
  wait = (cost - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], math.ceil(burst / rate) + 60)
return tostring(wait)
"""

# Take the lease if it is free, extend it if we already hold it.
LEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
  return 1
end
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', ARGV[2]) then
  return 1
end
return 0
"""


class SharedState:
    def __init__(self, settings: Settings, metrics: Metrics) -> None:
        self._url = settings.redis_url
        self._metrics = metrics
        self.enabled = bool(self._url)
        self.replica_id = uuid.uuid4().hex[:12]
        self._down_until = 0.0
        self._async = None
        self._sync = None
        self._rate_script = None
        self._lease_script = None
        self._listener: asyncio.Task | None = None
        self._handlers: dict[str, Callable[[str], None]] = {}
        if self.enabled:
            import redis
            import redis.asyncio as aioredis

            # Short timeouts: a stalled Redis must not stall predictions.
            options = {"socket_timeout": 0.25, "socket_connect_timeout": 0.5, "decode_responses": True}
            self._async = aioredis.from_url(self._url, **options)
            self._sync = redis.from_url(self._url, **options)
            self._rate_script = self._async.register_script(RATE_LIMIT_LUA)
            self._lease_script = self._sync.register_script(LEASE_LUA)

    # ------------------------------------------------------------ circuit breaker

    @property
    def available(self) -> bool:
        return self.enabled and time.monotonic() >= self._down_until

    def _failed(self, operation: str, exc: Exception) -> None:
        if time.monotonic() >= self._down_until:
            log.warning("redis %s failed (%s), falling back for 5 seconds", operation, exc)
        self._down_until = time.monotonic() + 5.0
        self._metrics.redis_errors.labels(operation).inc()

    # ------------------------------------------------------------ rate limiting

    async def rate_limit(
        self, principal_id: str, rps: float, burst: float, cost: float = 1.0
    ) -> float | None:
        """Seconds to wait, or None when the request may go ahead. Raises if Redis cannot answer."""
        try:
            wait = float(
                await self._rate_script(keys=[f"modelgate:rl:{principal_id}"], args=[rps, burst, cost])
            )
        except Exception as exc:
            self._failed("rate_limit", exc)
            raise
        return wait if wait > 0 else None

    # ------------------------------------------------------------ invalidation

    def on(self, topic: str, handler: Callable[[str], None]) -> None:
        self._handlers[topic] = handler

    def publish(self, topic: str, argument: str = "") -> None:
        """Tell every replica to drop a cache. Called from request threads, so it uses the sync client."""
        if not self.available:
            return
        try:
            self._sync.publish(CHANNEL, f"{topic}:{argument}")
        except Exception as exc:
            self._failed("publish", exc)

    async def start(self) -> None:
        if self.enabled:
            self._listener = asyncio.create_task(self._listen())

    async def _listen(self) -> None:
        import redis.asyncio as aioredis

        while True:
            pubsub = None
            try:
                # A dedicated connection without the short read timeout: waiting is its job.
                client = aioredis.from_url(self._url, decode_responses=True, socket_connect_timeout=2.0)
                pubsub = client.pubsub()
                await pubsub.subscribe(CHANNEL)
                # Messages sent while we were disconnected are lost, so start from clean caches.
                for handler in self._handlers.values():
                    handler("")
                while True:
                    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=5.0)
                    if message is None:
                        continue
                    topic, _, argument = str(message["data"]).partition(":")
                    handler = self._handlers.get(topic)
                    if handler is not None:
                        handler(argument)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._metrics.redis_errors.labels("subscribe").inc()
                log.warning("redis subscription lost (%s), reconnecting", exc)
                await asyncio.sleep(2.0)
            finally:
                if pubsub is not None:
                    try:
                        await pubsub.aclose()
                        await client.aclose()
                    except Exception:
                        pass

    # ------------------------------------------------------------ monitor lease

    def hold_lease(self, ttl_s: float) -> bool:
        """True if this replica holds the monitor lease for the next `ttl_s` seconds.

        If Redis cannot be reached the answer is False: skipping a monitor cycle is safe,
        two replicas acting on the same canary is not.
        """
        if not self.enabled:
            return True
        try:
            held = bool(self._lease_script(keys=[LEADER_KEY], args=[self.replica_id, int(ttl_s * 1000)]))
        except Exception as exc:
            self._failed("lease", exc)
            held = False
        self._metrics.monitor_leader.set(1 if held else 0)
        return held

    def status(self) -> str:
        if not self.enabled:
            return "not configured"
        try:
            self._sync.ping()
            return "ok"
        except Exception:
            return "unreachable"

    async def aclose(self) -> None:
        if self._listener is not None:
            self._listener.cancel()
            try:
                await self._listener
            except (asyncio.CancelledError, Exception):
                pass
        if self._async is not None:
            try:
                # give up the lease so another replica takes over at once
                if self._sync.get(LEADER_KEY) == self.replica_id:
                    self._sync.delete(LEADER_KEY)
            except Exception:
                pass
            try:
                await self._async.aclose()
                self._sync.close()
            except Exception:
                pass

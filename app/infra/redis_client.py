"""TTL cache, expiring owner-token locks and atomic rate limits."""

import asyncio
import json
import math
import secrets
import time
from functools import lru_cache
from typing import Any, Literal

from redis.asyncio import Redis
from redis.exceptions import ConnectionError, TimeoutError

from app.core.config import get_settings

_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

_CONSUME = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local capacity, rate = tonumber(ARGV[1]), tonumber(ARGV[2])
local state = redis.call('HMGET', KEYS[1], 'tokens', 'updated')
local available = tonumber(state[1]) or capacity
local updated = tonumber(state[2]) or now
local tokens = math.min(capacity, available + math.max(0, now - updated) * rate)
local allowed = tokens >= 1
if allowed then tokens = tokens - 1 end
redis.call('HSET', KEYS[1], 'tokens', tokens, 'updated', math.max(updated, now))
redis.call('PEXPIRE', KEYS[1], math.ceil(1000 * capacity / rate))
return allowed and 1 or 0
"""


class RedisClient:
    """Auto mode selects a backend on first use and keeps locks on that backend."""

    def __init__(self, url: str, backend: Literal["memory", "redis", "auto"] = "auto"):
        self._url = url
        self._mode = backend
        self._resolved = backend == "memory"
        self._redis: Redis | None = None
        self._init_lock = asyncio.Lock()
        self._entries: dict[str, tuple[float, Any]] = {}
        self._next_cleanup = 0.0

    async def _connection(self) -> Redis | None:
        if self._resolved:
            return self._redis
        async with self._init_lock:
            if not self._resolved:
                client = Redis.from_url(
                    self._url, decode_responses=True, socket_connect_timeout=1, socket_timeout=2
                )
                try:
                    await client.ping()
                except (ConnectionError, TimeoutError):
                    await client.aclose()
                    if self._mode == "redis":
                        raise
                else:
                    self._redis = client
                self._resolved = True
        return self._redis

    def _get(self, key: str, now: float) -> Any:
        if now >= self._next_cleanup:
            self._entries = {k: v for k, v in self._entries.items() if v[0] > now}
            self._next_cleanup = now + 30
        entry = self._entries.get(key)
        if entry is not None and entry[0] > now:
            return entry[1]
        self._entries.pop(key, None)
        return None

    async def get_json(self, key: str) -> Any:
        client = await self._connection()
        key = "fin:cache:" + key
        raw = await client.get(key) if client is not None else self._get(key, time.monotonic())
        return json.loads(raw) if raw is not None else None

    async def set_json(self, key: str, value: Any, ttl: int) -> None:
        if ttl < 1:
            raise ValueError("ttl must be positive")
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False)
        client = await self._connection()
        key = "fin:cache:" + key
        if client is not None:
            await client.set(key, raw, ex=ttl)
        else:
            now = time.monotonic()
            self._get(key, now)
            self._entries[key] = (now + ttl, raw)

    async def acquire_lock(self, key: str, ttl: int = 30) -> str | None:
        """Return an ownership token for the lease, or None if already held."""
        if ttl < 1:
            raise ValueError("ttl must be positive")
        token = secrets.token_urlsafe(24)
        key = "fin:lock:" + key
        client = await self._connection()
        if client is not None:
            return token if await client.set(key, token, ex=ttl, nx=True) else None
        now = time.monotonic()
        if self._get(key, now) is not None:
            return None
        self._entries[key] = (now + ttl, token)
        return token

    async def release_lock(self, key: str, token: str) -> bool:
        key = "fin:lock:" + key
        client = await self._connection()
        if client is not None:
            return bool(await client.eval(_RELEASE, 1, key, token))
        owner = self._get(key, time.monotonic())
        if owner is None or not secrets.compare_digest(owner, token):
            return False
        del self._entries[key]
        return True

    async def consume_token(self, key: str, capacity: int, refill_per_second: float) -> bool:
        if capacity < 1 or refill_per_second <= 0 or not math.isfinite(refill_per_second):
            raise ValueError("capacity and refill rate must be finite and positive")
        key = "fin:rate:" + key
        client = await self._connection()
        if client is not None:
            return bool(await client.eval(_CONSUME, 1, key, capacity, refill_per_second))
        now = time.monotonic()
        tokens, last = self._get(key, now) or (float(capacity), now)
        tokens = min(capacity, tokens + (now - last) * refill_per_second)
        allowed = tokens >= 1
        self._entries[key] = (now + capacity / refill_per_second, (tokens - int(allowed), now))
        return allowed

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
        self._redis = None
        self._resolved = self._mode == "memory"
        self._entries.clear()


@lru_cache
def get_redis_client() -> RedisClient:
    settings = get_settings()
    return RedisClient(settings.redis_url, settings.redis_backend)

from __future__ import annotations

from collections.abc import Awaitable, Callable
from time import time

from redis.asyncio import Redis

from backlabel_verify_service.application.ports import JobQueueSaturatedError
from backlabel_verify_service.data.runtime_settings import RedisSettings

_RESERVE_TASK_LUA = """
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', ARGV[1])
if redis.call('ZSCORE', KEYS[1], ARGV[2]) or redis.call('ZSCORE', KEYS[2], ARGV[2]) then
  return 1
end
local pending = redis.call('ZCARD', KEYS[1])
local running = redis.call('ZCARD', KEYS[2])
if pending + running >= tonumber(ARGV[3]) then
  return 0
end
redis.call('ZADD', KEYS[1], ARGV[1], ARGV[2])
return 1
"""

_START_TASK_LUA = """
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', ARGV[1])
if redis.call('ZSCORE', KEYS[2], ARGV[2]) then
  redis.call('ZADD', KEYS[2], ARGV[3], ARGV[2])
  return 1
end
if redis.call('ZCARD', KEYS[2]) >= tonumber(ARGV[4]) then
  return 0
end
redis.call('ZREM', KEYS[1], ARGV[2])
redis.call('ZADD', KEYS[2], ARGV[3], ARGV[2])
return 1
"""

_ACQUIRE_PROVIDER_LUA = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZSCORE', KEYS[1], ARGV[2]) then
  redis.call('ZADD', KEYS[1], ARGV[3], ARGV[2])
  return 1
end
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[4]) then
  return 0
end
redis.call('ZADD', KEYS[1], ARGV[3], ARGV[2])
return 1
"""


class RedisAdmissionGate:
    def __init__(self, redis: Redis, settings: RedisSettings) -> None:
        self._redis = redis
        self._settings = settings
        self._pending_key = "backlabel:admission:pending"
        self._running_key = "backlabel:admission:running"

    async def reserve(self, task_id: str) -> bool:
        now_ms = int(time() * 1000)
        result = await self._redis.eval(
            _RESERVE_TASK_LUA,
            2,
            self._pending_key,
            self._running_key,
            now_ms,
            task_id,
            self._settings.max_running + self._settings.max_pending,
        )
        return bool(result)

    async def start(self, task_id: str) -> bool:
        now_ms = int(time() * 1000)
        expires_ms = now_ms + self._settings.lease_seconds * 1000
        result = await self._redis.eval(
            _START_TASK_LUA,
            2,
            self._pending_key,
            self._running_key,
            now_ms,
            task_id,
            expires_ms,
            self._settings.max_running,
        )
        return bool(result)

    async def renew(self, task_id: str) -> bool:
        expires_ms = int(time() * 1000) + self._settings.lease_seconds * 1000
        result = await self._redis.zadd(self._running_key, {task_id: expires_ms}, xx=True)
        return bool(result)

    async def finish(self, task_id: str) -> None:
        await self._redis.zrem(self._pending_key, task_id)
        await self._redis.zrem(self._running_key, task_id)

    async def ping(self) -> None:
        await self._redis.ping()


class RedisProviderLease:
    def __init__(self, redis: Redis, settings: RedisSettings) -> None:
        self._redis = redis
        self._settings = settings

    async def acquire(self, provider: str, holder: str, *, ttl_seconds: int = 180) -> bool:
        limit = self._settings.provider_limits.get(provider)
        if limit is None:
            return True
        now_ms = int(time() * 1000)
        result = await self._redis.eval(
            _ACQUIRE_PROVIDER_LUA,
            1,
            f"backlabel:provider:{provider}:leases",
            now_ms,
            holder,
            now_ms + ttl_seconds * 1000,
            limit,
        )
        return bool(result)

    async def release(self, provider: str, holder: str) -> None:
        if provider in self._settings.provider_limits:
            await self._redis.zrem(f"backlabel:provider:{provider}:leases", holder)


class DistributedJobDispatcher:
    """API 只做全局 admission，真正入队由 transactional outbox relay 完成。"""

    queue_depth = 0
    rejected_count = 0

    def __init__(self, gate: RedisAdmissionGate) -> None:
        self._gate = gate

    def bind_handler(self, _handler: Callable[[str], Awaitable[None]]) -> None:
        return None

    async def dispatch(self, task_id: str) -> None:
        if not await self._gate.reserve(task_id):
            self.rejected_count += 1
            raise JobQueueSaturatedError("task_queue_saturated")

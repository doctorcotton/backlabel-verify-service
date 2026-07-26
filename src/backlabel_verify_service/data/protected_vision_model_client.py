from __future__ import annotations

import asyncio
import json
from time import monotonic

from backlabel_verify_service.application.models import (
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.application.ports import VisionModelClient


class ProtectedVisionModelClient:
    """Provider 级并发舱壁与熔断器，防止单个网关故障放大流量。"""

    def __init__(
        self,
        *,
        inner: VisionModelClient,
        tier: str,
        priority: int,
        max_concurrency: int,
        acquire_timeout_seconds: float,
        circuit_failure_threshold: int,
        circuit_cooldown_seconds: float,
        max_image_side: int,
        supports_image_detail: bool,
        structured_output_mode: str,
    ) -> None:
        self._inner = inner
        self.provider_name = inner.provider_name
        self.tier = tier
        self.priority = priority
        self.max_concurrency = max_concurrency
        self.max_image_side = max_image_side
        self.supports_image_detail = supports_image_detail
        self.structured_output_mode = structured_output_mode
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._acquire_timeout_seconds = acquire_timeout_seconds
        self._circuit_failure_threshold = circuit_failure_threshold
        self._circuit_cooldown_seconds = circuit_cooldown_seconds
        self._state_lock = asyncio.Lock()
        self._consecutive_failures = 0
        self._open_until = 0.0
        self._half_open_probe_inflight = False
        self.inflight = 0
        self.wait_timeout_count = 0
        self.last_wait_ms = 0.0
        self.circuit_rejection_count = 0

    @property
    def circuit_state(self) -> str:
        now = monotonic()
        if self._open_until > now:
            return "open"
        if self._open_until > 0:
            return "half_open"
        return "closed"

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        half_open_probe = await self._enter_circuit()
        acquired = False
        try:
            wait_started_at = monotonic()
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self._acquire_timeout_seconds)
                acquired = True
            except TimeoutError as exc:
                self.last_wait_ms = (monotonic() - wait_started_at) * 1000
                self.wait_timeout_count += 1
                raise RuntimeError("provider_concurrency_wait_timeout") from exc
            self.last_wait_ms = (monotonic() - wait_started_at) * 1000
            self.inflight += 1
            response = await self._inner.generate_json(request)
            self._validate_response(response)
        except Exception:
            await self._record_failure(half_open_probe=half_open_probe)
            raise
        else:
            await self._record_success(half_open_probe=half_open_probe)
            return response
        finally:
            if acquired:
                self.inflight -= 1
                self._semaphore.release()

    async def _enter_circuit(self) -> bool:
        async with self._state_lock:
            now = monotonic()
            if self._open_until > now:
                self.circuit_rejection_count += 1
                raise RuntimeError("provider_circuit_open")
            if self._open_until > 0:
                if self._half_open_probe_inflight:
                    self.circuit_rejection_count += 1
                    raise RuntimeError("provider_circuit_half_open_probe_inflight")
                self._half_open_probe_inflight = True
                return True
            return False

    async def _record_success(self, *, half_open_probe: bool) -> None:
        async with self._state_lock:
            self._consecutive_failures = 0
            self._open_until = 0.0
            if half_open_probe:
                self._half_open_probe_inflight = False

    async def _record_failure(self, *, half_open_probe: bool) -> None:
        async with self._state_lock:
            self._consecutive_failures += 1
            if half_open_probe or self._consecutive_failures >= self._circuit_failure_threshold:
                self._open_until = monotonic() + self._circuit_cooldown_seconds
            if half_open_probe:
                self._half_open_probe_inflight = False

    def _validate_response(self, response: VisionModelResponse) -> None:
        if not response.output_text.strip():
            raise RuntimeError("provider_empty_output")
        try:
            payload = json.loads(response.output_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("provider_invalid_json_output") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str) or not payload["text"].strip():
            raise RuntimeError("provider_empty_text_output")

    @property
    def inner(self) -> VisionModelClient:
        return self._inner

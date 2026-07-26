from __future__ import annotations

import asyncio

import pytest

from backlabel_verify_service.application.models import (
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.data.protected_vision_model_client import (
    ProtectedVisionModelClient,
)


def _request() -> VisionModelRequest:
    return VisionModelRequest(
        system_prompt="system",
        user_prompt="user",
        image_bytes=b"image",
        image_mime_type="image/png",
        json_schema_name="result",
        json_schema={"type": "object"},
    )


class _BlockingClient:
    provider_name = "blocking"

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        self.entered.set()
        await self.release.wait()
        return VisionModelResponse(output_text='{"text":"ok","confidence":0.99}')


class _FailingClient:
    provider_name = "failing"

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        raise TimeoutError("gateway timeout")


def _protected(inner, *, acquire_timeout: float = 0.02, failure_threshold: int = 5):
    return ProtectedVisionModelClient(
        inner=inner,
        tier="primary",
        priority=0,
        max_concurrency=1,
        acquire_timeout_seconds=acquire_timeout,
        circuit_failure_threshold=failure_threshold,
        circuit_cooldown_seconds=30,
        max_image_side=2048,
        supports_image_detail=False,
        structured_output_mode="json_schema",
    )


async def test_provider_semaphore_wait_timeout_is_observable() -> None:
    inner = _BlockingClient()
    client = _protected(inner)
    first = asyncio.create_task(client.generate_json(_request()))
    await inner.entered.wait()

    with pytest.raises(RuntimeError, match="provider_concurrency_wait_timeout"):
        await client.generate_json(_request())

    inner.release.set()
    await first
    assert client.wait_timeout_count == 1


async def test_provider_circuit_opens_after_configured_consecutive_failures() -> None:
    client = _protected(_FailingClient(), failure_threshold=2)

    for _ in range(2):
        with pytest.raises(TimeoutError):
            await client.generate_json(_request())
    with pytest.raises(RuntimeError, match="provider_circuit_open"):
        await client.generate_json(_request())

    assert client.circuit_state == "open"
    assert client.circuit_rejection_count == 1

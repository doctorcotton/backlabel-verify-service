import asyncio
from time import perf_counter

import pytest

from backlabel_verify_service.application.models import VisionModelRequest, VisionModelResponse
from backlabel_verify_service.application.provider_fanout_service import ProviderFanoutService


class _SlowVisionClient:
    def __init__(
        self,
        provider_name: str,
        delay_seconds: float,
        output_text: str = '{"text":"ok","confidence":0.9,"rationale":"stub"}',
    ) -> None:
        self.provider_name = provider_name
        self._delay_seconds = delay_seconds
        self._output_text = output_text

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        await asyncio.sleep(self._delay_seconds)
        return VisionModelResponse(output_text=self._output_text)


class _FailingVisionClient:
    provider_name = "failing-provider"

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        raise TimeoutError("provider timeout")


class _SuccessVisionClient:
    provider_name = "success-provider"

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        return VisionModelResponse(output_text='{"text":"净含量：600mL","confidence":0.95,"rationale":"clear"}')


@pytest.fixture
def request_payload() -> VisionModelRequest:
    return VisionModelRequest(
        system_prompt="system",
        user_prompt="user",
        image_bytes=b"image",
        image_mime_type="image/png",
        json_schema_name="field_region_ocr",
        json_schema={"type": "object"},
    )


async def test_provider_fanout_runs_all_providers_in_parallel(request_payload: VisionModelRequest) -> None:
    service = ProviderFanoutService()
    started_at = perf_counter()

    responses, metrics = await service.execute(
        providers=[
            _SlowVisionClient("slow-a", 0.2, '{"text":"a","confidence":0.9,"rationale":"a"}'),
            _SlowVisionClient("slow-b", 0.2, '{"text":"b","confidence":0.8,"rationale":"b"}'),
        ],
        request=request_payload,
        stage_name="field_provider_matrix",
        block_id="net_content",
    )

    elapsed = perf_counter() - started_at
    assert elapsed < 0.35
    assert {response.provider_name for response in responses} == {"slow-a", "slow-b"}
    assert len(responses) == 2
    assert all(response.error_message is None for response in responses)
    assert len(metrics) == 2
    assert all(metric.status == "succeeded" for metric in metrics)


async def test_provider_fanout_isolates_single_provider_failure(request_payload: VisionModelRequest) -> None:
    service = ProviderFanoutService()

    responses, metrics = await service.execute(
        providers=[_FailingVisionClient(), _SuccessVisionClient()],
        request=request_payload,
        stage_name="field_provider_matrix",
        block_id="net_content",
    )

    by_name = {response.provider_name: response for response in responses}
    assert by_name["failing-provider"].error_message == "provider timeout"
    assert by_name["failing-provider"].output_text is None
    assert by_name["success-provider"].output_text is not None
    assert {metric.status for metric in metrics} == {"failed", "succeeded"}

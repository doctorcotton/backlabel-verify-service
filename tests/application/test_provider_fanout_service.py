import asyncio

import pytest

from backlabel_verify_service.application.models import (
    TokenLogprob,
    TokenLogprobCandidate,
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutService,
)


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
        self.tier = "primary" if provider_name == "primary" else "secondary"
        self.priority = 0 if self.tier == "primary" else 1

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        await asyncio.sleep(self._delay_seconds)
        return VisionModelResponse(output_text=self._output_text)


class _FailingVisionClient:
    provider_name = "failing-provider"
    tier = "primary"
    priority = 0

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        raise TimeoutError("provider timeout")


class _SuccessVisionClient:
    provider_name = "success-provider"
    tier = "secondary"
    priority = 1

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        return VisionModelResponse(
            output_text='{"text":"净含量：600mL","confidence":0.95,"rationale":"clear"}',
            request_id="req-success-1",
        )


class _AmbiguousVisionClient:
    provider_name = "primary"
    tier = "primary"
    priority = 0

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        return VisionModelResponse(
            output_text='{"text":"A0","confidence":0.99,"rationale":"looks clear"}',
            supports_logprobs=True,
            token_logprobs=[
                TokenLogprob(
                    token="0",
                    logprob=-0.69,
                    top_candidates=[TokenLogprobCandidate(token="O", logprob=-0.71)],
                )
            ],
        )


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


async def test_provider_fanout_primary_high_confidence_does_not_call_secondary(request_payload: VisionModelRequest) -> None:
    service = ProviderFanoutService()

    responses, metrics = await service.execute(
        providers=[
            _SlowVisionClient("primary", 0, '{"text":"a","confidence":0.99,"rationale":"a"}'),
            _SlowVisionClient("secondary", 0, '{"text":"b","confidence":0.99,"rationale":"b"}'),
        ],
        request=request_payload,
        stage_name="field_provider_matrix",
        block_id="net_content",
    )

    assert [response.provider_name for response in responses] == ["primary"]
    assert len(responses) == 1
    assert all(response.error_message is None for response in responses)
    assert len(metrics) == 1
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
    assert by_name["success-provider"].request_id == "req-success-1"
    assert {metric.status for metric in metrics} == {"failed", "succeeded"}


async def test_provider_fanout_low_confidence_escalates_once(request_payload: VisionModelRequest) -> None:
    service = ProviderFanoutService()

    responses, _ = await service.execute(
        providers=[
            _SlowVisionClient("primary", 0, '{"text":"a","confidence":0.94,"rationale":"a"}'),
            _SlowVisionClient("secondary", 0, '{"text":"b","confidence":0.99,"rationale":"b"}'),
            _SlowVisionClient("unused-secondary", 0, '{"text":"c","confidence":0.99,"rationale":"c"}'),
        ],
        request=request_payload,
        stage_name="field_provider_matrix",
    )

    assert [response.provider_name for response in responses] == ["primary", "secondary"]


async def test_provider_fanout_low_margin_character_escalates_secondary(request_payload: VisionModelRequest) -> None:
    responses, _ = await ProviderFanoutService().execute(
        providers=[_AmbiguousVisionClient(), _SlowVisionClient("secondary", 0)],
        request=request_payload,
        stage_name="field_provider_matrix",
    )

    assert [response.provider_name for response in responses] == ["primary", "secondary"]

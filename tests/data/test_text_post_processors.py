from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
from PIL import Image

from backlabel_verify_service.application.models import (
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)
from backlabel_verify_service.data.text_post_processors import (
    FieldCropPolicy,
    FieldPromptProfile,
    FieldReconstructionMode,
    FieldReconstructionStrategy,
    OpenAiVisionTextPostProcessor,
    StaticFieldReconstructionStrategyResolver,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    PipelineProfile,
    RecognizedTextLine,
)


class StubVisionModelClient:
    provider_name = "stub-vision-model"

    def __init__(self, responses: list[object] | None = None) -> None:
        self.requests: list[VisionModelRequest] = []
        self._responses = list(responses or ['{"text":"配料：水、白砂糖","confidence":0.98}'])

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        self.requests.append(request)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return VisionModelResponse(output_text=str(response))


async def test_openai_vision_text_post_processor_uses_injected_model_client() -> None:
    model_client = StubVisionModelClient()
    processor = OpenAiVisionTextPostProcessor(model_client=model_client)

    result = await processor.process(
        field_key="ingredients",
        ocr_text="配料：水、白砂唐",
        ocr_confidence=0.93,
        evidence_bbox=BoundingBox(left=10, top=20, width=40, height=12),
        context=_build_context(),
        recognized_lines=[],
    )

    assert result.text == "配料：水、白砂糖"
    assert result.confidence == 0.98
    assert len(model_client.requests) == 1
    assert model_client.requests[0].json_schema_name == "field_correction"
    assert "字段名：ingredients" in model_client.requests[0].user_prompt
    assert "OCR草稿：配料：水、白砂唐" in model_client.requests[0].user_prompt


async def test_openai_vision_text_post_processor_returns_ocr_text_for_passthrough_strategy() -> None:
    model_client = StubVisionModelClient()
    processor = OpenAiVisionTextPostProcessor(
        model_client=model_client,
        strategy_resolver=StaticFieldReconstructionStrategyResolver(
            strategies_by_field={
                "nutrition_value_column": FieldReconstructionStrategy(
                    reconstruction_mode=FieldReconstructionMode.OCR_PASSTHROUGH,
                    crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                    prompt_profile=FieldPromptProfile.DEFAULT,
                    preserve_ocr_priority=True,
                )
            }
        ),
    )

    result = await processor.process(
        field_key="nutrition_value_column",
        ocr_text="胺1.1mg",
        ocr_confidence=0.91,
        evidence_bbox=BoundingBox(left=10, top=20, width=40, height=12),
        context=_build_context(),
        recognized_lines=[],
    )

    assert result.text == "胺1.1mg"
    assert result.confidence == 0.91
    assert model_client.requests == []


async def test_openai_vision_text_post_processor_builds_constrained_prompt_from_strategy() -> None:
    model_client = StubVisionModelClient()
    processor = OpenAiVisionTextPostProcessor(
        model_client=model_client,
        strategy_resolver=StaticFieldReconstructionStrategyResolver(
            strategies_by_field={
                "nutrition_label_column": FieldReconstructionStrategy(
                    reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE,
                    crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                    prompt_profile=FieldPromptProfile.CONSTRAINED_REWRITE,
                    preserve_ocr_priority=True,
                )
            }
        ),
    )

    await processor.process(
        field_key="nutrition_label_column",
        ocr_text="——糖\n钠\n0%\n1%",
        ocr_confidence=0.88,
        evidence_bbox=BoundingBox(left=10, top=20, width=40, height=12),
        context=_build_context(),
        recognized_lines=[],
    )

    assert len(model_client.requests) == 1
    request = model_client.requests[0]
    assert "只能修补 OCR 中已经出现的文本" in request.system_prompt
    assert "禁止输出图片中看不到的新数字、新列或新句子" in request.system_prompt
    assert "OCR 已经明确的字符优先保留" in request.system_prompt


async def test_openai_vision_text_post_processor_excludes_shelf_life_from_grouped_block() -> None:
    model_client = StubVisionModelClient()
    processor = OpenAiVisionTextPostProcessor(
        model_client=model_client,
        strategy_resolver=StaticFieldReconstructionStrategyResolver(
            strategies_by_field={
                "nutrition_main_table": FieldReconstructionStrategy(
                    reconstruction_mode=FieldReconstructionMode.BLOCK_GROUP_THEN_VISION,
                    crop_policy=FieldCropPolicy.GROUPED_BLOCK,
                    prompt_profile=FieldPromptProfile.TABLE_REWRITE,
                    preserve_ocr_priority=False,
                )
            }
        ),
    )

    recognized_lines = [
        RecognizedTextLine(
            text="项目 每100mL NRV%",
            confidence=0.97,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=12, top=18, width=88, height=10),
            polygon=((12, 18), (100, 18), (100, 28), (12, 28)),
        ),
        RecognizedTextLine(
            text="能量 80kJ 1%",
            confidence=0.96,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=12, top=32, width=72, height=10),
            polygon=((12, 32), (84, 32), (84, 42), (12, 42)),
        ),
        RecognizedTextLine(
            text="保质期：12个月",
            confidence=0.95,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=12, top=90, width=72, height=10),
            polygon=((12, 90), (84, 90), (84, 100), (12, 100)),
        ),
        RecognizedTextLine(
            text="糖 4.7g 0%",
            confidence=0.95,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=160, top=18, width=60, height=10),
            polygon=((160, 18), (220, 18), (220, 28), (160, 28)),
        ),
    ]

    await processor.process(
        field_key="nutrition_main_table",
        ocr_text="项目每100mLNRV%",
        ocr_confidence=0.9,
        evidence_bbox=BoundingBox(left=8, top=14, width=100, height=34),
        context=_build_context(),
        recognized_lines=recognized_lines,
    )

    assert len(model_client.requests) == 1
    request = model_client.requests[0]
    assert "保质期：12个月" not in request.user_prompt
    assert "排除保质期" in request.user_prompt
    assert "项目 每100mL NRV%\n能量 80kJ 1%" in request.user_prompt


async def test_openai_vision_text_post_processor_uses_grouped_block_text_for_block_group_strategy() -> None:
    model_client = StubVisionModelClient()
    processor = OpenAiVisionTextPostProcessor(
        model_client=model_client,
        strategy_resolver=StaticFieldReconstructionStrategyResolver(
            strategies_by_field={
                "nutrition_main_table": FieldReconstructionStrategy(
                    reconstruction_mode=FieldReconstructionMode.BLOCK_GROUP_THEN_VISION,
                    crop_policy=FieldCropPolicy.GROUPED_BLOCK,
                    prompt_profile=FieldPromptProfile.TABLE_REWRITE,
                    preserve_ocr_priority=False,
                )
            }
        ),
    )

    recognized_lines = [
        RecognizedTextLine(
            text="项目 每100mL NRV%",
            confidence=0.97,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=12, top=18, width=88, height=10),
            polygon=((12, 18), (100, 18), (100, 28), (12, 28)),
        ),
        RecognizedTextLine(
            text="能量 80kJ 1%",
            confidence=0.96,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=12, top=32, width=72, height=10),
            polygon=((12, 32), (84, 32), (84, 42), (12, 42)),
        ),
        RecognizedTextLine(
            text="糖 4.7g 0%",
            confidence=0.95,
            provider_name="stub-ocr",
            bounding_box=BoundingBox(left=160, top=18, width=60, height=10),
            polygon=((160, 18), (220, 18), (220, 28), (160, 28)),
        ),
    ]

    await processor.process(
        field_key="nutrition_main_table",
        ocr_text="项目每100mLNRV%",
        ocr_confidence=0.9,
        evidence_bbox=BoundingBox(left=8, top=14, width=100, height=34),
        context=_build_context(),
        recognized_lines=recognized_lines,
    )

    assert len(model_client.requests) == 1
    request = model_client.requests[0]
    assert "块级候选：" in request.user_prompt
    assert "项目 每100mL NRV%\n能量 80kJ 1%" in request.user_prompt
    assert "糖 4.7g 0%" not in request.user_prompt


async def test_openai_vision_text_post_processor_retries_timeout_with_tighter_crop() -> None:
    model_client = StubVisionModelClient(
        responses=[
            TimeoutError("mock timeout"),
            '{"text":"——糖\\n钠\\n维生素B6","confidence":0.92}',
        ]
    )
    processor = OpenAiVisionTextPostProcessor(model_client=model_client)

    result = await processor.process(
        field_key="nutrition_label_column",
        ocr_text="——糖\n钠\n0%\n1%",
        ocr_confidence=0.88,
        evidence_bbox=BoundingBox(left=20, top=20, width=40, height=24),
        context=_build_context(image_bytes=_build_large_png_bytes()),
        recognized_lines=[],
    )

    assert result.text == "——糖\n钠\n维生素B6"
    assert len(model_client.requests) == 2
    assert len(model_client.requests[1].image_bytes) < len(model_client.requests[0].image_bytes)


async def test_openai_vision_text_post_processor_falls_back_to_ocr_after_retry_exhausted() -> None:
    model_client = StubVisionModelClient(
        responses=[
            TimeoutError("mock timeout 1"),
            TimeoutError("mock timeout 2"),
            TimeoutError("mock timeout 3"),
        ]
    )
    processor = OpenAiVisionTextPostProcessor(model_client=model_client)

    result = await processor.process(
        field_key="nutrition_label_column",
        ocr_text="——糖\n钠\n0%\n1%",
        ocr_confidence=0.88,
        evidence_bbox=BoundingBox(left=20, top=20, width=40, height=24),
        context=_build_context(image_bytes=_build_large_png_bytes()),
        recognized_lines=[],
    )

    assert result.text == "——糖\n钠\n0%\n1%"
    assert result.confidence == 0.6
    assert result.provider_name == "openai-vision-json:fallback-ocr"
    assert len(model_client.requests) == 3


def test_static_field_reconstruction_strategy_resolver_returns_default_strategy_for_unconfigured_field() -> None:
    resolver = StaticFieldReconstructionStrategyResolver(
        strategies_by_field={
            "promo_copy": FieldReconstructionStrategy(
                reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE,
                crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                prompt_profile=FieldPromptProfile.CONSTRAINED_REWRITE,
                preserve_ocr_priority=True,
            )
        }
    )

    strategy = resolver.resolve(field_key="unconfigured_field", context=_build_context())

    assert strategy == FieldReconstructionStrategy()


def test_openai_compatible_vision_model_client_extracts_responses_output_text() -> None:
    client = OpenAiCompatibleVisionModelClient(api_key="test-key")

    output_text = client._extract_output_text(
        {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": '{"text":"配料：水、白砂糖","confidence":0.98}',
                        }
                    ],
                }
            ]
        }
    )

    assert output_text == '{"text":"配料：水、白砂糖","confidence":0.98}'


def test_openai_compatible_vision_model_client_extracts_chat_completion_text() -> None:
    client = OpenAiCompatibleVisionModelClient(api_key="test-key")

    output_text = client._extract_chat_completion_text(
        {
            "choices": [
                {
                    "message": {
                        "content": '{"text":"配料：水、白砂糖","confidence":0.98}',
                    }
                }
            ]
        }
    )

    assert output_text == '{"text":"配料：水、白砂糖","confidence":0.98}'


def test_openai_compatible_vision_model_client_extracts_chat_completion_logprobs() -> None:
    client = OpenAiCompatibleVisionModelClient(api_key="test-key")

    token_logprobs = client._extract_chat_completion_logprobs(
        {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "0",
                                "logprob": -0.69,
                                "top_logprobs": [
                                    {"token": "0", "logprob": -0.69},
                                    {"token": "O", "logprob": -0.71},
                                ],
                            }
                        ]
                    }
                }
            ]
        }
    )

    assert len(token_logprobs) == 1
    assert token_logprobs[0].token == "0"
    assert [candidate.token for candidate in token_logprobs[0].top_candidates] == ["0", "O"]


def test_openai_compatible_vision_model_client_builds_data_url_image_input() -> None:
    client = OpenAiCompatibleVisionModelClient(api_key="test-key")

    image_input = client._build_image_input(
        image_bytes=_build_png_bytes(),
        image_mime_type="image/png",
    )

    assert image_input["detail"] == "original"
    assert image_input["image_url"].startswith("data:image/png;base64,")


def test_openai_compatible_vision_model_client_builds_local_url_image_input(tmp_path: Path) -> None:
    client = OpenAiCompatibleVisionModelClient(
        api_key="test-key",
        image_input_mode="url",
        image_url_base="http://127.0.0.1:9999",
        image_url_directory=str(tmp_path),
    )

    image_input = client._build_image_input(
        image_bytes=_build_png_bytes(),
        image_mime_type="image/png",
    )

    assert image_input["detail"] == "original"
    assert image_input["image_url"].startswith("http://127.0.0.1:9999/openai-vision-")
    generated_name = image_input["image_url"].rsplit("/", maxsplit=1)[-1]
    assert (tmp_path / generated_name).exists()


def test_openai_compatible_vision_model_client_keeps_explicit_empty_api_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fallback-openai-key")

    client = OpenAiCompatibleVisionModelClient(api_key="")

    assert client._api_key == ""


async def test_openai_compatible_vision_model_client_wraps_httpx_timeout(monkeypatch) -> None:
    class StubAsyncClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> "StubAsyncClient":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]):
            del url, headers, json
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(
        "backlabel_verify_service.data.openai_compatible_vision_client.httpx.AsyncClient",
        StubAsyncClient,
    )
    client = OpenAiCompatibleVisionModelClient(api_key="test-key", timeout_seconds=75.0)

    try:
        await client.generate_json(
            VisionModelRequest(
                system_prompt="system",
                user_prompt="user",
                image_bytes=_build_png_bytes(),
                image_mime_type="image/png",
                json_schema_name="field_correction",
                json_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["text", "confidence"],
                    "additionalProperties": False,
                },
            )
        )
    except TimeoutError as error:
        assert "75.0" in str(error)
    else:
        raise AssertionError("expected TimeoutError")


async def test_openai_compatible_vision_model_client_logs_vllm_output(caplog, monkeypatch) -> None:
    class StubResponse:
        status_code = 200
        headers = {"x-request-id": "req-vllm-1"}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"text":"净含量：600mL","confidence":0.97}',
                        }
                    }
                ]
            }

    class StubAsyncClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> "StubAsyncClient":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> StubResponse:
            del url, headers, json
            return StubResponse()

    monkeypatch.setattr(
        "backlabel_verify_service.data.openai_compatible_vision_client.httpx.AsyncClient",
        StubAsyncClient,
    )
    client = OpenAiCompatibleVisionModelClient(
        provider_name="vllm_a",
        api_key="test-key",
        api_mode="chat_completions",
        model="mock-vllm-model",
    )

    with caplog.at_level("INFO"):
        response = await client.generate_json(
            VisionModelRequest(
                system_prompt="system",
                user_prompt="user",
                image_bytes=_build_png_bytes(),
                image_mime_type="image/png",
                json_schema_name="field_correction",
                json_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["text", "confidence"],
                    "additionalProperties": False,
                },
            )
        )

    assert response.output_text == '{"text":"净含量：600mL","confidence":0.97}'
    assert "vllm_output provider=vllm_a model=mock-vllm-model" in caplog.text
    assert "output_length=38" in caplog.text
    assert "output_sha256=" in caplog.text
    assert "净含量：600mL" not in caplog.text


async def test_openai_compatible_vision_model_client_retries_without_logprobs_when_provider_rejects_it(monkeypatch) -> None:
    class StubResponse:
        def __init__(self, *, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self.headers = {"x-request-id": "req-1"}
            self._payload = payload
            self.text = json.dumps(payload, ensure_ascii=False)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("bad request", request=httpx.Request("POST", "https://example.test"), response=self)

        def json(self) -> dict[str, object]:
            return self._payload

    class StubAsyncClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout
            self.calls: list[dict[str, object]] = []

        async def __aenter__(self) -> "StubAsyncClient":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> StubResponse:
            del url, headers
            self.calls.append(json)
            if len(self.calls) == 1:
                return StubResponse(
                    status_code=400,
                    payload={"error": {"message": "logprobs unsupported for multimodal request"}},
                )
            return StubResponse(
                status_code=200,
                payload={
                    "choices": [
                        {
                            "message": {
                                "content": '{"text":"C00L","confidence":0.97,"rationale":"ok"}',
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
                },
            )

    stub_client = StubAsyncClient(timeout=30.0)
    monkeypatch.setattr(
        "backlabel_verify_service.data.openai_compatible_vision_client.httpx.AsyncClient",
        lambda *, timeout: stub_client,
    )
    client = OpenAiCompatibleVisionModelClient(
        provider_name="vllm_a",
        api_key="test-key",
        api_mode="chat_completions",
        model="mock-vllm-model",
    )

    response = await client.generate_json(
        VisionModelRequest(
            system_prompt="system",
            user_prompt="user",
            image_bytes=_build_png_bytes(),
            image_mime_type="image/png",
            json_schema_name="field_correction",
            json_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["text", "confidence", "rationale"],
                "additionalProperties": False,
            },
        )
    )

    assert response.output_text == '{"text":"C00L","confidence":0.97,"rationale":"ok"}'
    assert response.supports_logprobs is False
    assert len(stub_client.calls) == 2
    assert stub_client.calls[0]["logprobs"] is True
    assert "logprobs" not in stub_client.calls[1]


async def test_openai_compatible_vision_model_client_skips_logprobs_for_pixel_refine_stage(monkeypatch) -> None:
    class StubResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self.status_code = 200
            self.headers = {"x-request-id": "req-pixel"}
            self._payload = payload
            self.text = json.dumps(payload, ensure_ascii=False)

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    class StubAsyncClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout
            self.calls: list[dict[str, object]] = []

        async def __aenter__(self) -> "StubAsyncClient":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> StubResponse:
            del url, headers
            self.calls.append(json)
            return StubResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"resolvedChar":"O","confidence":0.98,"rationale":"pixel"}',
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 2},
                }
            )

    stub_client = StubAsyncClient(timeout=30.0)
    monkeypatch.setattr(
        "backlabel_verify_service.data.openai_compatible_vision_client.httpx.AsyncClient",
        lambda *, timeout: stub_client,
    )
    client = OpenAiCompatibleVisionModelClient(
        provider_name="vllm_a",
        api_key="test-key",
        api_mode="chat_completions",
        model="mock-vllm-model",
    )

    response = await client.generate_json(
        VisionModelRequest(
            system_prompt="system",
            user_prompt="user",
            image_bytes=_build_png_bytes(),
            image_mime_type="image/png",
            json_schema_name="field_pixel_refine_decision",
            json_schema={
                "type": "object",
                "properties": {
                    "resolvedChar": {"type": "string"},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["resolvedChar", "confidence", "rationale"],
                "additionalProperties": False,
            },
            stage_name="field_pixel_refine_decision",
        )
    )

    assert response.output_text == '{"resolvedChar":"O","confidence":0.98,"rationale":"pixel"}'
    assert response.supports_logprobs is False
    assert len(stub_client.calls) == 1
    assert "logprobs" not in stub_client.calls[0]
    assert "top_logprobs" not in stub_client.calls[0]


def _build_context(image_bytes: bytes | None = None) -> PipelineContext:
    return PipelineContext(
        task_id="task-test",
        trace_id="trace-test",
        filename="sample.png",
        file_bytes=image_bytes or _build_png_bytes(),
        document_id="doc-test",
        template_id=None,
        debug=True,
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        expected_fields=[],
    )


def _build_png_bytes() -> bytes:
    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    with io.BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def _build_large_png_bytes() -> bytes:
    image = Image.new("RGB", (400, 240), color=(255, 255, 255))
    with io.BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()

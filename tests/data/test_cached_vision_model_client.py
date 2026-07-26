from __future__ import annotations

import json
from pathlib import Path

import pytest

from backlabel_verify_service.application.models import (
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.data.agent_env_config import resolve_ocr_image_detail
from backlabel_verify_service.data.cached_vision_model_client import (
    CachedVisionModelClient,
)


class StubVisionClient:
    provider_name = "stub-ocr"
    calls = 0

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        del request
        type(self).calls += 1
        return VisionModelResponse(output_text='{"text":"ok","confidence":0.9}', prompt_tokens=10, completion_tokens=5)


def test_resolve_ocr_image_detail_auto_long_text(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_OCR_IMAGE_DETAIL", "auto")
    assert resolve_ocr_image_detail("ingredients") == "original"
    assert resolve_ocr_image_detail("shelf_life") == "low"


def test_resolve_ocr_image_detail_explicit(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_OCR_IMAGE_DETAIL", "high")
    assert resolve_ocr_image_detail("ingredients") == "high"


@pytest.mark.asyncio
async def test_cached_vision_model_client_hits_disk_cache(tmp_path: Path) -> None:
    StubVisionClient.calls = 0
    inner = StubVisionClient()
    cached = CachedVisionModelClient(inner=inner, cache_dir=tmp_path, model="test-model")
    request = VisionModelRequest(
        system_prompt="ocr system",
        user_prompt="字段名：shelf_life",
        image_bytes=b"crop-bytes",
        image_mime_type="image/png",
        json_schema_name="field_region_ocr",
        json_schema={"type": "object"},
        field_key="shelf_life",
    )

    first = await cached.generate_json(request)
    second = await cached.generate_json(request)

    assert first.output_text == '{"text":"ok","confidence":0.9}'
    assert second.output_text == first.output_text
    assert StubVisionClient.calls == 1
    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1
    payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert payload["outputText"] == first.output_text

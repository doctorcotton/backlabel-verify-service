from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.data.full_image_block_seed_provider import (
    FullImageBlockSeedProvider,
)
from backlabel_verify_service.domain.models import PipelineProfile


def _build_png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (120, 80), color="white").save(output, format="PNG")
    return output.getvalue()


def _build_context(file_bytes: bytes) -> PipelineContext:
    return PipelineContext(
        task_id="task_full_image_seed",
        trace_id="trace_full_image_seed",
        filename="label.png",
        file_bytes=file_bytes,
        document_id="doc_full_image_seed",
        template_id=None,
        debug=True,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        expected_fields=[],
    )


async def test_full_image_block_seed_provider_emits_one_full_image_line() -> None:
    result = await FullImageBlockSeedProvider().recognize(_build_context(_build_png_bytes()))

    assert len(result.lines) == 1
    assert result.lines[0].text == ""
    assert result.lines[0].bounding_box.width == 120
    assert result.lines[0].bounding_box.height == 80
    assert result.summary["recognitionPerformed"] is False
    assert json.loads(result.artifact_json)["mode"] == "full_image"


async def test_full_image_block_seed_provider_rejects_invalid_image() -> None:
    with pytest.raises(RuntimeError, match="无法读取共识转写输入图片尺寸"):
        await FullImageBlockSeedProvider().recognize(_build_context(b"not-an-image"))

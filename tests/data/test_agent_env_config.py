from __future__ import annotations

from backlabel_verify_service.data.agent_env_config import (
    agent_detect_max_side,
    agent_max_ocr_candidates,
    eval_benchmark_concurrency,
    resolve_ocr_image_detail,
)
from backlabel_verify_service.data.vision_image_utils import build_preview_image


def test_agent_detect_max_side_reads_env(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_DETECT_MAX_SIDE", "1500")
    assert agent_detect_max_side() == 1500.0


def test_eval_benchmark_concurrency_defaults_to_one(monkeypatch) -> None:
    monkeypatch.delenv("EVAL_BENCHMARK_CONCURRENCY", raising=False)
    assert eval_benchmark_concurrency() == 1


def test_build_preview_image_scales_large_png() -> None:
    from PIL import Image
    import io

    image = Image.new("RGB", (4000, 2000), color=(255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    preview_bytes, preview_mime = build_preview_image(
        image_bytes=buffer.getvalue(),
        image_mime_type="image/png",
        max_side=1600,
    )
    preview = Image.open(io.BytesIO(preview_bytes))
    assert preview_mime == "image/png"
    assert max(preview.size) <= 1600

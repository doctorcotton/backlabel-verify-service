from __future__ import annotations

import io

from PIL import Image, ImageDraw

from backlabel_verify_service.data.glyph_window_localizer import (
    ProjectionGlyphWindowLocalizer,
)


async def test_projection_glyph_window_localizer_uses_projection_when_segment_count_matches() -> None:
    localizer = ProjectionGlyphWindowLocalizer()

    windows = await localizer.localize(
        text="0O",
        image_bytes=_build_two_glyph_png(),
        image_mime_type="image/png",
        target_indexes=[0, 1],
        padding_px=2,
    )

    assert [window.char_index for window in windows] == [0, 1]
    assert all(window.segmentation_mode == "projection" for window in windows)
    assert all(window.reliability == "HEURISTIC" for window in windows)


async def test_projection_glyph_window_localizer_falls_back_when_segment_count_mismatches() -> None:
    localizer = ProjectionGlyphWindowLocalizer()

    windows = await localizer.localize(
        text="AB",
        image_bytes=_build_single_bar_png(),
        image_mime_type="image/png",
        target_indexes=[0, 1],
        padding_px=2,
    )

    assert [window.char_index for window in windows] == [0, 1]
    assert all(window.segmentation_mode == "segmentation_fallback" for window in windows)
    assert all(window.reliability == "UNRESOLVED" for window in windows)


def _build_two_glyph_png() -> bytes:
    image = Image.new("L", (80, 32), color=255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 6, 24, 26), fill=0)
    draw.rectangle((44, 6, 60, 26), fill=0)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _build_single_bar_png() -> bytes:
    image = Image.new("L", (80, 32), color=255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 6, 62, 26), fill=0)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()

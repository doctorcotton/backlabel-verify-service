from __future__ import annotations

import io

from PIL import Image

from backlabel_verify_service.application.models import (
    GlyphWindow,
    GlyphWindowReliability,
)


class ProjectionGlyphWindowLocalizer:
    provider_name = "projection-glyph-window-localizer"

    async def localize(
        self,
        *,
        text: str,
        image_bytes: bytes,
        image_mime_type: str,
        target_indexes: list[int],
        padding_px: int,
    ) -> list[GlyphWindow]:
        del image_mime_type
        if not target_indexes:
            return []
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
        content_box = self._resolve_content_box(image)
        content_image = image.crop(content_box)
        non_space_indexes = [index for index, char in enumerate(text) if not char.isspace()]
        if not non_space_indexes:
            return []
        segments = self._segment_columns(content_image)
        segmentation_mode = "projection"
        reliability = GlyphWindowReliability.HEURISTIC
        if len(segments) != len(non_space_indexes):
            segmentation_mode = "segmentation_fallback"
            reliability = GlyphWindowReliability.UNRESOLVED
            segments = self._build_fallback_segments(content_box=content_box, count=len(non_space_indexes))
        else:
            segments = [
                (
                    left + content_box[0],
                    right + content_box[0],
                )
                for left, right in segments
            ]
        position_map = {
            char_index: order
            for order, char_index in enumerate(non_space_indexes)
        }
        glyph_windows: list[GlyphWindow] = []
        for target_index in target_indexes:
            order = position_map.get(target_index)
            if order is None or order >= len(segments):
                continue
            left, right = segments[order]
            top = content_box[1]
            bottom = content_box[3]
            padded_left = max(0, left - padding_px)
            padded_top = max(0, top - padding_px)
            padded_right = min(image.width, right + padding_px)
            padded_bottom = min(image.height, bottom + padding_px)
            glyph_crop = image.crop((padded_left, padded_top, padded_right, padded_bottom))
            glyph_windows.append(
                GlyphWindow(
                    char_index=target_index,
                    character=text[target_index],
                    image_bytes=self._to_png_bytes(glyph_crop),
                    image_mime_type="image/png",
                    left_px=padded_left,
                    top_px=padded_top,
                    width_px=max(1, padded_right - padded_left),
                    height_px=max(1, padded_bottom - padded_top),
                    segmentation_mode=segmentation_mode,
                    reliability=reliability,
                )
            )
        return glyph_windows

    def _resolve_content_box(self, image: Image.Image) -> tuple[int, int, int, int]:
        binary = image.point(lambda value: 255 if value < 245 else 0)
        bbox = binary.getbbox()
        if bbox is None:
            return (0, 0, image.width, image.height)
        return bbox

    def _segment_columns(self, image: Image.Image) -> list[tuple[int, int]]:
        width, height = image.size
        active_columns: list[bool] = []
        threshold = max(1, round(height * 0.02))
        for column_index in range(width):
            dark_pixels = 0
            for row_index in range(height):
                if image.getpixel((column_index, row_index)) < 245:
                    dark_pixels += 1
            active_columns.append(dark_pixels >= threshold)
        segments: list[tuple[int, int]] = []
        current_left: int | None = None
        for index, is_active in enumerate(active_columns):
            if is_active and current_left is None:
                current_left = index
                continue
            if not is_active and current_left is not None:
                segments.append((current_left, index))
                current_left = None
        if current_left is not None:
            segments.append((current_left, width))
        return self._merge_narrow_gaps(segments)

    def _merge_narrow_gaps(self, segments: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not segments:
            return []
        merged = [segments[0]]
        for left, right in segments[1:]:
            last_left, last_right = merged[-1]
            if left - last_right <= 2:
                merged[-1] = (last_left, right)
                continue
            merged.append((left, right))
        return merged

    def _build_fallback_segments(
        self,
        *,
        content_box: tuple[int, int, int, int],
        count: int,
    ) -> list[tuple[int, int]]:
        left, _top, right, _bottom = content_box
        width = max(1, right - left)
        step = width / max(1, count)
        segments: list[tuple[int, int]] = []
        for index in range(count):
            segment_left = left + round(index * step)
            segment_right = left + round((index + 1) * step)
            segments.append((segment_left, max(segment_left + 1, segment_right)))
        return segments

    def _to_png_bytes(self, image: Image.Image) -> bytes:
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

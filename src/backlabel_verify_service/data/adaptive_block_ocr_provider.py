from __future__ import annotations

import io
import json
import re
from dataclasses import replace
from difflib import SequenceMatcher
from statistics import mean

from backlabel_verify_service.application.models import BlockOcrHint
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.ports import OcrProvider
from backlabel_verify_service.domain.models import BoundingBox, OcrProviderResult, RecognizedTextLine


class AdaptiveBlockOcrProvider:
    # 块级 fallback 只做通用图像增强与候选选择，不掺入字段规则或业务词典。
    provider_name = "adaptive-block-paddleocr"

    def __init__(
        self,
        *,
        base_ocr_provider: OcrProvider,
        contrast_factor: float = 1.5,
        sharpen_radius: float = 1.5,
        sharpen_percent: int = 180,
        sharpen_threshold: int = 2,
    ) -> None:
        self._base_ocr_provider = base_ocr_provider
        self.model_profile = f"adaptive+{base_ocr_provider.model_profile}"
        self._contrast_factor = contrast_factor
        self._sharpen_radius = sharpen_radius
        self._sharpen_percent = sharpen_percent
        self._sharpen_threshold = sharpen_threshold

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        candidates = self._build_candidates(context)
        protected_zone_results = await self._recognize_protected_zones(context)
        mineru_text = self._extract_mineru_text(context.block_ocr_hint)
        results: list[_RouteResult] = []
        for index, candidate in enumerate(candidates):
            if candidate.static_text is not None:
                provider_result = self._build_text_prior_result(context=context, candidate=candidate)
            else:
                candidate_context = replace(
                    context,
                    filename=self._route_filename(context.filename, candidate.route_name),
                    file_bytes=candidate.image_bytes,
                )
                provider_result = await self._base_ocr_provider.recognize(candidate_context)
            score = self._score_result(
                route_name=candidate.route_name,
                result=provider_result,
                mineru_text=mineru_text,
            )
            results.append(
                _RouteResult(
                    route_name=candidate.route_name,
                    provider_result=provider_result,
                    score=score,
                    priority=index,
                    route_meta=candidate.meta,
                )
            )

        selected = max(results, key=lambda item: (item.score.total, item.score.avg_confidence, -item.priority))
        return self._merge_selected_result(
            selected=selected,
            candidates=results,
            protected_zone_results=protected_zone_results,
        )

    def _build_candidates(self, context: PipelineContext) -> list["_ImageCandidate"]:
        hint = context.block_ocr_hint
        mineru_text = self._extract_mineru_text(hint)

        try:
            from PIL import Image, ImageEnhance, ImageFilter, ImageOps
        except ImportError:
            return self._append_mineru_prior(
                [_ImageCandidate(route_name="original", image_bytes=context.file_bytes)],
                hint=hint,
                mineru_text=mineru_text,
            )

        try:
            source = Image.open(io.BytesIO(context.file_bytes)).convert("RGB")
        except Exception:
            return self._append_mineru_prior(
                [_ImageCandidate(route_name="original", image_bytes=context.file_bytes)],
                hint=hint,
                mineru_text=mineru_text,
            )

        candidates = [
            _ImageCandidate(
                route_name="original",
                image_bytes=self._image_to_png_bytes(source),
            )
        ]
        enhanced = self._enhance_image(source)
        candidates.append(
            _ImageCandidate(route_name="enhanced_full", image_bytes=self._image_to_png_bytes(enhanced))
        )

        barcode_left = self._detect_barcode_left_boundary(source)
        if barcode_left is not None:
            text_column = source.crop((0, 0, barcode_left, source.height))
            candidates.append(
                _ImageCandidate(
                    route_name="text_column_crop",
                    image_bytes=self._image_to_png_bytes(text_column),
                    meta={
                        "barcodeRegion": {
                            "left": barcode_left,
                            "top": 0,
                            "width": max(0, source.width - barcode_left),
                            "height": source.height,
                        }
                    },
                )
            )

            row_aware, row_segments = self._build_row_aware_reflow(
                source=source,
                barcode_left=barcode_left,
                hint=hint,
            )
            if row_aware is not None:
                candidates.append(
                    _ImageCandidate(
                        route_name="row_aware_reflow",
                        image_bytes=self._image_to_png_bytes(self._enhance_image(row_aware)),
                        meta={
                            "barcodeRegion": {
                                "left": barcode_left,
                                "top": 0,
                                "width": max(0, source.width - barcode_left),
                                "height": source.height,
                            },
                            "rowSegments": row_segments,
                        },
                    )
                )

        return self._append_mineru_prior(candidates, hint=hint, mineru_text=mineru_text)

    def _append_mineru_prior(
        self,
        candidates: list["_ImageCandidate"],
        *,
        hint: BlockOcrHint | None,
        mineru_text: str | None,
    ) -> list["_ImageCandidate"]:
        if not mineru_text:
            return candidates
        candidates.append(
            _ImageCandidate(
                route_name="mineru_text_prior",
                static_text=mineru_text,
                static_confidence=min(max(hint.mineru_confidence or 0.0, 0.90), 0.94) if hint is not None else 0.90,
                meta={
                    "source": "mineru",
                    "fallbackReason": hint.fallback_reason if hint is not None else None,
                },
            )
        )
        return candidates

    async def _recognize_protected_zones(self, context: PipelineContext) -> list["_ProtectedZoneResult"]:
        zones = self._build_protected_zone_candidates(context)
        results: list[_ProtectedZoneResult] = []
        for zone in zones:
            if zone.zone_type == "barcode_digits":
                result = await self._recognize_barcode_digits_zone(context=context, zone=zone)
                if result is not None:
                    results.append(result)
                continue
            zone_context = replace(
                context,
                filename=self._route_filename(context.filename, zone.route_name),
                file_bytes=zone.image_bytes,
            )
            provider_result = await self._base_ocr_provider.recognize(zone_context)
            result = self._build_protected_zone_result(zone=zone, provider_result=provider_result)
            if result is not None:
                results.append(result)
        return results

    def _build_protected_zone_candidates(self, context: PipelineContext) -> list["_ProtectedZoneCandidate"]:
        try:
            from PIL import Image
        except ImportError:
            return []

        try:
            source = Image.open(io.BytesIO(context.file_bytes)).convert("RGB")
        except Exception:
            return []

        barcode_left = self._detect_barcode_left_boundary(source)
        if barcode_left is None:
            return []

        width, height = source.size
        split_y = self._detect_barcode_top(source=source, barcode_left=barcode_left)
        footer_top = min(height, max(int(height * 0.82), int(height * 0.74)))
        barcode_top = split_y if split_y is not None else int(height * 0.34)
        barcode_bottom = min(height, max(barcode_top + 40, footer_top))

        zones: list[_ProtectedZoneCandidate] = []
        if barcode_bottom > barcode_top and width > barcode_left:
            # 条码数字只取最右侧窄条，避免把左侧护栏条和首位数字粘成一个组件。
            digit_strip_width = max(82, min(110, int((width - barcode_left) * 0.545)))
            digit_strip_left = max(barcode_left, width - digit_strip_width)
            barcode_crop = source.crop((digit_strip_left, barcode_top, width, barcode_bottom)).rotate(270, expand=True)
            enhanced_barcode_crop = self._enhance_image(barcode_crop)
            zones.append(
                _ProtectedZoneCandidate(
                    route_name="barcode_digits_zone",
                    image_bytes=self._image_to_png_bytes(enhanced_barcode_crop),
                    bounding_box=BoundingBox(
                        left=float(digit_strip_left),
                        top=float(barcode_top),
                        width=float(width - digit_strip_left),
                        height=float(barcode_bottom - barcode_top),
                    ),
                    zone_type="barcode_digits",
                    analysis_image=enhanced_barcode_crop,
                )
            )

        footer_left = max(0, barcode_left - 24)
        if footer_top < height and width > footer_left:
            footer_crop = source.crop((footer_left, footer_top, width, height))
            zones.append(
                _ProtectedZoneCandidate(
                    route_name="bottom_right_info_zone",
                    image_bytes=self._image_to_png_bytes(self._enhance_image(footer_crop)),
                    bounding_box=BoundingBox(
                        left=float(footer_left),
                        top=float(footer_top),
                        width=float(width - footer_left),
                        height=float(height - footer_top),
                    ),
                    zone_type="bottom_right_info",
                )
            )
        return zones

    async def _recognize_barcode_digits_zone(
        self,
        *,
        context: PipelineContext,
        zone: "_ProtectedZoneCandidate",
    ) -> "_ProtectedZoneResult | None":
        primary_context = replace(
            context,
            filename=self._route_filename(context.filename, zone.route_name),
            file_bytes=zone.image_bytes,
        )
        primary_provider_result = await self._base_ocr_provider.recognize(primary_context)
        primary_result = self._build_protected_zone_result(zone=zone, provider_result=primary_provider_result)
        fallback_result = await self._recognize_barcode_digits_by_components(context=context, zone=zone)
        return self._select_best_barcode_zone_result(primary_result=primary_result, fallback_result=fallback_result)

    async def _recognize_barcode_digits_by_components(
        self,
        *,
        context: PipelineContext,
        zone: "_ProtectedZoneCandidate",
    ) -> "_ProtectedZoneResult | None":
        if zone.analysis_image is None:
            return None

        try:
            from PIL import Image
        except ImportError:
            return None

        component_boxes = self._detect_barcode_digit_components(zone.analysis_image)
        if not component_boxes:
            return None

        component_digits: list[str] = []
        component_confidences: list[float] = []
        for index, component_box in enumerate(component_boxes):
            digit_image = self._build_barcode_digit_component_image(zone.analysis_image, component_box)
            digit_context = replace(
                context,
                filename=self._route_filename(context.filename, f"{zone.route_name}_digit_{index}"),
                file_bytes=self._image_to_png_bytes(digit_image),
            )
            component_result = await self._base_ocr_provider.recognize(digit_context)
            digit_text = self._normalize_barcode_component_text(component_result)
            if digit_text is None:
                return None
            component_digits.append(digit_text)
            if component_result.lines:
                component_confidences.append(mean(line.confidence for line in component_result.lines))
            else:
                component_confidences.append(0.0)

        await self._repair_leading_barcode_digit(
            context=context,
            zone=zone,
            component_boxes=component_boxes,
            component_digits=component_digits,
            component_confidences=component_confidences,
        )

        digits_text = "".join(component_digits)
        if not digits_text:
            return None

        confidence = round(mean(component_confidences), 4) if component_confidences else 0.0
        line = RecognizedTextLine(
            text=digits_text,
            confidence=confidence,
            provider_name=self.provider_name,
            bounding_box=BoundingBox(
                left=zone.bounding_box.left,
                top=zone.bounding_box.top,
                width=zone.bounding_box.width,
                height=zone.bounding_box.height,
            ),
            polygon=(
                (zone.bounding_box.left, zone.bounding_box.top),
                (zone.bounding_box.left + zone.bounding_box.width, zone.bounding_box.top),
                (zone.bounding_box.left + zone.bounding_box.width, zone.bounding_box.top + zone.bounding_box.height),
                (zone.bounding_box.left, zone.bounding_box.top + zone.bounding_box.height),
            ),
        )
        return _ProtectedZoneResult(
            route_name=zone.route_name,
            zone_type=zone.zone_type,
            line=line,
            raw_text=digits_text,
            provider_result=OcrProviderResult(
                lines=[line],
                artifact_json=json.dumps(
                    {
                        "route": zone.route_name,
                        "mode": "digit_components",
                        "digitCount": len(component_digits),
                    },
                    ensure_ascii=False,
                ),
                summary={
                    "modelProfile": self.model_profile,
                    "lineCount": len(component_digits),
                    "avgConfidence": confidence,
                    "mode": "digit_components",
                },
            ),
        )

    async def _repair_leading_barcode_digit(
        self,
        *,
        context: PipelineContext,
        zone: "_ProtectedZoneCandidate",
        component_boxes: list[tuple[int, int]],
        component_digits: list[str],
        component_confidences: list[float],
    ) -> None:
        if not component_boxes or not component_digits or not component_confidences:
            return
        if component_boxes[0][0] > 2 or component_confidences[0] >= 0.6:
            return
        recovered = await self._try_recover_leading_barcode_digit(
            context=context,
            zone=zone,
            component_boxes=component_boxes,
        )
        if recovered is None:
            return
        digit, confidence = recovered
        if confidence <= component_confidences[0]:
            return
        component_digits[0] = digit
        component_confidences[0] = confidence

    async def _try_recover_leading_barcode_digit(
        self,
        *,
        context: PipelineContext,
        zone: "_ProtectedZoneCandidate",
        component_boxes: list[tuple[int, int]],
    ) -> tuple[str, float] | None:
        if zone.analysis_image is None:
            return None
        if len(component_boxes) < 2:
            return None

        retry_right = min(zone.analysis_image.width, max(42, component_boxes[1][0] + 18))
        retry_crop = zone.analysis_image.crop((0, 0, retry_right, zone.analysis_image.height))
        retry_image = self._build_barcode_digit_component_image(retry_crop, (0, retry_crop.width - 1))
        retry_context = replace(
            context,
            filename=self._route_filename(context.filename, f"{zone.route_name}_leading_digit"),
            file_bytes=self._image_to_png_bytes(retry_image),
        )
        # 单独重试首位数字时，宁可多花一次 OCR，也要把贴边丢号补回来。
        provider_result = await self._base_ocr_provider.recognize(retry_context)
        digit = self._normalize_barcode_component_text(provider_result)
        if digit is None:
            return None
        confidence = (
            mean(line.confidence for line in provider_result.lines)
            if provider_result.lines
            else 0.0
        )
        return digit, confidence

    def _detect_barcode_digit_components(self, image) -> list[tuple[int, int]]:
        try:
            from PIL import ImageOps
        except ImportError:
            return []

        gray = ImageOps.grayscale(image)
        width, height = gray.size
        band_top = max(0, height - min(64, max(44, int(height * 0.55))))
        digit_band = gray.crop((0, band_top, width, height))
        pixels = digit_band.load()
        run_threshold = 0.04
        min_run_width = 3
        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for column in range(digit_band.width):
            dark = 0
            sample = 0
            for row in range(8, digit_band.height):
                sample += 1
                if pixels[column, row] < 210:
                    dark += 1
            dark_ratio = dark / sample if sample else 0.0
            if dark_ratio > run_threshold:
                if run_start is None:
                    run_start = column
                continue
            if run_start is not None and column - run_start >= min_run_width:
                runs.append((run_start, column))
            run_start = None
        if run_start is not None and digit_band.width - run_start >= min_run_width:
            runs.append((run_start, digit_band.width))

        merged: list[list[int]] = []
        for start, end in runs:
            if not merged or start - merged[-1][1] > 4:
                merged.append([start, end])
                continue
            merged[-1][1] = end
        component_boxes = [(start, end) for start, end in merged]
        if not 8 <= len(component_boxes) <= 14:
            return []
        return component_boxes

    def _build_barcode_digit_component_image(self, image, component_box: tuple[int, int]):
        try:
            from PIL import Image, ImageOps
        except ImportError:
            return image

        start, end = component_box
        gray = ImageOps.grayscale(image)
        width, height = gray.size
        band_top = max(0, height - min(64, max(44, int(height * 0.55))))
        digit_band = gray.crop((0, band_top, width, height))
        component_crop = digit_band.crop((max(0, start - 3), 0, min(digit_band.width, end + 3), digit_band.height))
        canvas = Image.new("L", (component_crop.width + 24, component_crop.height + 24), 255)
        canvas.paste(component_crop, (12, 12))
        return canvas

    def _normalize_barcode_component_text(self, provider_result: OcrProviderResult) -> str | None:
        joined_text = "".join(line.text for line in provider_result.lines).strip()
        if not joined_text:
            return None
        for char in joined_text:
            if char.isdigit():
                return char
        alias_map = {
            "O": "0",
            "o": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "l": "1",
            "|": "1",
            "Z": "2",
            "z": "2",
            "M": "3",
            "m": "3",
            "S": "5",
            "s": "5",
            "j": "6",
            "J": "6",
            "G": "6",
            "g": "9",
        }
        for char in joined_text:
            mapped = alias_map.get(char)
            if mapped is not None:
                return mapped
        return None

    def _select_best_barcode_zone_result(
        self,
        *,
        primary_result: "_ProtectedZoneResult | None",
        fallback_result: "_ProtectedZoneResult | None",
    ) -> "_ProtectedZoneResult | None":
        candidates = [item for item in (primary_result, fallback_result) if item is not None]
        if not candidates:
            return None
        return max(candidates, key=self._barcode_result_score)

    def _barcode_result_score(self, result: "_ProtectedZoneResult") -> tuple[int, int, int, float]:
        digits = "".join(char for char in result.line.text if char.isdigit())
        digit_count = len(digits)
        return (
            1 if digit_count == 13 else 0,
            1 if self._looks_like_ean13(digits) else 0,
            digit_count,
            result.line.confidence,
        )

    def _looks_like_ean13(self, digits: str) -> bool:
        if len(digits) != 13 or not digits.isdigit():
            return False
        values = [int(char) for char in digits]
        checksum = (
            10
            - (
                sum(values[index] for index in range(0, 12, 2))
                + sum(values[index] * 3 for index in range(1, 12, 2))
            )
            % 10
        ) % 10
        return checksum == values[-1]

    def _build_protected_zone_result(
        self,
        *,
        zone: "_ProtectedZoneCandidate",
        provider_result: OcrProviderResult,
    ) -> "_ProtectedZoneResult | None":
        joined_text = "\n".join(line.text for line in provider_result.lines).strip()
        if zone.zone_type == "barcode_digits":
            normalized_text = "".join(char for char in joined_text if char.isdigit())
            if not normalized_text:
                return None
        else:
            normalized_text = re.sub(r"\s+", " ", joined_text).strip()
            if not normalized_text:
                return None

        confidence = (
            round(mean(line.confidence for line in provider_result.lines), 4)
            if provider_result.lines
            else 0.0
        )
        line = RecognizedTextLine(
            text=normalized_text,
            confidence=confidence,
            provider_name=self.provider_name,
            bounding_box=BoundingBox(
                left=zone.bounding_box.left,
                top=zone.bounding_box.top,
                width=zone.bounding_box.width,
                height=zone.bounding_box.height,
            ),
            polygon=(
                (zone.bounding_box.left, zone.bounding_box.top),
                (zone.bounding_box.left + zone.bounding_box.width, zone.bounding_box.top),
                (zone.bounding_box.left + zone.bounding_box.width, zone.bounding_box.top + zone.bounding_box.height),
                (zone.bounding_box.left, zone.bounding_box.top + zone.bounding_box.height),
            ),
        )
        return _ProtectedZoneResult(
            route_name=zone.route_name,
            zone_type=zone.zone_type,
            line=line,
            raw_text=joined_text,
            provider_result=provider_result,
        )

    def _build_text_prior_result(
        self,
        *,
        context: PipelineContext,
        candidate: "_ImageCandidate",
    ) -> OcrProviderResult:
        hint = context.block_ocr_hint
        bbox = hint.bounding_box if hint is not None else BoundingBox(left=0, top=0, width=0, height=0)
        confidence = candidate.static_confidence or 0.90
        line = RecognizedTextLine(
            text=candidate.static_text or "",
            confidence=confidence,
            provider_name=self.provider_name,
            bounding_box=bbox,
            polygon=(
                (bbox.left, bbox.top),
                (bbox.left + bbox.width, bbox.top),
                (bbox.left + bbox.width, bbox.top + bbox.height),
                (bbox.left, bbox.top + bbox.height),
            ),
        )
        return OcrProviderResult(
            lines=[line],
            artifact_json=json.dumps(
                {
                    "route": candidate.route_name,
                    "text": candidate.static_text or "",
                    "source": "mineru",
                },
                ensure_ascii=False,
            ),
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": confidence,
            },
        )

    def _build_row_aware_reflow(
        self,
        *,
        source,
        barcode_left: int,
        hint: BlockOcrHint | None,
    ) -> tuple[object | None, list[dict[str, object]]]:
        try:
            from PIL import Image
        except ImportError:
            return None, []

        row_segments = self._collect_row_segments(hint)
        if row_segments:
            margin = 6
            row_gap = 10
            crops: list[object] = []
            serialized_segments: list[dict[str, object]] = []
            for segment in row_segments:
                crop_left = max(0, int(segment.left) - margin)
                crop_top = max(0, int(segment.top) - margin)
                crop_right = min(barcode_left, int(segment.right) + margin)
                crop_bottom = min(source.height, int(segment.bottom) + margin)
                if crop_right <= crop_left or crop_bottom <= crop_top:
                    continue
                crops.append(source.crop((crop_left, crop_top, crop_right, crop_bottom)))
                serialized_segments.append(
                    {
                        "text": segment.text,
                        "left": segment.left,
                        "top": segment.top,
                        "width": segment.right - segment.left,
                        "height": segment.bottom - segment.top,
                    }
                )
            if crops:
                canvas_width = max(crop.width for crop in crops)
                canvas_height = sum(crop.height for crop in crops) + row_gap * max(0, len(crops) - 1)
                canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
                offset_y = 0
                for crop in crops:
                    canvas.paste(crop, (0, offset_y))
                    offset_y += crop.height + row_gap
                return canvas, serialized_segments

        split_y = self._detect_barcode_top(source=source, barcode_left=barcode_left)
        if split_y is None or split_y <= 0 or split_y >= source.height:
            return None, []

        top = source.crop((0, 0, source.width, split_y))
        bottom = source.crop((0, split_y, barcode_left, source.height))
        if bottom.width <= 0 or bottom.height <= 0:
            return None, []

        canvas = Image.new("RGB", (max(top.width, bottom.width), top.height + bottom.height), "white")
        canvas.paste(top, (0, 0))
        canvas.paste(bottom, (0, top.height))
        return canvas, [
            {
                "text": "fallback_split_top",
                "left": 0,
                "top": 0,
                "width": top.width,
                "height": top.height,
            },
            {
                "text": "fallback_split_bottom",
                "left": 0,
                "top": split_y,
                "width": bottom.width,
                "height": bottom.height,
            },
        ]

    def _collect_row_segments(self, hint: BlockOcrHint | None) -> list["_RowSegment"]:
        if hint is None:
            return []
        spans = [span for span in hint.spans if span.bounding_box is not None and span.text.strip()]
        if not spans:
            return []
        ordered_spans = sorted(
            spans,
            key=lambda item: (
                item.bounding_box.top if item.bounding_box is not None else 0,
                item.bounding_box.left if item.bounding_box is not None else 0,
            ),
        )
        segments: list[_RowSegment] = []
        line_merge_threshold = 12
        for span in ordered_spans:
            bbox = span.bounding_box
            assert bbox is not None
            if not segments or abs(bbox.top - segments[-1].top) > line_merge_threshold:
                segments.append(
                    _RowSegment(
                        text=span.text.strip(),
                        left=bbox.left,
                        top=bbox.top,
                        right=bbox.left + bbox.width,
                        bottom=bbox.top + bbox.height,
                    )
                )
                continue
            current = segments[-1]
            current.text = f"{current.text} {span.text.strip()}".strip()
            current.left = min(current.left, bbox.left)
            current.top = min(current.top, bbox.top)
            current.right = max(current.right, bbox.left + bbox.width)
            current.bottom = max(current.bottom, bbox.top + bbox.height)
        return segments

    def _detect_barcode_left_boundary(self, source) -> int | None:
        try:
            from PIL import ImageOps
        except ImportError:
            return None

        gray = ImageOps.grayscale(source)
        width, height = gray.size
        pixels = gray.load()
        dark_ratios: list[float] = []
        sample_top = int(height * 0.28)
        sample_bottom = int(height * 0.9)
        for column in range(width):
            dark = 0
            sample = 0
            for row in range(sample_top, sample_bottom):
                sample += 1
                if pixels[column, row] < 90:
                    dark += 1
            dark_ratios.append(dark / sample if sample else 0.0)

        run_start: int | None = None
        search_start = int(width * 0.48)
        min_run_width = max(24, int(width * 0.08))
        for column in range(search_start, width):
            if dark_ratios[column] > 0.20:
                if run_start is None:
                    run_start = column
                continue
            if run_start is not None and column - run_start >= min_run_width:
                return max(0, run_start - 10)
            run_start = None

        if run_start is not None and width - run_start >= min_run_width:
            return max(0, run_start - 10)
        return None

    def _detect_barcode_top(self, *, source, barcode_left: int) -> int | None:
        try:
            from PIL import ImageOps
        except ImportError:
            return None

        gray = ImageOps.grayscale(source)
        width, height = gray.size
        pixels = gray.load()
        barcode_right = min(width, barcode_left + max(40, int(width * 0.28)))
        for row in range(int(height * 0.32), int(height * 0.8)):
            dark = 0
            sample = 0
            for column in range(barcode_left, barcode_right):
                sample += 1
                if pixels[column, row] < 90:
                    dark += 1
            if sample and dark / sample > 0.70:
                return max(0, row - 8)
        return None

    def _score_result(
        self,
        *,
        route_name: str,
        result: OcrProviderResult,
        mineru_text: str | None,
    ) -> "_RouteScore":
        joined_text = "\n".join(line.text for line in result.lines)
        char_count = len(joined_text.replace(" ", "").replace("\n", ""))
        avg_confidence = mean([line.confidence for line in result.lines]) if result.lines else 0.0
        punctuation_count = sum(1 for char in joined_text if char in "：:，,。、；;（）()·")
        long_digit_runs = len(re.findall(r"\d{6,}", joined_text))
        dominant_noise_lines = sum(1 for line in joined_text.splitlines() if self._is_noise_line(line))
        cjk_ratio = self._cjk_ratio(joined_text)
        mineru_similarity = self._normalized_similarity(joined_text, mineru_text)
        route_adjustment = {
            "row_aware_reflow": 2.0,
            "text_column_crop": 0.8,
            "enhanced_full": 0.2,
            "original": 0.0,
            "mineru_text_prior": -28.0,
        }.get(route_name, 0.0)
        total = (
            avg_confidence * 100
            + min(char_count, 800) * 0.03
            + min(punctuation_count, 32) * 0.25
            + cjk_ratio * 8
            + mineru_similarity * 4
            + route_adjustment
            - long_digit_runs * 10
            - dominant_noise_lines * 8
        )
        return _RouteScore(
            total=round(total, 2),
            avg_confidence=round(avg_confidence, 4),
            char_count=char_count,
            punctuation_count=punctuation_count,
            long_digit_runs=long_digit_runs,
            dominant_noise_lines=dominant_noise_lines,
            cjk_ratio=round(cjk_ratio, 4),
            mineru_similarity=round(mineru_similarity, 4),
            route_adjustment=round(route_adjustment, 2),
        )

    def _merge_selected_result(
        self,
        *,
        selected: "_RouteResult",
        candidates: list["_RouteResult"],
        protected_zone_results: list["_ProtectedZoneResult"],
    ) -> OcrProviderResult:
        selected_lines = [
            RecognizedTextLine(
                text=line.text,
                confidence=line.confidence,
                provider_name=self.provider_name,
                bounding_box=BoundingBox(
                    left=line.bounding_box.left,
                    top=line.bounding_box.top,
                    width=line.bounding_box.width,
                    height=line.bounding_box.height,
                ),
                polygon=tuple((float(x), float(y)) for x, y in line.polygon),
            )
            for line in selected.provider_result.lines
        ]
        selected_lines.extend(
            [
                RecognizedTextLine(
                    text=item.line.text,
                    confidence=item.line.confidence,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(
                        left=item.line.bounding_box.left,
                        top=item.line.bounding_box.top,
                        width=item.line.bounding_box.width,
                        height=item.line.bounding_box.height,
                    ),
                    polygon=tuple((float(x), float(y)) for x, y in item.line.polygon),
                )
                for item in protected_zone_results
            ]
        )
        summary = dict(selected.provider_result.summary)
        barcode_digits_candidate = next(
            (item for item in protected_zone_results if item.zone_type == "barcode_digits"),
            None,
        )
        bottom_right_info_candidate = next(
            (item for item in protected_zone_results if item.zone_type == "bottom_right_info"),
            None,
        )
        candidate_texts = {
            item.route_name: "\n".join(line.text for line in item.provider_result.lines)
            for item in candidates
        }
        tail_loss_signals = {
            item.route_name: {
                "lostBottomRightInfo": (
                    bottom_right_info_candidate is None
                    and self._contains_footer_marker(candidate_texts.get("original", ""))
                    and not self._contains_footer_marker(candidate_texts[item.route_name])
                ),
            }
            for item in candidates
        }
        summary.update(
            {
                "selectedRoute": selected.route_name,
                "candidateCount": len(candidates),
                "candidateScores": {
                    item.route_name: {
                        "total": item.score.total,
                        "avgConfidence": item.score.avg_confidence,
                        "charCount": item.score.char_count,
                        "punctuationCount": item.score.punctuation_count,
                        "longDigitRuns": item.score.long_digit_runs,
                        "dominantNoiseLines": item.score.dominant_noise_lines,
                        "cjkRatio": item.score.cjk_ratio,
                        "mineruSimilarity": item.score.mineru_similarity,
                        "routeAdjustment": item.score.route_adjustment,
                    }
                    for item in candidates
                },
                "baseProvider": self._base_ocr_provider.provider_name,
                "protectedZones": [item.route_name for item in protected_zone_results],
                "barcodeDigitsCandidate": (
                    {
                        "text": barcode_digits_candidate.line.text,
                        "confidence": barcode_digits_candidate.line.confidence,
                    }
                    if barcode_digits_candidate is not None
                    else None
                ),
                "bottomRightInfoCandidate": (
                    {
                        "text": bottom_right_info_candidate.line.text,
                        "confidence": bottom_right_info_candidate.line.confidence,
                    }
                    if bottom_right_info_candidate is not None
                    else None
                ),
            }
        )
        selector_signals = {
            item.route_name: {
                "avgConfidence": item.score.avg_confidence,
                "charCount": item.score.char_count,
                "punctuationCount": item.score.punctuation_count,
                "longDigitRuns": item.score.long_digit_runs,
                "dominantNoiseLines": item.score.dominant_noise_lines,
                "cjkRatio": item.score.cjk_ratio,
                "mineruSimilarity": item.score.mineru_similarity,
                "routeAdjustment": item.score.route_adjustment,
            }
            for item in candidates
        }
        route_metadata = {
            item.route_name: item.route_meta
            for item in candidates
            if item.route_meta
        }
        artifact_payload = {
            "selectedRoute": selected.route_name,
            "baseProvider": self._base_ocr_provider.provider_name,
            "candidateScores": summary["candidateScores"],
            "candidateTexts": candidate_texts,
            "selectorSignals": selector_signals,
            "routeMetadata": route_metadata,
            "protectedZones": summary["protectedZones"],
            "barcodeDigitsCandidate": summary["barcodeDigitsCandidate"],
            "bottomRightInfoCandidate": summary["bottomRightInfoCandidate"],
            "tailLossSignals": tail_loss_signals,
            "selectedArtifact": self._safe_parse_json(selected.provider_result.artifact_json),
        }
        return OcrProviderResult(
            lines=selected_lines,
            artifact_json=json.dumps(artifact_payload, ensure_ascii=False),
            summary=summary,
        )

    def _route_filename(self, filename: str, route_name: str) -> str:
        if "." not in filename:
            return f"{filename}__{route_name}"
        stem, suffix = filename.rsplit(".", 1)
        return f"{stem}__{route_name}.{suffix}"

    def _enhance_image(self, image):
        from PIL import ImageEnhance, ImageFilter, ImageOps

        return ImageEnhance.Contrast(ImageOps.grayscale(image)).enhance(self._contrast_factor).filter(
            ImageFilter.UnsharpMask(
                radius=self._sharpen_radius,
                percent=self._sharpen_percent,
                threshold=self._sharpen_threshold,
            )
        )

    def _extract_mineru_text(self, hint: BlockOcrHint | None) -> str | None:
        if hint is None:
            return None
        text = (hint.mineru_text or "").strip()
        return text or None

    def _normalized_similarity(self, left: str, right: str | None) -> float:
        if right is None:
            return 0.0
        normalized_left = self._normalize_text(left)
        normalized_right = self._normalize_text(right)
        if not normalized_left or not normalized_right:
            return 0.0
        return SequenceMatcher(a=normalized_left, b=normalized_right).ratio()

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", "", text)

    def _cjk_ratio(self, text: str) -> float:
        compact = self._normalize_text(text)
        if not compact:
            return 0.0
        cjk_count = sum(1 for char in compact if "\u4e00" <= char <= "\u9fff")
        return cjk_count / len(compact)

    def _contains_footer_marker(self, text: str) -> bool:
        return any(marker in text for marker in ("BQ-", "元气森林", "出品"))

    def _image_to_png_bytes(self, image) -> bytes:
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    def _is_noise_line(self, line: str) -> bool:
        normalized = line.strip()
        if not normalized:
            return False
        compact = normalized.replace(" ", "")
        if len(compact) < 5:
            return False
        digits = sum(1 for char in compact if char.isdigit())
        latin = sum(1 for char in compact if "A" <= char <= "Z" or "a" <= char <= "z")
        punctuation = sum(1 for char in compact if char in "-_/")
        text_like = len(compact)
        return (digits + latin + punctuation) / text_like >= 0.75

    def _safe_parse_json(self, payload: str) -> object:
        try:
            return json.loads(payload)
        except Exception:
            return payload


class _ImageCandidate:
    def __init__(
        self,
        *,
        route_name: str,
        image_bytes: bytes | None = None,
        static_text: str | None = None,
        static_confidence: float | None = None,
        meta: dict[str, object] | None = None,
    ) -> None:
        self.route_name = route_name
        self.image_bytes = image_bytes
        self.static_text = static_text
        self.static_confidence = static_confidence
        self.meta = meta or {}


class _RouteScore:
    def __init__(
        self,
        *,
        total: float,
        avg_confidence: float,
        char_count: int,
        punctuation_count: int,
        long_digit_runs: int,
        dominant_noise_lines: int,
        cjk_ratio: float,
        mineru_similarity: float,
        route_adjustment: float,
    ) -> None:
        self.total = total
        self.avg_confidence = avg_confidence
        self.char_count = char_count
        self.punctuation_count = punctuation_count
        self.long_digit_runs = long_digit_runs
        self.dominant_noise_lines = dominant_noise_lines
        self.cjk_ratio = cjk_ratio
        self.mineru_similarity = mineru_similarity
        self.route_adjustment = route_adjustment


class _RouteResult:
    def __init__(
        self,
        *,
        route_name: str,
        provider_result: OcrProviderResult,
        score: _RouteScore,
        priority: int,
        route_meta: dict[str, object] | None = None,
    ) -> None:
        self.route_name = route_name
        self.provider_result = provider_result
        self.score = score
        self.priority = priority
        self.route_meta = route_meta or {}


class _ProtectedZoneCandidate:
    def __init__(
        self,
        *,
        route_name: str,
        image_bytes: bytes,
        bounding_box: BoundingBox,
        zone_type: str,
        analysis_image=None,
    ) -> None:
        self.route_name = route_name
        self.image_bytes = image_bytes
        self.bounding_box = bounding_box
        self.zone_type = zone_type
        self.analysis_image = analysis_image


class _ProtectedZoneResult:
    def __init__(
        self,
        *,
        route_name: str,
        zone_type: str,
        line: RecognizedTextLine,
        raw_text: str,
        provider_result: OcrProviderResult,
    ) -> None:
        self.route_name = route_name
        self.zone_type = zone_type
        self.line = line
        self.raw_text = raw_text
        self.provider_result = provider_result


class _RowSegment:
    def __init__(
        self,
        *,
        text: str,
        left: float,
        top: float,
        right: float,
        bottom: float,
    ) -> None:
        self.text = text
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom

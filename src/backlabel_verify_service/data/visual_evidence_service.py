from __future__ import annotations

import hashlib
import io
import json
from typing import Any

from PIL import Image, ImageDraw

from backlabel_verify_service.application.models import (
    OutlineUnitEvidence,
    ParsedOutlineEvidence,
)
from backlabel_verify_service.application.ports import (
    OutlineEvidenceVerifier,
    OutlineSidecarParser,
    VisualEvidenceOverlayRenderer,
)
from backlabel_verify_service.data.glyph_dictionary import GlyphDictionary
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ExpectedFieldInput,
    VisualCharacterEvidence,
    VisualEvidenceLevel,
    VisualEvidenceStatus,
    VisualFieldEvidence,
    VisualVerificationResult,
)

SUPPORTED_PROFILE = "illustrator-outline/v1"
SUPPORTED_FINGERPRINT_ALGORITHM = "sha256:outline-canonical-v1"
VERIFIER_VERSION = "outline-verifier/v2"
MAX_OUTLINE_UNITS = 20_000
MAX_PATH_POINTS = 1_000_000
MAX_SIDECAR_BYTES = 16_777_216


class GlyphOutlineEvidenceVerifier:
    """把已解析轮廓映射为字段级确定性证据。"""

    def __init__(self, glyph_dictionary: GlyphDictionary | None = None) -> None:
        self._glyph_dictionary = glyph_dictionary or GlyphDictionary.empty()

    def verify(
        self,
        *,
        expected_fields: list[ExpectedFieldInput],
        layout: ParsedOutlineEvidence,
        evidence_level: VisualEvidenceLevel,
    ) -> list[VisualFieldEvidence]:
        return [
            self._build_field_evidence(
                expected_field=expected_field,
                layout=layout,
                evidence_level=evidence_level,
            )
            for expected_field in expected_fields
        ]

    def _build_field_evidence(
        self,
        *,
        expected_field: ExpectedFieldInput,
        layout: ParsedOutlineEvidence,
        evidence_level: VisualEvidenceLevel,
    ) -> VisualFieldEvidence:
        field_key = expected_field.field_key.strip()
        bounding_box = layout.regions_by_key.get(field_key)
        units = list(layout.units_by_key.get(field_key, ()))
        unresolved_reason = self._field_prerequisite_failure(
            expected_text=expected_field.expected_text,
            layout=layout,
            units=units,
        )
        if unresolved_reason is not None:
            return VisualFieldEvidence(
                field_key=field_key,
                status=VisualEvidenceStatus.UNRESOLVED,
                evidence_level=evidence_level,
                decision_reason=unresolved_reason,
                bounding_box=bounding_box,
                characters=self._unresolved_characters(expected_field.expected_text, units, unresolved_reason),
            )

        ordered_units = sorted(units, key=lambda unit: unit.reading_order if unit.reading_order is not None else -1)
        character_evidence: list[VisualCharacterEvidence] = []
        mapped_chars: list[str] = []
        has_unresolved = False
        for index, (expected_char, unit) in enumerate(zip(expected_field.expected_text, ordered_units, strict=True)):
            entry = self._glyph_dictionary.lookup(
                visual_profile_version=layout.visual_profile_version or "",
                fingerprint=unit.fingerprint or "",
            )
            candidates = list(entry.candidates) if entry is not None else []
            mapped_char = entry.approved_singleton if entry is not None else None
            if entry is None:
                reason = "glyph_fingerprint_unknown"
                has_unresolved = True
            elif entry.approval_status != "APPROVED":
                reason = "glyph_dictionary_entry_unapproved"
                has_unresolved = True
            elif mapped_char is None:
                reason = "glyph_dictionary_ambiguous"
                has_unresolved = True
            elif mapped_char == expected_char:
                reason = "glyph_matches_expected_character"
            else:
                reason = "glyph_maps_to_different_character"
            if mapped_char is not None:
                mapped_chars.append(mapped_char)
            character_evidence.append(
                VisualCharacterEvidence(
                    expected_char=expected_char,
                    observed_char=mapped_char,
                    char_index=index,
                    bounding_box=unit.bounding_box,
                    candidates=candidates,
                    outline_unit_id=unit.outline_unit_id,
                    fingerprint=unit.fingerprint,
                    status=(
                        VisualEvidenceStatus.UNRESOLVED
                        if mapped_char is None
                        else VisualEvidenceStatus.MATCH_EVIDENCE
                        if mapped_char == expected_char
                        else VisualEvidenceStatus.MISMATCH_EVIDENCE
                    ),
                    decision_reason=reason,
                )
            )
        if has_unresolved:
            status = VisualEvidenceStatus.UNRESOLVED
            reason = "field_contains_unresolved_glyphs"
        elif "".join(mapped_chars) == expected_field.expected_text:
            status = VisualEvidenceStatus.MATCH_EVIDENCE
            reason = "all_outline_glyphs_match_expected_text"
        else:
            status = VisualEvidenceStatus.MISMATCH_EVIDENCE
            reason = "all_outline_glyphs_known_but_text_differs"
        return VisualFieldEvidence(
            field_key=field_key,
            status=status,
            evidence_level=evidence_level,
            decision_reason=reason,
            bounding_box=bounding_box,
            characters=character_evidence,
        )

    def _field_prerequisite_failure(
        self,
        *,
        expected_text: str,
        layout: ParsedOutlineEvidence,
        units: list[OutlineUnitEvidence],
    ) -> str | None:
        if layout.schema_version != "outline-structure/v2":
            return layout.error or "outline_sidecar_v2_required"
        if not layout.integrity_verified:
            return layout.error or "outline_sidecar_integrity_unverified"
        if any(character.isspace() for character in expected_text):
            return "expected_text_contains_unprovable_whitespace"
        if not units:
            return "explicit_field_outline_units_unavailable"
        if len(units) != len(expected_text):
            return "outline_unit_count_mismatch"
        if any(not unit.eligible for unit in units):
            return "outline_unit_ineligible"
        if any(not unit.fingerprint for unit in units):
            return "outline_unit_fingerprint_missing"
        reading_orders = [unit.reading_order for unit in units]
        if any(order is None for order in reading_orders) or len(set(reading_orders)) != len(reading_orders):
            return "outline_reading_order_unresolved"
        return None

    def _unresolved_characters(
        self,
        expected_text: str,
        units: list[OutlineUnitEvidence],
        reason: str,
    ) -> list[VisualCharacterEvidence]:
        ordered_units = sorted(
            units,
            key=lambda unit: unit.reading_order if unit.reading_order is not None else 2**31,
        )
        return [
            VisualCharacterEvidence(
                expected_char=expected_text[index] if index < len(expected_text) else "",
                observed_char=None,
                char_index=index,
                bounding_box=unit.bounding_box,
                outline_unit_id=unit.outline_unit_id,
                fingerprint=unit.fingerprint,
                status=VisualEvidenceStatus.UNRESOLVED,
                decision_reason=reason,
            )
            for index, unit in enumerate(ordered_units)
        ]

class JsonOutlineSidecarParser:
    """只解析和校验 sidecar 合同，不参与字符判定。"""

    def parse(self, payload: bytes | None, *, image_bytes: bytes) -> ParsedOutlineEvidence:
        if not payload:
            return ParsedOutlineEvidence(None, {}, {}, error="layout_evidence_missing")
        if len(payload) > MAX_SIDECAR_BYTES:
            return ParsedOutlineEvidence(None, {}, {}, error="layout_evidence_too_large")
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return ParsedOutlineEvidence(None, {}, {}, error="layout_evidence_invalid_json")
        if not isinstance(decoded, dict):
            return ParsedOutlineEvidence(None, {}, {}, error="layout_evidence_invalid_shape")
        structure = decoded.get("outlineStructure", decoded)
        if not isinstance(structure, dict) or structure.get("hasTextSemantics") is not False:
            return ParsedOutlineEvidence(None, {}, {}, error="layout_evidence_contract_rejected")
        schema_version = structure.get("schemaVersion")
        artboard_geometry = self._parse_artboard_geometry(structure)
        if artboard_geometry is None:
            return ParsedOutlineEvidence(
                schema_version if isinstance(schema_version, str) else None,
                {},
                {},
                error="layout_evidence_invalid_artboard",
            )
        artboard_left, artboard_top, artboard_width, artboard_height = artboard_geometry
        regions = self._parse_regions(
            structure.get("objects"),
            artboard_left=artboard_left,
            artboard_top=artboard_top,
            artboard_width=artboard_width,
            artboard_height=artboard_height,
        )
        if schema_version != "outline-structure/v2":
            error = None if schema_version == "outline-structure/v1" else "layout_evidence_schema_unsupported"
            return ParsedOutlineEvidence(
                schema_version if isinstance(schema_version, str) else None,
                regions,
                {},
                error=error,
            )

        profile = structure.get("visualProfileVersion")
        algorithm = structure.get("fingerprintAlgorithm")
        truncated = structure.get("truncated") is True
        unsupported = structure.get("unsupportedReasons", [])
        reference_verified, reference_error = self._verify_reference_image(structure, image_bytes=image_bytes)
        units = self._parse_units(
            structure.get("outlineUnits"),
            artboard_left=artboard_left,
            artboard_top=artboard_top,
            artboard_width=artboard_width,
            artboard_height=artboard_height,
        )
        for field_key, field_units in units.items():
            for unit in field_units:
                if unit.bounding_box is not None:
                    regions[field_key] = self._union_box(regions.get(field_key), unit.bounding_box)
        errors: list[str] = []
        if profile != SUPPORTED_PROFILE:
            errors.append("visual_profile_unsupported")
        if algorithm != SUPPORTED_FINGERPRINT_ALGORITHM:
            errors.append("fingerprint_algorithm_unsupported")
        if not reference_verified:
            errors.append(reference_error or "reference_image_unverified")
        if truncated:
            errors.append("outline_sidecar_truncated")
        if not isinstance(unsupported, list):
            errors.append("outline_unsupported_reasons_invalid")
        if not isinstance(structure.get("outlineUnits"), list):
            errors.append("outline_units_missing")
        raw_units = structure.get("outlineUnits")
        raw_counts = structure.get("counts")
        raw_limits = structure.get("limits")
        if isinstance(raw_units, list):
            unit_ids = [item.get("outlineUnitId") for item in raw_units if isinstance(item, dict)]
            if len(raw_units) > MAX_OUTLINE_UNITS:
                errors.append("outline_unit_limit_exceeded")
            if len(unit_ids) != len(raw_units) or len(set(unit_ids)) != len(unit_ids):
                errors.append("outline_unit_ids_invalid")
        if not isinstance(raw_counts, dict) or raw_counts.get("outlineUnits") != len(raw_units or []):
            errors.append("outline_counts_invalid")
        elif not isinstance(raw_counts.get("pathPoints"), int) or raw_counts["pathPoints"] > MAX_PATH_POINTS:
            errors.append("outline_path_point_count_invalid")
        if raw_limits != {
            "maxOutlineUnits": MAX_OUTLINE_UNITS,
            "maxPathPoints": MAX_PATH_POINTS,
            "maxSidecarBytes": MAX_SIDECAR_BYTES,
        }:
            errors.append("outline_limits_contract_invalid")
        return ParsedOutlineEvidence(
            schema_version="outline-structure/v2",
            regions_by_key=regions,
            units_by_key=units,
            visual_profile_version=profile if isinstance(profile, str) else None,
            fingerprint_algorithm=algorithm if isinstance(algorithm, str) else None,
            reference_image_verified=reference_verified,
            integrity_verified=not errors,
            truncated=truncated,
            error=errors[0] if errors else None,
        )

    def _parse_artboard_geometry(self, structure: dict[str, Any]) -> tuple[float, float, float, float] | None:
        artboard = structure.get("artboard")
        rect = artboard.get("rect") if isinstance(artboard, dict) else None
        if not isinstance(rect, list) or len(rect) != 4:
            return None
        try:
            left, top, right, bottom = [float(value) for value in rect]
        except (TypeError, ValueError):
            return None
        width, height = right - left, top - bottom
        return (left, top, width, height) if width > 0 and height > 0 else None

    def _parse_regions(
        self,
        payload: Any,
        *,
        artboard_left: float,
        artboard_top: float,
        artboard_width: float,
        artboard_height: float,
    ) -> dict[str, BoundingBox]:
        regions: dict[str, BoundingBox] = {}
        if not isinstance(payload, list):
            return regions
        for item in payload:
            if not isinstance(item, dict):
                continue
            key = self._field_key(item)
            box = self._normalized_box(
                item.get("geometricBounds"),
                artboard_left=artboard_left,
                artboard_top=artboard_top,
                artboard_width=artboard_width,
                artboard_height=artboard_height,
            )
            if key and box is not None:
                regions[key] = self._union_box(regions.get(key), box)
        return regions

    def _parse_units(
        self,
        payload: Any,
        *,
        artboard_left: float,
        artboard_top: float,
        artboard_width: float,
        artboard_height: float,
    ) -> dict[str, tuple[OutlineUnitEvidence, ...]]:
        grouped: dict[str, list[OutlineUnitEvidence]] = {}
        if not isinstance(payload, list):
            return {}
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                continue
            field_key = item.get("fieldKey")
            normalized_key = field_key.strip() if isinstance(field_key, str) else None
            fingerprint = item.get("fingerprint")
            if not isinstance(fingerprint, str) or len(fingerprint) != 64:
                fingerprint = None
            elif any(character not in "0123456789abcdefABCDEF" for character in fingerprint):
                fingerprint = None
            reasons_payload = item.get("eligibilityReasons", item.get("unsupportedReasons", []))
            reasons = tuple(str(value) for value in reasons_payload) if isinstance(reasons_payload, list) else ("eligibility_reasons_invalid",)
            if fingerprint is None:
                reasons = (*reasons, "fingerprint_invalid")
            eligible = item.get("eligible") is True and not reasons
            reading_order = item.get("readingOrder")
            if isinstance(reading_order, bool) or not isinstance(reading_order, int):
                reading_order = None
            unit_id = item.get("outlineUnitId", item.get("unitId", f"outline-unit:{index}"))
            unit = OutlineUnitEvidence(
                outline_unit_id=str(unit_id),
                field_key=normalized_key,
                fingerprint=fingerprint.lower() if fingerprint else None,
                bounding_box=self._normalized_box(
                    item.get("geometricBounds"),
                    artboard_left=artboard_left,
                    artboard_top=artboard_top,
                    artboard_width=artboard_width,
                    artboard_height=artboard_height,
                ),
                eligible=eligible,
                eligibility_reasons=reasons,
                reading_order=reading_order,
            )
            if normalized_key:
                grouped.setdefault(normalized_key, []).append(unit)
        return {key: tuple(value) for key, value in grouped.items()}

    def _verify_reference_image(self, structure: dict[str, Any], *, image_bytes: bytes) -> tuple[bool, str | None]:
        reference = structure.get("referenceImage", structure.get("referencePng"))
        if not isinstance(reference, dict):
            return False, "reference_image_metadata_missing"
        if reference.get("verified") is not True:
            return False, str(reference.get("failureReason") or "reference_image_not_verified")
        expected_hash = reference.get("sha256")
        width = reference.get("width")
        height = reference.get("height")
        ppi = reference.get("ppi")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            return False, "reference_image_hash_missing"
        try:
            actual_width, actual_height = Image.open(io.BytesIO(image_bytes)).size
        except Exception:
            return False, "reference_image_invalid"
        if hashlib.sha256(image_bytes).hexdigest() != expected_hash.lower():
            return False, "reference_image_hash_mismatch"
        if width != actual_width or height != actual_height:
            return False, "reference_image_dimensions_mismatch"
        if not isinstance(ppi, (int, float)) or isinstance(ppi, bool) or ppi <= 0:
            return False, "reference_image_ppi_invalid"
        return True, None

    def _normalized_box(
        self,
        payload: Any,
        *,
        artboard_left: float,
        artboard_top: float,
        artboard_width: float,
        artboard_height: float,
    ) -> BoundingBox | None:
        if not isinstance(payload, list) or len(payload) != 4:
            return None
        try:
            left, top, right, bottom = [float(value) for value in payload]
        except (TypeError, ValueError):
            return None
        width, height = right - left, top - bottom
        if width <= 0 or height <= 0:
            return None
        return BoundingBox(
            left=max(0.0, min(1.0, (left - artboard_left) / artboard_width)),
            top=max(0.0, min(1.0, (artboard_top - top) / artboard_height)),
            width=max(0.0, min(1.0, width / artboard_width)),
            height=max(0.0, min(1.0, height / artboard_height)),
        )

    def _field_key(self, item: dict[str, Any]) -> str | None:
        explicit = item.get("fieldKey")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        name = item.get("name")
        if not isinstance(name, str):
            return None
        normalized = name.strip()
        for prefix in ("BT_", "field_", "FIELD_"):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
        return normalized or None

    def _union_box(self, current: BoundingBox | None, incoming: BoundingBox) -> BoundingBox:
        if current is None:
            return incoming
        left = min(current.left, incoming.left)
        top = min(current.top, incoming.top)
        right = max(current.left + current.width, incoming.left + incoming.width)
        bottom = max(current.top + current.height, incoming.top + incoming.height)
        return BoundingBox(left=left, top=top, width=right - left, height=bottom - top)

class PillowVisualEvidenceOverlayRenderer:
    """只负责把解析后的框渲染为 overlay 和未知字形联系表。"""

    def render_overlay(self, *, image_bytes: bytes, fields: list[VisualFieldEvidence]) -> bytes | None:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        except Exception:
            return None
        draw = ImageDraw.Draw(image)
        for field in fields:
            if field.bounding_box is not None:
                color = {
                    VisualEvidenceStatus.MATCH_EVIDENCE: "#1f9d55",
                    VisualEvidenceStatus.MISMATCH_EVIDENCE: "#dc2626",
                    VisualEvidenceStatus.UNRESOLVED: "#eab308",
                }[field.status]
                self._draw_box(draw, image, field.bounding_box, color, 3)
            for character in field.characters:
                if character.bounding_box is not None:
                    color = "#eab308" if character.status == VisualEvidenceStatus.UNRESOLVED else "#f97316"
                    self._draw_box(draw, image, character.bounding_box, color, 2)
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    def render_unknown_glyph_contact_sheet(
        self,
        *,
        image_bytes: bytes,
        visual_evidence: VisualVerificationResult,
    ) -> bytes | None:
        try:
            source = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception:
            return None
        boxes = [
            character.bounding_box
            for field in visual_evidence.fields
            for character in field.characters
            if character.bounding_box is not None
            and character.decision_reason in {"glyph_fingerprint_unknown", "glyph_dictionary_entry_unapproved"}
        ]
        if not boxes:
            return None
        tile_size, padding, columns = 128, 8, 6
        rows = (len(boxes) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_size, rows * tile_size), "white")
        for index, box in enumerate(boxes):
            left = max(0, round(box.left * source.width))
            top = max(0, round(box.top * source.height))
            right = min(source.width, round((box.left + box.width) * source.width))
            bottom = min(source.height, round((box.top + box.height) * source.height))
            if right <= left or bottom <= top:
                continue
            crop = source.crop((left, top, right, bottom))
            crop.thumbnail((tile_size - 2 * padding, tile_size - 2 * padding), Image.Resampling.LANCZOS)
            cell_left = (index % columns) * tile_size + (tile_size - crop.width) // 2
            cell_top = (index // columns) * tile_size + (tile_size - crop.height) // 2
            sheet.paste(crop, (cell_left, cell_top))
        output = io.BytesIO()
        sheet.save(output, format="PNG")
        return output.getvalue()

    def _draw_box(self, draw: ImageDraw.ImageDraw, image: Image.Image, box: BoundingBox, color: str, width: int) -> None:
        left = round(box.left * image.width)
        top = round(box.top * image.height)
        right = round((box.left + box.width) * image.width)
        bottom = round((box.top + box.height) * image.height)
        draw.rectangle((left, top, max(left + 1, right), max(top + 1, bottom)), outline=color, width=width)


class OutlineStructureVisualEvidenceService:
    """组合 sidecar 解析、轮廓验证和渲染端口；不读取 OCR 结果。"""

    provider_name = "outline-structure-visual-evidence"

    def __init__(
        self,
        glyph_dictionary: GlyphDictionary | None = None,
        *,
        parser: OutlineSidecarParser | None = None,
        verifier: OutlineEvidenceVerifier | None = None,
        overlay_renderer: VisualEvidenceOverlayRenderer | None = None,
    ) -> None:
        self._glyph_dictionary = glyph_dictionary or GlyphDictionary.empty()
        self._parser = parser or JsonOutlineSidecarParser()
        self._verifier = verifier or GlyphOutlineEvidenceVerifier(self._glyph_dictionary)
        self._overlay_renderer = overlay_renderer or PillowVisualEvidenceOverlayRenderer()

    async def assess(
        self,
        *,
        image_bytes: bytes,
        expected_fields: list[ExpectedFieldInput],
        verification_result: object,
        layout_evidence_bytes: bytes | None,
    ) -> tuple[VisualVerificationResult, bytes | None]:
        del verification_result  # 轮廓验证不得依赖 OCR 的识别结果。
        layout = self._parser.parse(layout_evidence_bytes, image_bytes=image_bytes)
        evidence_level = (
            VisualEvidenceLevel.PROFILE_ASSISTED
            if layout.schema_version == "outline-structure/v2"
            else VisualEvidenceLevel.STRUCTURE_ASSISTED
            if layout.regions_by_key
            else VisualEvidenceLevel.PIXELS_ONLY
        )
        fields = self._verifier.verify(
            expected_fields=expected_fields,
            layout=layout,
            evidence_level=evidence_level,
        )
        unknown_glyphs = [
            {
                "fieldKey": field.field_key,
                "outlineUnitId": character.outline_unit_id,
                "fingerprint": character.fingerprint,
                "boundingBox": self._box_payload(character.bounding_box),
                "reason": character.decision_reason,
            }
            for field in fields
            for character in field.characters
            if character.decision_reason in {"glyph_fingerprint_unknown", "glyph_dictionary_entry_unapproved"}
        ]
        ambiguous_count = sum(
            1
            for field in fields
            for character in field.characters
            if character.decision_reason == "glyph_dictionary_ambiguous"
        )
        result = VisualVerificationResult(
            evidence_level=evidence_level,
            fields=fields,
            layout_evidence_error=layout.error,
            evidence_source=(
                "outline-sidecar-v2"
                if layout.schema_version == "outline-structure/v2"
                else "outline-sidecar-v1"
                if layout.schema_version == "outline-structure/v1"
                else "outline-sidecar-unavailable"
            ),
            verifier_version=VERIFIER_VERSION,
            visual_profile_version=layout.visual_profile_version,
            reference_image_verified=layout.reference_image_verified,
            dictionary_version=self._glyph_dictionary.version,
            dictionary_digest=self._glyph_dictionary.digest,
            unknown_glyph_count=len(unknown_glyphs),
            ambiguous_glyph_count=ambiguous_count,
            unknown_glyphs=unknown_glyphs,
        )
        return result, self._overlay_renderer.render_overlay(image_bytes=image_bytes, fields=fields)

    def render_unknown_glyph_contact_sheet(
        self,
        *,
        image_bytes: bytes,
        visual_evidence: VisualVerificationResult,
    ) -> bytes | None:
        return self._overlay_renderer.render_unknown_glyph_contact_sheet(
            image_bytes=image_bytes,
            visual_evidence=visual_evidence,
        )

    def _box_payload(self, box: BoundingBox | None) -> dict[str, float] | None:
        if box is None:
            return None
        return {"left": box.left, "top": box.top, "width": box.width, "height": box.height}

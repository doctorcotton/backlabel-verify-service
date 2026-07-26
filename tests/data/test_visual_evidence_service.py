from __future__ import annotations

import hashlib
import json

import pytest
from PIL import Image

from backlabel_verify_service.data.glyph_dictionary import GlyphDictionary
from backlabel_verify_service.data.visual_evidence_service import (
    OutlineStructureVisualEvidenceService,
)
from backlabel_verify_service.domain.models import (
    ExpectedFieldInput,
    FieldVerificationResult,
    VerificationResult,
    VerificationStatus,
    VerificationSummary,
)


def _png_bytes() -> bytes:
    import io

    output = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(output, format="PNG")
    return output.getvalue()


def _verification(actual_text: str) -> VerificationResult:
    return VerificationResult(
        status=VerificationStatus.REVIEW,
        summary=VerificationSummary(checked_field_count=1, pass_count=0, fail_count=0, review_count=1),
        items=[
            FieldVerificationResult(
                field_key="product_code",
                expected_text="A0B1",
                actual_text=actual_text,
                recognized_text=actual_text,
                status=VerificationStatus.REVIEW,
                matched_rule="verbatim_match",
                decision_reason="manual_gate_required",
            )
        ],
    )


async def test_outline_structure_v1_with_profile_still_cannot_produce_match_or_mismatch() -> None:
    sidecar = {
        "outlineStructure": {
            "schemaVersion": "outline-structure/v1",
            "hasTextSemantics": False,
            "visualProfileVersion": "profile-2026-07",
            "artboard": {"index": 0, "name": "标签", "rect": [0, 100, 200, 0]},
            "objects": [
                {
                    "objectId": "pageItem:1",
                    "name": "BT_product_code",
                    "fieldKey": "product_code",
                    "typename": "GroupItem",
                    "geometricBounds": [20, 80, 180, 40],
                    "parentChain": ["Layer:标签"],
                }
            ],
        }
    }
    result, overlay = await OutlineStructureVisualEvidenceService().assess(
        image_bytes=_png_bytes(),
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("AOB1"),
        layout_evidence_bytes=json.dumps(sidecar).encode(),
    )

    assert result.evidence_level == "STRUCTURE_ASSISTED"
    field = result.fields[0]
    assert field.status == "UNRESOLVED"
    assert field.decision_reason == "outline_sidecar_v2_required"
    assert field.bounding_box is not None
    assert overlay is not None
    assert overlay.startswith(b"\x89PNG")


async def test_outline_structure_without_profile_never_claims_match() -> None:
    sidecar = {
        "schemaVersion": "outline-structure/v1",
        "hasTextSemantics": False,
        "artboard": {"index": 0, "name": "标签", "rect": [0, 100, 200, 0]},
        "objects": [
            {
                "objectId": "pageItem:1",
                "name": "BT_product_code",
                "typename": "GroupItem",
                "geometricBounds": [20, 80, 180, 40],
                "parentChain": [],
            }
        ],
    }
    result, _ = await OutlineStructureVisualEvidenceService().assess(
        image_bytes=_png_bytes(),
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("A0B1"),
        layout_evidence_bytes=json.dumps(sidecar).encode(),
    )

    assert result.evidence_level == "STRUCTURE_ASSISTED"
    assert result.fields[0].status == "UNRESOLVED"
    assert result.fields[0].decision_reason == "outline_sidecar_v2_required"


def _v2_sidecar(image_bytes: bytes) -> dict[str, object]:
    fingerprints = [character * 64 for character in "abcd"]
    return {
        "outlineStructure": {
            "schemaVersion": "outline-structure/v2",
            "hasTextSemantics": False,
            "visualProfileVersion": "illustrator-outline/v1",
            "fingerprintAlgorithm": "sha256:outline-canonical-v1",
            "artboard": {"index": 0, "name": "标签", "rect": [0, 100, 200, 0]},
            "referenceImage": {
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
                "width": 200,
                "height": 100,
                "ppi": 600,
                "verified": True,
            },
            "objects": [
                {
                    "objectId": "pageItem:1",
                    "fieldKey": "product_code",
                    "geometricBounds": [20, 80, 180, 40],
                }
            ],
            "outlineUnits": [
                {
                    "outlineUnitId": f"glyph:{index}",
                    "fieldKey": "product_code",
                    "fingerprint": fingerprint,
                    "geometricBounds": [20 + index * 40, 80, 60 + index * 40, 40],
                    "eligible": True,
                    "eligibilityReasons": [],
                    "readingOrder": index,
                }
                for index, fingerprint in enumerate(fingerprints)
            ],
            "truncated": False,
            "unsupportedReasons": [],
            "limits": {
                "maxOutlineUnits": 20000,
                "maxPathPoints": 1000000,
                "maxSidecarBytes": 16777216,
            },
            "counts": {"outlineUnits": 4, "pathPoints": 16},
        }
    }


def _dictionary(*, mapped_text: str = "A0B1") -> GlyphDictionary:
    return GlyphDictionary.from_payload(
        {
            "schemaVersion": "glyph-dictionary/v1",
            "dictionaryVersion": "test-v1",
            "entries": [
                {
                    "visualProfileVersion": "illustrator-outline/v1",
                    "fingerprint": fingerprint * 64,
                    "candidates": [character],
                    "approvalStatus": "APPROVED",
                    "source": "unit-test",
                }
                for fingerprint, character in zip("abcd", mapped_text, strict=True)
            ],
        }
    )


async def test_v2_singleton_dictionary_matches_without_using_ocr_text() -> None:
    image_bytes = _png_bytes()
    result, _ = await OutlineStructureVisualEvidenceService(_dictionary()).assess(
        image_bytes=image_bytes,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("完全错误的 OCR 文本"),
        layout_evidence_bytes=json.dumps(_v2_sidecar(image_bytes)).encode(),
    )

    assert result.reference_image_verified is True
    assert result.fields[0].status == "MATCH_EVIDENCE"
    assert result.fields[0].characters[0].outline_unit_id == "glyph:0"
    assert result.fields[0].characters[0].bounding_box is not None


async def test_v2_known_different_glyphs_are_deterministic_mismatch() -> None:
    image_bytes = _png_bytes()
    result, _ = await OutlineStructureVisualEvidenceService(_dictionary(mapped_text="AOB1")).assess(
        image_bytes=image_bytes,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("A0B1"),
        layout_evidence_bytes=json.dumps(_v2_sidecar(image_bytes)).encode(),
    )

    assert result.fields[0].status == "MISMATCH_EVIDENCE"
    assert result.fields[0].characters[1].observed_char == "O"


async def test_v2_hash_mismatch_and_empty_dictionary_are_unresolved() -> None:
    image_bytes = _png_bytes()
    sidecar = _v2_sidecar(image_bytes)
    sidecar["outlineStructure"]["referenceImage"]["sha256"] = "0" * 64
    result, _ = await OutlineStructureVisualEvidenceService().assess(
        image_bytes=image_bytes,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("A0B1"),
        layout_evidence_bytes=json.dumps(sidecar).encode(),
    )

    assert result.reference_image_verified is False
    assert result.fields[0].status == "UNRESOLVED"
    assert result.fields[0].decision_reason == "reference_image_hash_mismatch"


async def test_v2_unknown_fingerprint_and_ambiguous_mapping_are_unresolved() -> None:
    image_bytes = _png_bytes()
    unknown_result, _ = await OutlineStructureVisualEvidenceService().assess(
        image_bytes=image_bytes,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("A0B1"),
        layout_evidence_bytes=json.dumps(_v2_sidecar(image_bytes)).encode(),
    )
    ambiguous_dictionary = GlyphDictionary.from_payload(
        {
            "schemaVersion": "glyph-dictionary/v1",
            "dictionaryVersion": "ambiguous-v1",
            "entries": [
                {
                    "visualProfileVersion": "illustrator-outline/v1",
                    "fingerprint": fingerprint * 64,
                    "candidates": [character, "X"],
                    "approvalStatus": "APPROVED",
                    "source": "unit-test",
                }
                for fingerprint, character in zip("abcd", "A0B1", strict=True)
            ],
        }
    )
    ambiguous_result, _ = await OutlineStructureVisualEvidenceService(ambiguous_dictionary).assess(
        image_bytes=image_bytes,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A0B1")],
        verification_result=_verification("A0B1"),
        layout_evidence_bytes=json.dumps(_v2_sidecar(image_bytes)).encode(),
    )

    assert unknown_result.fields[0].status == "UNRESOLVED"
    assert unknown_result.unknown_glyph_count == 4
    assert ambiguous_result.fields[0].status == "UNRESOLVED"
    assert ambiguous_result.ambiguous_glyph_count == 4


@pytest.mark.parametrize(
    ("mutation", "expected_text", "reason"),
    [
        ("truncated", "A0B1", "outline_sidecar_truncated"),
        ("rotation", "A0B1", "outline_unit_ineligible"),
        ("order", "A0B1", "outline_reading_order_unresolved"),
        ("count", "A0B", "outline_unit_count_mismatch"),
        ("whitespace", "A 01", "expected_text_contains_unprovable_whitespace"),
    ],
)
async def test_v2_unsafe_layout_conditions_are_unresolved(
    mutation: str,
    expected_text: str,
    reason: str,
) -> None:
    image_bytes = _png_bytes()
    sidecar = _v2_sidecar(image_bytes)
    structure = sidecar["outlineStructure"]
    if mutation == "truncated":
        structure["truncated"] = True
    elif mutation == "rotation":
        structure["outlineUnits"][0]["eligible"] = False
        structure["outlineUnits"][0]["eligibilityReasons"] = ["rotation"]
    elif mutation == "order":
        structure["outlineUnits"][1]["readingOrder"] = 0

    result, _ = await OutlineStructureVisualEvidenceService(_dictionary()).assess(
        image_bytes=image_bytes,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text=expected_text)],
        verification_result=_verification(expected_text),
        layout_evidence_bytes=json.dumps(sidecar).encode(),
    )

    assert result.fields[0].status == "UNRESOLVED"
    assert result.fields[0].decision_reason == reason

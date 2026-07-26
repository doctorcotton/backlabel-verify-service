from __future__ import annotations

import base64
from pathlib import Path

from backlabel_verify_service.data.glyph_dictionary import GlyphDictionary
from backlabel_verify_service.data.visual_evidence_service import (
    OutlineStructureVisualEvidenceService,
)
from backlabel_verify_service.domain.models import ExpectedFieldInput

FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "batchtag_outline_v2_manifest.json"
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


async def test_batchtag_v2_manifest_contract_drives_deterministic_match() -> None:
    dictionary = GlyphDictionary.from_payload(
        {
            "schemaVersion": "glyph-dictionary/v1",
            "dictionaryVersion": "contract-v1",
            "entries": [
                {
                    "visualProfileVersion": "illustrator-outline/v1",
                    "fingerprint": "a" * 64,
                    "candidates": ["A"],
                    "approvalStatus": "APPROVED",
                    "source": "batchtag-contract-fixture",
                }
            ],
        }
    )

    result, _ = await OutlineStructureVisualEvidenceService(dictionary).assess(
        image_bytes=PNG_BYTES,
        expected_fields=[ExpectedFieldInput(field_key="product_code", expected_text="A")],
        verification_result=object(),
        layout_evidence_bytes=FIXTURE_PATH.read_bytes(),
    )

    assert result.reference_image_verified is True
    assert result.fields[0].status == "MATCH_EVIDENCE"
    assert result.fields[0].characters[0].outline_unit_id == "outline-unit:1"

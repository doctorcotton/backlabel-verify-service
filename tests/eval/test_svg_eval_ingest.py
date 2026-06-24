from __future__ import annotations

import json
from pathlib import Path

import pytest

from backlabel_verify_service.eval.svg_eval_ingest import (
    build_manifest_entries,
    load_contract_payload,
    load_field_specs,
    render_svg_to_png_bytes,
)


CONTRACT_SVG = Path("tests/红包电解质水-有糖版-标签-青柠6.0-ZHA-202501223-制表符、取消串联 (2).svg")
FIELDS_JSON = Path("eval/agent_vlm_verbatim/fields/qingning_sugar_backlabel.fields.json")
OUTLINE_SVG = Path("eval/agent_vlm_verbatim/sources/qingning_sugar_backlabel.svg")


def test_render_outline_svg_produces_high_resolution_png() -> None:
    png_bytes, scale = render_svg_to_png_bytes(
        OUTLINE_SVG.read_text(encoding="utf-8"),
        max_longest_side=4000.0,
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    width = int.from_bytes(png_bytes[16:20], "big")
    height = int.from_bytes(png_bytes[20:24], "big")
    assert width >= 3000
    assert height >= 2000
    assert scale > 1.0


def test_build_manifest_entries_maps_contract_bbox_to_png_scale() -> None:
    contract_payload = load_contract_payload(CONTRACT_SVG.read_text(encoding="utf-8"))
    assert contract_payload is not None
    field_specs = load_field_specs(FIELDS_JSON)
    entries = build_manifest_entries(
        sample_slug="qingning_sugar_backlabel",
        png_path=Path("eval/agent_vlm_verbatim/samples/qingning_sugar_backlabel.png"),
        field_specs=field_specs[:1],
        contract_payload=contract_payload,
        render_scale=6.0,
        tags=("qingning",),
    )
    assert len(entries) == 1
    bbox = entries[0]["goldenBoundingBox"]
    assert bbox["width"] > 100
    assert entries[0]["fieldKey"] == "ingredients"


def test_qingning_eval_manifest_matches_ingested_fields() -> None:
    manifest = json.loads(Path("eval/agent_vlm_verbatim/manifest.json").read_text(encoding="utf-8"))
    qingning_items = [
        item for item in manifest if str(item["imagePath"]).endswith("qingning_sugar_backlabel.png")
    ]
    field_keys = {item["fieldKey"] for item in qingning_items}
    assert field_keys == {
        "ingredients",
        "nutrition_nrv",
        "nutrition_value_column",
        "nutrition_label_column",
        "nutrition_main_table",
        "promo_copy",
        "standard_and_storage",
    }

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backlabel_verify_service.data.source_document_preprocessor import (
    ResvgSourceDocumentPreprocessor,
)
from backlabel_verify_service.domain.models import BoundingBox

CONTRACT_METADATA_PATTERN = re.compile(
    r'<metadata xmlns="" id="pv-text-slot-region-contract">(.*?)</metadata>',
    re.DOTALL,
)
DEFAULT_EVAL_MANIFEST_PATH = Path("eval/agent_vlm_verbatim/manifest.json")
DEFAULT_EVAL_SAMPLES_DIR = Path("eval/agent_vlm_verbatim/samples")
DEFAULT_EVAL_SOURCES_DIR = Path("eval/agent_vlm_verbatim/sources")


@dataclass(slots=True, frozen=True)
class FieldSpec:
    field_key: str
    slot_id: str
    expected_text: str


@dataclass(slots=True, frozen=True)
class IngestResult:
    sample_id: str
    svg_path: Path
    png_path: Path
    manifest_path: Path
    render_scale: float
    png_width: int
    png_height: int
    field_count: int


def load_contract_payload(svg_text: str) -> dict[str, Any] | None:
    match = CONTRACT_METADATA_PATTERN.search(svg_text)
    if match is None:
        return None
    payload = json.loads(match.group(1))
    return payload if isinstance(payload, dict) else None


def load_field_specs(fields_json_path: Path) -> list[FieldSpec]:
    payload = json.loads(fields_json_path.read_text(encoding="utf-8"))
    fields = payload.get("fields")
    if not isinstance(fields, list):
        raise ValueError(f"{fields_json_path} 缺少 fields 数组")
    specs: list[FieldSpec] = []
    for item in fields:
        if not isinstance(item, dict):
            continue
        field_key = str(item.get("fieldKey", "")).strip()
        slot_id = str(item.get("slotId", "")).strip()
        expected_text = str(item.get("expectedText", ""))
        if not field_key or not slot_id:
            continue
        specs.append(FieldSpec(field_key=field_key, slot_id=slot_id, expected_text=expected_text))
    if not specs:
        raise ValueError(f"{fields_json_path} 未解析到任何字段")
    return specs


def resolve_render_scale(svg_text: str, *, max_longest_side: float) -> float:
    view_box_match = re.search(
        r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s*"',
        svg_text,
    )
    if view_box_match is None:
        return 1.0
    view_box_width = float(view_box_match.group(1))
    view_box_height = float(view_box_match.group(2))
    longest_side = max(view_box_width, view_box_height)
    if longest_side <= 0:
        return 1.0
    return max(1.0, min(max_longest_side / longest_side, max_longest_side / longest_side))


def prepare_svg_for_render(svg_text: str, *, max_longest_side: float) -> tuple[str, float]:
    view_box_match = re.search(
        r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s*"',
        svg_text,
    )
    if view_box_match is None:
        return svg_text, 1.0

    view_box_width = float(view_box_match.group(1))
    view_box_height = float(view_box_match.group(2))
    longest_side = max(view_box_width, view_box_height)
    if longest_side <= 0:
        return svg_text, 1.0

    scale = max(1.0, max_longest_side / longest_side)
    target_width = max(1, round(view_box_width * scale))
    target_height = max(1, round(view_box_height * scale))
    prepared = re.sub(
        r"<svg\b",
        f'<svg width="{target_width}" height="{target_height}"',
        svg_text,
        count=1,
    )
    return prepared, scale


def render_svg_to_png_bytes(svg_text: str, *, max_longest_side: float) -> tuple[bytes, float]:
    prepared_svg, scale = prepare_svg_for_render(svg_text, max_longest_side=max_longest_side)
    preprocessor = ResvgSourceDocumentPreprocessor()
    png_bytes = bytes(preprocessor._renderer(prepared_svg))
    return png_bytes, scale


def _read_png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("渲染结果不是有效 PNG")
    width = int.from_bytes(png_bytes[16:20], "big")
    height = int.from_bytes(png_bytes[20:24], "big")
    return width, height


def _scale_bbox(bbox: BoundingBox, scale: float) -> BoundingBox:
    return BoundingBox(
        left=round(bbox.left * scale),
        top=round(bbox.top * scale),
        width=max(1, round(bbox.width * scale)),
        height=max(1, round(bbox.height * scale)),
    )


def _binding_lookup(contract_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    bindings: dict[str, dict[str, Any]] = {}
    logical_bindings = contract_payload.get("logicalBindings")
    if isinstance(logical_bindings, list):
        for item in logical_bindings:
            if isinstance(item, dict) and item.get("slotId"):
                bindings[str(item["slotId"])] = item
    return bindings


def _build_bbox(payload: object) -> BoundingBox | None:
    if not isinstance(payload, dict):
        return None
    try:
        return BoundingBox(
            left=float(payload["x"]),
            top=float(payload["y"]),
            width=float(payload["width"]),
            height=float(payload["height"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def build_manifest_entries(
    *,
    sample_slug: str,
    png_path: Path,
    field_specs: list[FieldSpec],
    contract_payload: dict[str, Any],
    render_scale: float,
    tags: tuple[str, ...],
) -> list[dict[str, object]]:
    bindings = _binding_lookup(contract_payload)
    entries: list[dict[str, object]] = []
    for spec in field_specs:
        binding = bindings.get(spec.slot_id)
        if binding is None:
            raise ValueError(f"契约中找不到 slotId: {spec.slot_id} (field={spec.field_key})")
        logical_text = str(binding.get("logicalText", ""))
        if logical_text != spec.expected_text:
            # fields.json 是人工维护基准；若与契约文字不一致，以 fields.json 为准并保留契约 bbox。
            golden_visible_text = spec.expected_text
        else:
            golden_visible_text = logical_text
        bbox = _build_bbox(binding.get("bbox"))
        if bbox is None:
            raise ValueError(f"slotId={spec.slot_id} 缺少 bbox")
        scaled_bbox = _scale_bbox(bbox, render_scale)
        entries.append(
            {
                "sampleId": f"{sample_slug}_{spec.field_key}_pass",
                "imagePath": str(png_path).replace("\\", "/"),
                "fieldKey": spec.field_key,
                "goldenVisibleText": golden_visible_text,
                "expectedText": spec.expected_text,
                "comparisonRule": "verbatim_match",
                "expectedStatus": "PASS",
                "goldenBoundingBox": {
                    "left": scaled_bbox.left,
                    "top": scaled_bbox.top,
                    "width": scaled_bbox.width,
                    "height": scaled_bbox.height,
                },
                "tags": [*tags, "pass", spec.field_key],
            }
        )
    return entries


def merge_manifest_entries(
    manifest_path: Path,
    *,
    new_entries: list[dict[str, object]],
    replace_sample_slug: str | None = None,
) -> list[dict[str, object]]:
    existing: list[dict[str, object]] = []
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            existing = payload
    if replace_sample_slug:
        prefix = f"{replace_sample_slug}_"
        existing = [item for item in existing if not str(item.get("sampleId", "")).startswith(prefix)]
    merged = [*existing, *new_entries]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return merged


def ingest_svg_eval_sample(
    *,
    svg_path: Path,
    sample_slug: str,
    fields_json_path: Path,
    contract_svg_path: Path | None = None,
    manifest_path: Path = DEFAULT_EVAL_MANIFEST_PATH,
    samples_dir: Path = DEFAULT_EVAL_SAMPLES_DIR,
    sources_dir: Path = DEFAULT_EVAL_SOURCES_DIR,
    max_longest_side: float = 4000.0,
    replace_existing: bool = True,
    extra_tags: tuple[str, ...] = (),
) -> IngestResult:
    if not svg_path.exists():
        raise FileNotFoundError(svg_path)

    svg_text = svg_path.read_text(encoding="utf-8")
    field_specs = load_field_specs(fields_json_path)

    contract_source = contract_svg_path or svg_path
    contract_payload = load_contract_payload(contract_source.read_text(encoding="utf-8"))
    if contract_payload is None:
        raise ValueError(
            f"无法从 {contract_source} 读取 pv-text-slot-region-contract；"
            "转曲 SVG 请通过 --contract-svg 指定带契约的参考文件"
        )

    sources_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    target_svg_name = f"{sample_slug}.svg"
    target_svg_path = sources_dir / target_svg_name
    target_svg_path.write_text(svg_text, encoding="utf-8")

    png_bytes, render_scale = render_svg_to_png_bytes(svg_text, max_longest_side=max_longest_side)
    png_width, png_height = _read_png_dimensions(png_bytes)
    target_png_path = samples_dir / f"{sample_slug}.png"
    target_png_path.write_bytes(png_bytes)

    entries = build_manifest_entries(
        sample_slug=sample_slug,
        png_path=target_png_path,
        field_specs=field_specs,
        contract_payload=contract_payload,
        render_scale=render_scale,
        tags=(*extra_tags, sample_slug, "real_fixture"),
    )
    merge_manifest_entries(
        manifest_path,
        new_entries=entries,
        replace_sample_slug=sample_slug if replace_existing else None,
    )

    return IngestResult(
        sample_id=sample_slug,
        svg_path=target_svg_path,
        png_path=target_png_path,
        manifest_path=manifest_path,
        render_scale=render_scale,
        png_width=png_width,
        png_height=png_height,
        field_count=len(entries),
    )

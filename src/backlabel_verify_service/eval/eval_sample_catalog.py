from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_EVAL_MANIFEST_PATH = Path("eval/agent_vlm_verbatim/manifest.json")
DEFAULT_EVAL_SAMPLES_DIR = Path("eval/agent_vlm_verbatim/samples")
SAMPLE_JSON_SUFFIX = ".sample.json"


def sample_json_path_for_slug(samples_dir: Path, sample_slug: str) -> Path:
    return samples_dir / f"{sample_slug}{SAMPLE_JSON_SUFFIX}"


def default_image_file_for_slug(sample_slug: str) -> str:
    return f"{sample_slug}.png"


def _validate_sample_payload(
    *,
    sample_path: Path,
    payload: dict[str, Any],
    samples_dir: Path,
) -> str:
    sample_slug = str(payload.get("sampleSlug", "")).strip()
    if not sample_slug:
        raise ValueError(f"{sample_path}: 缺少 sampleSlug")
    expected_name = f"{sample_slug}{SAMPLE_JSON_SUFFIX}"
    if sample_path.name != expected_name:
        raise ValueError(f"{sample_path}: 文件名应为 {expected_name}")

    image_file = str(payload.get("imageFile", default_image_file_for_slug(sample_slug))).strip()
    if not image_file:
        raise ValueError(f"{sample_path}: imageFile 不能为空")
    image_path = samples_dir / image_file
    if not image_path.is_file():
        raise ValueError(f"{sample_path}: 找不到配对图片 {image_path}")

    fields = payload.get("fields")
    if not isinstance(fields, list) or not fields:
        raise ValueError(f"{sample_path}: fields 必须是非空数组")

    seen_field_keys: set[str] = set()
    for index, field in enumerate(fields):
        if not isinstance(field, dict):
            raise ValueError(f"{sample_path}: fields[{index}] 必须是对象")
        field_key = str(field.get("fieldKey", "")).strip()
        if not field_key:
            raise ValueError(f"{sample_path}: fields[{index}] 缺少 fieldKey")
        if field_key in seen_field_keys:
            raise ValueError(f"{sample_path}: 重复 fieldKey={field_key}")
        seen_field_keys.add(field_key)
        if "expectedText" not in field:
            raise ValueError(f"{sample_path}: fields[{index}] 缺少 expectedText")
        bbox = field.get("goldenBoundingBox")
        if not isinstance(bbox, dict):
            raise ValueError(f"{sample_path}: fields[{index}] 缺少 goldenBoundingBox")
        for key in ("left", "top", "width", "height"):
            if key not in bbox:
                raise ValueError(f"{sample_path}: fields[{index}].goldenBoundingBox 缺少 {key}")

    tags = payload.get("tags", [])
    if tags is not None and not isinstance(tags, list):
        raise ValueError(f"{sample_path}: tags 必须是数组")

    return image_file


def compile_sample_entries(
    *,
    sample_path: Path,
    samples_dir: Path,
    repo_root: Path,
) -> list[dict[str, object]]:
    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{sample_path}: 根节点必须是对象")

    sample_slug = str(payload["sampleSlug"]).strip()
    image_file = _validate_sample_payload(sample_path=sample_path, payload=payload, samples_dir=samples_dir)
    image_path = (samples_dir / image_file).resolve()
    rel_image_path = image_path.relative_to(repo_root.resolve()).as_posix()

    sample_tags = [str(tag) for tag in payload.get("tags", [])]
    base_tags = [sample_slug, "real_fixture", *sample_tags]

    entries: list[dict[str, object]] = []
    for field in payload["fields"]:
        field_key = str(field["fieldKey"]).strip()
        expected_text = str(field["expectedText"])
        golden_visible_text = str(field.get("goldenVisibleText", expected_text))
        expected_status = str(field.get("expectedStatus", "PASS")).upper()
        comparison_rule = str(field.get("comparisonRule", "verbatim_match"))
        bbox = field["goldenBoundingBox"]
        entries.append(
            {
                "sampleId": f"{sample_slug}_{field_key}_{expected_status.lower()}",
                "imagePath": rel_image_path,
                "fieldKey": field_key,
                "goldenVisibleText": golden_visible_text,
                "expectedText": expected_text,
                "comparisonRule": comparison_rule,
                "expectedStatus": expected_status,
                "goldenBoundingBox": {
                    "left": float(bbox["left"]),
                    "top": float(bbox["top"]),
                    "width": float(bbox["width"]),
                    "height": float(bbox["height"]),
                },
                "tags": [*base_tags, expected_status.lower(), field_key],
            }
        )
    return entries


def discover_sample_json_paths(samples_dir: Path) -> list[Path]:
    return sorted(samples_dir.glob(f"*{SAMPLE_JSON_SUFFIX}"))


def compile_eval_manifest(
    *,
    samples_dir: Path = DEFAULT_EVAL_SAMPLES_DIR,
    manifest_path: Path = DEFAULT_EVAL_MANIFEST_PATH,
    repo_root: Path | None = None,
) -> list[dict[str, object]]:
    root = (repo_root or Path.cwd()).resolve()
    sample_paths = discover_sample_json_paths(samples_dir)
    if not sample_paths:
        raise ValueError(f"{samples_dir} 下没有找到 *{SAMPLE_JSON_SUFFIX}")

    merged: list[dict[str, object]] = []
    for sample_path in sample_paths:
        merged.extend(
            compile_sample_entries(
                sample_path=sample_path,
                samples_dir=samples_dir,
                repo_root=root,
            )
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return merged


def manifest_to_sample_payload(
    *,
    sample_slug: str,
    manifest_entries: list[dict[str, object]],
    tags: list[str] | None = None,
) -> dict[str, object]:
    matched = [item for item in manifest_entries if str(item.get("sampleId", "")).startswith(f"{sample_slug}_")]
    if not matched:
        raise ValueError(f"manifest 中找不到 sampleSlug={sample_slug} 的条目")

    image_paths = {str(item["imagePath"]) for item in matched}
    if len(image_paths) != 1:
        raise ValueError(f"sampleSlug={sample_slug} 对应多个 imagePath: {sorted(image_paths)}")

    image_path = Path(next(iter(image_paths)))
    image_file = image_path.name
    fields: list[dict[str, object]] = []
    for item in sorted(matched, key=lambda row: str(row.get("fieldKey", ""))):
        fields.append(
            {
                "fieldKey": item["fieldKey"],
                "expectedText": item["expectedText"],
                "goldenVisibleText": item.get("goldenVisibleText", item["expectedText"]),
                "comparisonRule": item.get("comparisonRule", "verbatim_match"),
                "expectedStatus": item.get("expectedStatus", "PASS"),
                "goldenBoundingBox": item["goldenBoundingBox"],
            }
        )

    payload_tags = list(tags or [])
    for item in matched:
        for tag in item.get("tags", []):
            tag_text = str(tag)
            if tag_text in {sample_slug, "real_fixture", "pass", "fail", "review"}:
                continue
            if tag_text in {str(field["fieldKey"]) for field in fields}:
                continue
            if tag_text not in payload_tags:
                payload_tags.append(tag_text)

    return {
        "sampleSlug": sample_slug,
        "imageFile": image_file,
        "tags": payload_tags,
        "fields": fields,
    }

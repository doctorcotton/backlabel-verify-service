from __future__ import annotations

import json
from pathlib import Path

import pytest

from backlabel_verify_service.eval.eval_sample_catalog import (
    compile_eval_manifest,
    compile_sample_entries,
    discover_sample_json_paths,
)


SAMPLES_DIR = Path("eval/agent_vlm_verbatim/samples")


def test_discover_sample_json_paths() -> None:
    paths = discover_sample_json_paths(SAMPLES_DIR)
    assert paths
    assert all(path.name.endswith(".sample.json") for path in paths)


def test_compile_sample_entries_requires_paired_png() -> None:
    sample_path = SAMPLES_DIR / "baola_bear_npj_classic_v2.sample.json"
    entries = compile_sample_entries(
        sample_path=sample_path,
        samples_dir=SAMPLES_DIR,
        repo_root=Path.cwd(),
    )
    assert len(entries) == 5
    assert entries[0]["imagePath"] == "eval/agent_vlm_verbatim/samples/baola_bear_npj_classic_v2.png"
    assert entries[0]["comparisonRule"] == "verbatim_match"
    assert entries[0]["expectedStatus"] == "PASS"


def test_compile_eval_manifest_includes_all_samples() -> None:
    manifest_path = Path("eval/agent_vlm_verbatim/manifest.compiled.json")
    entries = compile_eval_manifest(
        samples_dir=SAMPLES_DIR,
        manifest_path=manifest_path,
        repo_root=Path.cwd(),
    )
    qingning_count = sum(
        1 for item in entries if str(item["imagePath"]).endswith("qingning_sugar_backlabel.png")
    )
    baola_count = sum(
        1 for item in entries if str(item["imagePath"]).endswith("baola_bear_npj_classic_v2.png")
    )
    assert qingning_count == 7
    assert baola_count == 5
    assert len(entries) == 12
    manifest_path.unlink()


def test_qingning_sample_json_matches_manifest_field_keys() -> None:
    payload = json.loads((SAMPLES_DIR / "qingning_sugar_backlabel.sample.json").read_text(encoding="utf-8"))
    field_keys = {field["fieldKey"] for field in payload["fields"]}
    assert field_keys == {
        "ingredients",
        "nutrition_nrv",
        "nutrition_value_column",
        "nutrition_label_column",
        "nutrition_main_table",
        "promo_copy",
        "standard_and_storage",
    }


def test_invalid_sample_json_missing_png(tmp_path: Path) -> None:
    sample_path = tmp_path / "demo.sample.json"
    sample_path.write_text(
        json.dumps(
            {
                "sampleSlug": "demo",
                "imageFile": "demo.png",
                "fields": [
                    {
                        "fieldKey": "ingredients",
                        "expectedText": "配料：水",
                        "goldenBoundingBox": {"left": 0, "top": 0, "width": 1, "height": 1},
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="找不到配对图片"):
        compile_sample_entries(sample_path=sample_path, samples_dir=tmp_path, repo_root=tmp_path)

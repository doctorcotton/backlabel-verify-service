from __future__ import annotations

import argparse
import json
from pathlib import Path

from backlabel_verify_service.eval.svg_eval_ingest import (
    DEFAULT_EVAL_MANIFEST_PATH,
    ingest_svg_eval_sample,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将 SVG 背标入库为 agent_vlm_verbatim 测评集：高分辨率 PNG + 字段 manifest"
    )
    parser.add_argument("svg_path", type=Path, help="源 SVG（可为转曲版）")
    parser.add_argument("--sample-slug", required=True, help="样本短名，如 qingning_sugar_backlabel")
    parser.add_argument(
        "--fields-json",
        type=Path,
        required=True,
        help="人工维护的字段内容 JSON（含 fieldKey / slotId / expectedText）",
    )
    parser.add_argument(
        "--contract-svg",
        type=Path,
        default=None,
        help="可选，带 pv-text-slot-region-contract 的参考 SVG（转曲版无契约时必填）",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_EVAL_MANIFEST_PATH)
    parser.add_argument(
        "--max-longest-side",
        type=float,
        default=4000.0,
        help="PNG 最长边像素上限，默认 4000",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="额外 tags，可重复传入",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="不替换同 sample slug 的旧 manifest 条目",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = ingest_svg_eval_sample(
        svg_path=args.svg_path,
        sample_slug=args.sample_slug,
        fields_json_path=args.fields_json,
        contract_svg_path=args.contract_svg,
        manifest_path=args.manifest,
        max_longest_side=args.max_longest_side,
        replace_existing=not args.keep_existing,
        extra_tags=tuple(args.tag),
    )
    print(
        json.dumps(
            {
                "sampleSlug": result.sample_id,
                "svgPath": str(result.svg_path),
                "pngPath": str(result.png_path),
                "manifestPath": str(result.manifest_path),
                "renderScale": result.render_scale,
                "pngSize": [result.png_width, result.png_height],
                "fieldCount": result.field_count,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

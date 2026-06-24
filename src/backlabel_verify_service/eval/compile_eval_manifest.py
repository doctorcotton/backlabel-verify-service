from __future__ import annotations

import argparse
from pathlib import Path

from backlabel_verify_service.eval.eval_sample_catalog import (
    DEFAULT_EVAL_MANIFEST_PATH,
    DEFAULT_EVAL_SAMPLES_DIR,
    compile_eval_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 eval/agent_vlm_verbatim/samples/*.sample.json 编译生成 manifest.json"
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_EVAL_SAMPLES_DIR,
        help=f"样本目录，默认 {DEFAULT_EVAL_SAMPLES_DIR}",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_EVAL_MANIFEST_PATH,
        help=f"输出 manifest 路径，默认 {DEFAULT_EVAL_MANIFEST_PATH}",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="仓库根目录，用于生成 imagePath 相对路径",
    )
    args = parser.parse_args()

    entries = compile_eval_manifest(
        samples_dir=args.samples_dir,
        manifest_path=args.manifest_path,
        repo_root=args.repo_root,
    )
    print(f"已写入 {len(entries)} 条测评条目 -> {args.manifest_path}")


if __name__ == "__main__":
    main()

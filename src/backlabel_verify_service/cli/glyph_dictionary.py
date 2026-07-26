from __future__ import annotations

import argparse
import json
from pathlib import Path

from backlabel_verify_service.data.glyph_dictionary import GlyphDictionary


def main() -> None:
    parser = argparse.ArgumentParser(description="校验或合并只读字形字典")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="校验字形字典")
    validate_parser.add_argument("path", type=Path)

    merge_parser = subparsers.add_parser("merge", help="离线合并人工审批映射")
    merge_parser.add_argument("--base", type=Path, required=True)
    merge_parser.add_argument("--mappings", type=Path, required=True)
    merge_parser.add_argument("--output", type=Path, required=True)
    merge_parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if args.command == "validate":
        dictionary = GlyphDictionary.from_path(args.path)
        print(json.dumps({"dictionaryVersion": dictionary.version, "digest": dictionary.digest}, ensure_ascii=False))
        return
    _merge(
        base_path=args.base,
        mappings_path=args.mappings,
        output_path=args.output,
        version=args.version,
    )


def _merge(*, base_path: Path, mappings_path: Path, output_path: Path, version: str) -> None:
    base_payload = json.loads(base_path.read_text(encoding="utf-8"))
    # 合并前先严格校验基线，防止用坏字典继续生成版本。
    GlyphDictionary.from_payload(base_payload)
    mappings_payload = json.loads(mappings_path.read_text(encoding="utf-8"))
    if not isinstance(mappings_payload, dict) or mappings_payload.get("schemaVersion") != "glyph-mappings/v1":
        raise RuntimeError("人工映射 schemaVersion 必须是 glyph-mappings/v1")
    mapping_entries = mappings_payload.get("entries")
    if not isinstance(mapping_entries, list):
        raise RuntimeError("人工映射 entries 必须是数组")

    merged: dict[tuple[str, str], dict[str, object]] = {}
    for entry in [*base_payload["entries"], *mapping_entries]:
        if not isinstance(entry, dict):
            raise RuntimeError("字形映射条目必须是对象")
        key = (str(entry.get("visualProfileVersion", "")), str(entry.get("fingerprint", "")).lower())
        merged[key] = dict(entry)
    output_payload = {
        "schemaVersion": "glyph-dictionary/v1",
        "dictionaryVersion": version,
        "entries": [merged[key] for key in sorted(merged)],
    }
    GlyphDictionary.from_payload(output_payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output_payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

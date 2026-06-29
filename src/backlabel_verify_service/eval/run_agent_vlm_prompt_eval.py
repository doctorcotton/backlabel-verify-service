from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.agent_provider_registry import AgentOcrProviderRegistry
from backlabel_verify_service.eval.agent_vlm_verbatim_benchmark import (
    DEFAULT_EVAL_MANIFEST_PATH,
    load_benchmark_manifest,
    run_prompt_benchmark,
    validate_live_samples,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 agent_vlm_only prompt 测评集（人工维护的真实样本）")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_EVAL_MANIFEST_PATH,
        help=f"测评集 manifest 路径，默认 {DEFAULT_EVAL_MANIFEST_PATH}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可选，将 summary + failures 写入 JSON 文件",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="并行样本数，默认读 EVAL_BENCHMARK_CONCURRENCY 或 1",
    )
    return parser


async def _main_async(manifest_path: Path, output_path: Path | None, concurrency: int | None) -> int:
    samples = load_benchmark_manifest(manifest_path)
    validation_errors = validate_live_samples(samples)
    if validation_errors:
        for message in validation_errors:
            print(message, file=sys.stderr)
        return 2

    provider_names = [client.provider_name for client in AgentOcrProviderRegistry().list_clients()]

    summary, results, failures = await run_prompt_benchmark(
        samples=samples,
        service_factory=lambda _sample: VerificationApplicationService.build_agent_field_eval(),
        provider_metadata={
            "locatorModel": os.getenv("AGENT_LOCATOR_MODEL")
            or os.getenv("AGENT_MANAGER_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "unknown",
            "model": os.getenv("AGENT_LOCATOR_MODEL")
            or os.getenv("AGENT_MANAGER_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "unknown",
            "baseUrl": os.getenv("AGENT_LOCATOR_BASE_URL")
            or os.getenv("AGENT_MANAGER_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "unknown",
        },
        provider_names_for_sample=lambda _sample: provider_names,
        concurrency=concurrency,
    )
    report = {"summary": summary, "results": results, "failures": failures}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if not failures else 1


def main() -> None:
    args = _build_parser().parse_args()
    raise SystemExit(asyncio.run(_main_async(args.manifest, args.output, args.concurrency)))


if __name__ == "__main__":
    main()

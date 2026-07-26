from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from backlabel_verify_service.bootstrap.service_builder import (
    build_agent_field_eval_service,
)
from backlabel_verify_service.data.agent_env_loader import AgentEnvLoader
from backlabel_verify_service.data.agent_provider_registry import (
    AgentOcrProviderRegistry,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    load_agent_runtime_settings,
)
from backlabel_verify_service.eval.agent_vlm_verbatim_benchmark import (
    DEFAULT_EVAL_MANIFEST_PATH,
    REPORT_SCHEMA_VERSION,
    collect_dataset_diagnostics,
    load_benchmark_manifest,
    run_prompt_benchmark,
    validate_live_samples,
)
from backlabel_verify_service.eval.preflight import preflight_passed, run_eval_preflight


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
        help="并行样本数，默认读 EVAL_BENCHMARK_CONCURRENCY 或 3",
    )
    parser.add_argument("--profile", default=None, help="Agent Profile 名称，例如 jojo 或 legacy")
    parser.add_argument("--preflight-only", action="store_true", help="只执行配置、runtime 和远端能力预检")
    return parser


async def _main_async(
    manifest_path: Path,
    output_path: Path | None,
    concurrency: int | None,
    profile: str | None = None,
    preflight_only: bool = False,
) -> int:
    AgentEnvLoader(repo_root=Path.cwd()).load()
    samples = load_benchmark_manifest(manifest_path)
    dataset_diagnostics = collect_dataset_diagnostics(samples)
    validation_errors = validate_live_samples(samples)
    if validation_errors:
        for message in validation_errors:
            print(message, file=sys.stderr)
        return 2

    settings = load_agent_runtime_settings(profile)
    preflight_checks = await run_eval_preflight(settings)
    preflight_payload = [check.to_dict() for check in preflight_checks]
    if preflight_only or not preflight_passed(preflight_checks):
        report = {
            "schemaVersion": REPORT_SCHEMA_VERSION,
            "profile": settings.active_profile,
            "preflight": preflight_payload,
            "datasetDiagnostics": dataset_diagnostics,
        }
        _emit_report(report, output_path)
        return 0 if preflight_only and preflight_passed(preflight_checks) else 2

    shared_clients = AgentOcrProviderRegistry(settings=settings).list_clients()
    provider_names = [client.provider_name for client in shared_clients]

    summary, results, failures = await run_prompt_benchmark(
        samples=samples,
        service_factory=lambda _sample: build_agent_field_eval_service(
            agent_runtime_settings=settings,
            agent_ocr_clients=shared_clients,
        ),
        provider_metadata={
            "locatorModel": settings.locator.model,
            "model": settings.locator.model,
            "baseUrl": settings.locator.base_url,
        },
        provider_names_for_sample=lambda _sample: provider_names,
        concurrency=concurrency,
    )
    report = {
        "schemaVersion": REPORT_SCHEMA_VERSION,
        "profile": settings.active_profile,
        "preflight": preflight_payload,
        "datasetDiagnostics": dataset_diagnostics,
        "summary": summary,
        "results": results,
        "failures": failures,
    }
    _emit_report(report, output_path)
    return 0 if not failures else 1


def _emit_report(report: dict[str, object], output_path: Path | None) -> None:
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    print(serialized)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")


def main() -> None:
    args = _build_parser().parse_args()
    raise SystemExit(
        asyncio.run(
            _main_async(
                args.manifest,
                args.output,
                args.concurrency,
                args.profile,
                args.preflight_only,
            )
        )
    )


if __name__ == "__main__":
    main()

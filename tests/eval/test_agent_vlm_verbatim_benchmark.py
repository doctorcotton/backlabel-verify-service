from __future__ import annotations

from pathlib import Path

from backlabel_verify_service.application.models import (
    TaskKind,
    TaskStatus,
    VerificationTask,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    PipelineProfile,
    VerificationError,
    VerificationStatus,
)
from backlabel_verify_service.eval.agent_vlm_verbatim_benchmark import (
    REPORT_SCHEMA_VERSION,
    BenchmarkSample,
    _classify_quality_failure,
    _sample_contract_diagnostics,
    _summarize_tokens_by_stage,
    load_benchmark_manifest,
    run_prompt_benchmark,
)

FIXTURE_MANIFEST_PATH = Path("tests/fixtures/agent_vlm_verbatim/manifest.json")


class FailedPromptEvalService:
    def __init__(self, *, message: str = "tool failed") -> None:
        self._task: VerificationTask | None = None
        self._message = message
        from backlabel_verify_service.observability.telemetry import (
            InMemoryTelemetryRecorder,
        )

        class _UseCase:
            telemetry_recorder = InMemoryTelemetryRecorder()

        self._use_case = _UseCase()

    async def submit_agent_verification_task(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        expected_fields,
        document_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        del filename, file_bytes, content_type, expected_fields, document_id, debug
        self._task = VerificationTask(
            task_id="task_1",
            trace_id="trace_1",
            document_id="doc_1",
            pipeline_profile=PipelineProfile.AGENT_VLM_ONLY,
            filename="fixture.png",
            content_type="image/png",
            template_id=None,
            debug=True,
            status=TaskStatus.FAILED,
            task_kind=TaskKind.AGENT_VERIFICATION,
            error=VerificationError(
                code="TASK_EXECUTION_FAILED",
                message=self._message,
                retryable=False,
            ),
        )
        return self._task

    async def run_task(self, task_id: str) -> None:
        del task_id

    async def get_task(self, task_id: str) -> VerificationTask | None:
        del task_id
        return self._task


async def test_run_prompt_benchmark_serializes_verification_error_without_model_dump() -> None:
    sample = load_benchmark_manifest(FIXTURE_MANIFEST_PATH)[0]

    summary, results, failures = await run_prompt_benchmark(
        samples=[sample],
        service_factory=lambda _sample: FailedPromptEvalService(),
        provider_metadata={"model": "kimi-k2.6", "baseUrl": "https://api.moonshot.cn/v1"},
        provider_names_for_sample=lambda _sample: [],
    )

    assert summary["sampleCount"] == 0
    assert summary["schemaVersion"] == REPORT_SCHEMA_VERSION
    assert summary["manifestSampleCount"] == 1
    assert summary["attemptedCount"] == 1
    assert summary["successCount"] == 0
    assert summary["abortedCount"] == 0
    assert summary["taskFailureCount"] == 1
    assert summary["recognitionFailureCount"] == 0
    assert results == []
    assert failures[0]["failureType"] == "task_error"
    assert failures[0]["sampleId"] == sample.sample_id
    assert failures[0]["taskStatus"] == "FAILED"
    assert failures[0]["error"] == {
        "code": "TASK_EXECUTION_FAILED",
        "message": "tool failed",
        "retryable": False,
    }
    assert "elapsedMs" in failures[0]
    assert "stageBreakdownMs" in failures[0]
    assert "tokenUsage" in failures[0]


async def test_run_prompt_benchmark_aborts_after_three_identical_system_failures() -> None:
    samples = load_benchmark_manifest(FIXTURE_MANIFEST_PATH)[:4]

    summary, results, failures = await run_prompt_benchmark(
        samples=samples,
        service_factory=lambda _sample: FailedPromptEvalService(),
        provider_metadata={"model": "test", "baseUrl": "test://provider"},
        provider_names_for_sample=lambda _sample: [],
        concurrency=3,
    )

    assert results == []
    assert len(failures) == 3
    assert summary["manifestSampleCount"] == 4
    assert summary["attemptedCount"] == 3
    assert summary["abortedCount"] == 1
    assert "TASK_EXECUTION_FAILED" in summary["abortReason"]


async def test_run_prompt_benchmark_ignores_dynamic_request_id_when_aborting() -> None:
    samples = load_benchmark_manifest(FIXTURE_MANIFEST_PATH)[:4]
    request_ids = iter(("request-a", "request-b", "request-c"))

    summary, results, failures = await run_prompt_benchmark(
        samples=samples,
        service_factory=lambda _sample: FailedPromptEvalService(
            message=f"Error code: 401 - 无效的令牌 (request id: {next(request_ids)})"
        ),
        provider_metadata={"model": "test", "baseUrl": "test://provider"},
        provider_names_for_sample=lambda _sample: [],
        concurrency=3,
    )

    assert results == []
    assert len(failures) == 3
    assert summary["attemptedCount"] == 3
    assert summary["abortedCount"] == 1
    assert "<request-id>" in summary["abortReason"]


def test_summarize_tokens_by_stage_groups_prompt_and_completion() -> None:
    rows = _summarize_tokens_by_stage(
        [
            {"stage_name": "field_region_candidates", "prompt_tokens": 100, "completion_tokens": 20},
            {"stage_name": "field_provider_matrix", "prompt_tokens": 80, "completion_tokens": 40},
            {"stage_name": "field_region_candidates", "prompt_tokens": 50, "completion_tokens": 10},
        ]
    )
    assert rows[0]["stageName"] == "field_region_candidates"
    assert rows[0]["promptTokens"] == 150
    assert rows[0]["completionTokens"] == 30
    assert rows[0]["totalTokens"] == 180


def test_classify_quality_failure_distinguishes_empty_provider_text() -> None:
    category = _classify_quality_failure(
        failed_checks=["recognized_text", "verification_status"],
        provider_diagnostics=[
            {
                "providerName": "jojo-ocr",
                "rawText": "",
                "auditedText": "",
                "errorMessage": None,
                "rationale": "model_returned_empty_text",
            }
        ],
        dataset_diagnostics=[],
    )

    assert category == "provider_empty_text"

    empty_contract_category = _classify_quality_failure(
        failed_checks=["recognized_text"],
        provider_diagnostics=[
            {
                "providerName": "jojo-ocr",
                "rawText": None,
                "auditedText": "",
                "errorMessage": "provider OCR 输出文字为空",
                "rationale": "provider_output_invalid",
            }
        ],
        dataset_diagnostics=[],
    )
    invalid_json_category = _classify_quality_failure(
        failed_checks=["recognized_text"],
        provider_diagnostics=[
            {
                "providerName": "jojo-ocr",
                "errorMessage": "provider OCR 输出不是合法 JSON",
                "rationale": "provider_output_invalid",
            }
        ],
        dataset_diagnostics=[],
    )

    assert empty_contract_category == "provider_empty_text"
    assert invalid_json_category == "provider_output_invalid"


def test_sample_contract_diagnostics_separates_error_and_placeholder_warning() -> None:
    sample = BenchmarkSample(
        sample_id="bad-pass",
        image_path=Path("fixture.png"),
        field_key="ingredients",
        golden_visible_text="图上文字",
        expected_text="错误期望",
        comparison_rule=ComparisonRule.VERBATIM_MATCH,
        expected_status=VerificationStatus.PASS,
        golden_bounding_box=BoundingBox(left=0, top=0, width=1, height=1),
        tags=(),
    )

    diagnostics = _sample_contract_diagnostics(sample)

    assert {item["code"] for item in diagnostics} == {
        "PASS_TEXT_CONTRACT_MISMATCH",
        "PLACEHOLDER_GOLDEN_BOUNDING_BOX",
    }
    assert {item["severity"] for item in diagnostics} == {"error", "warning"}

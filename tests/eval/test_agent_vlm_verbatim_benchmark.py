from __future__ import annotations

from pathlib import Path

from backlabel_verify_service.application.models import TaskKind, TaskStatus, VerificationTask
from backlabel_verify_service.domain.models import PipelineProfile, VerificationError
from backlabel_verify_service.eval.agent_vlm_verbatim_benchmark import load_benchmark_manifest, run_prompt_benchmark

FIXTURE_MANIFEST_PATH = Path("tests/fixtures/agent_vlm_verbatim/manifest.json")


class FailedPromptEvalService:
    def __init__(self) -> None:
        self._task: VerificationTask | None = None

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
                message="tool failed",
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

    summary, failures = await run_prompt_benchmark(
        samples=[sample],
        service_factory=lambda _sample: FailedPromptEvalService(),
        provider_metadata={"model": "kimi-k2.6", "baseUrl": "https://api.moonshot.cn/v1"},
        provider_names_for_sample=lambda _sample: [],
    )

    assert summary["sampleCount"] == 0
    assert summary["taskFailureCount"] == 1
    assert summary["recognitionFailureCount"] == 0
    assert failures == [
        {
            "failureType": "task_error",
            "sampleId": sample.sample_id,
            "taskStatus": "FAILED",
            "error": {
                "code": "TASK_EXECUTION_FAILED",
                "message": "tool failed",
                "retryable": False,
            },
        }
    ]

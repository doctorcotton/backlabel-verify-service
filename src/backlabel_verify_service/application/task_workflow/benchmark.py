from __future__ import annotations

from uuid import uuid4

from backlabel_verify_service.application.models import (
    PipelineBenchmarkFieldComparison,
    PipelineBenchmarkFieldResult,
    PipelineBenchmarkPipelineResult,
    VerificationBenchmarkResult,
)
from backlabel_verify_service.application.pipeline_registry import (
    PipelineNotSupportedError,
)
from backlabel_verify_service.domain.models import (
    ExpectedFieldInput,
    FieldVerificationResult,
    PipelineProfile,
    VerificationStatus,
)


class BenchmarkWorkflow:
    def __init__(
        self,
        *,
        agent_verify_document_use_case,
        agent_block_verify_document_use_case,
        submit_without_dispatch,
        run_task,
        get_task,
        resolve_expected_fields,
    ) -> None:
        self._agent_verify_document_use_case = agent_verify_document_use_case
        self._agent_block_verify_document_use_case = agent_block_verify_document_use_case
        self._submit_without_dispatch = submit_without_dispatch
        self._run_task = run_task
        self._get_task = get_task
        self._resolve_expected_fields = resolve_expected_fields

    async def run_verification_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str,
        template_id: str | None,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> VerificationBenchmarkResult:
        if not pipeline_profiles:
            raise ValueError("benchmark 至少需要一条 pipeline")

        expected_fields = await self._resolve_expected_fields(
            document_id=document_id,
            template_id=template_id,
        )
        expected_field_inputs = [
            ExpectedFieldInput(
                field_key=field.field_key,
                expected_text=field.expected_text,
                comparison_rule=field.comparison_rule,
                required=True,
                review_confidence_threshold=field.review_confidence_threshold,
            )
            for field in expected_fields
        ]
        pipeline_results = [
            await self._run_benchmark_pipeline(
                filename=filename,
                file_bytes=file_bytes,
                content_type=content_type,
                document_id=document_id,
                expected_fields=expected_field_inputs,
                pipeline_profile=pipeline_profile,
                debug=debug,
            )
            for pipeline_profile in pipeline_profiles
        ]
        return VerificationBenchmarkResult(
            document_id=document_id,
            template_id=template_id,
            pipeline_results=pipeline_results,
            field_comparisons=self._build_benchmark_field_comparisons(
                expected_fields=expected_field_inputs,
                pipeline_results=pipeline_results,
            ),
        )

    async def run_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> list[object]:
        results: list[object] = []
        for pipeline_profile in pipeline_profiles:
            task = await self._submit_without_dispatch(
                filename=filename,
                file_bytes=file_bytes,
                content_type=content_type,
                document_id=document_id,
                pipeline_profile=pipeline_profile,
                template_id=None,
                debug=debug,
            )
            await self._run_task(task.task_id)
            finished_task = await self._get_task(task.task_id)
            if finished_task is not None:
                results.append(finished_task)
        return results

    async def _run_benchmark_pipeline(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str,
        expected_fields: list[ExpectedFieldInput],
        pipeline_profile: PipelineProfile,
        debug: bool,
    ) -> PipelineBenchmarkPipelineResult:
        if pipeline_profile == PipelineProfile.AGENT_VLM_ONLY:
            if self._agent_verify_document_use_case is None:
                raise PipelineNotSupportedError(pipeline_profile.value)
            execution = await self._agent_verify_document_use_case.execute(
                filename=filename,
                content_type=content_type,
                source_file_bytes=file_bytes,
                expected_fields=expected_fields,
                document_id=document_id,
                debug=debug,
                trace_id=f"benchmark_trace_{uuid4().hex}",
            )
            return PipelineBenchmarkPipelineResult(
                pipeline_profile=pipeline_profile,
                verification_result=execution.verification_result,
            )
        if pipeline_profile == PipelineProfile.AGENT_BLOCK_VLM:
            if self._agent_block_verify_document_use_case is None:
                raise PipelineNotSupportedError(pipeline_profile.value)
            execution = await self._agent_block_verify_document_use_case.execute(
                task_id=f"benchmark_task_{uuid4().hex}",
                filename=filename,
                content_type=content_type,
                source_file_bytes=file_bytes,
                expected_fields=expected_fields,
                expected_full_text=None,
                document_id=document_id,
                debug=debug,
                trace_id=f"benchmark_trace_{uuid4().hex}",
            )
            return PipelineBenchmarkPipelineResult(
                pipeline_profile=pipeline_profile,
                verification_result=execution.verification_result,
            )
        raise PipelineNotSupportedError(pipeline_profile.value)

    def _build_benchmark_field_comparisons(
        self,
        *,
        expected_fields: list[ExpectedFieldInput],
        pipeline_results: list[PipelineBenchmarkPipelineResult],
    ) -> list[PipelineBenchmarkFieldComparison]:
        comparisons: list[PipelineBenchmarkFieldComparison] = []
        for expected_field in expected_fields:
            pipeline_items = [
                PipelineBenchmarkFieldResult(
                    pipeline_profile=pipeline_result.pipeline_profile,
                    field_result=self._find_pipeline_field_result(
                        pipeline_result=pipeline_result,
                        expected_field=expected_field,
                    ),
                )
                for pipeline_result in pipeline_results
            ]
            comparisons.append(
                PipelineBenchmarkFieldComparison(
                    field_key=expected_field.field_key,
                    expected_text=expected_field.expected_text,
                    pipeline_items=pipeline_items,
                )
            )
        return comparisons

    def _find_pipeline_field_result(
        self,
        *,
        pipeline_result: PipelineBenchmarkPipelineResult,
        expected_field: ExpectedFieldInput,
    ) -> FieldVerificationResult:
        for item in pipeline_result.verification_result.items:
            if item.field_key == expected_field.field_key:
                return item
        return FieldVerificationResult(
            field_key=expected_field.field_key,
            expected_text=expected_field.expected_text,
            actual_text="",
            status=VerificationStatus.FAIL,
            matched_rule=expected_field.comparison_rule.value,
            decision_reason="benchmark_pipeline_missing_field",
            recognized_text="",
        )

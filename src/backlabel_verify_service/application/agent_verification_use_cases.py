from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    FieldAgentExecution,
    TranscriptionResult,
    build_prompt_manifest_digest,
)
from backlabel_verify_service.application.pipeline_registry import (
    StageArtifact,
    StageMetric,
)
from backlabel_verify_service.application.ports import (
    DocumentFieldCaptureRuntime,
    FieldWorkflowRuntime,
    PromptRegistry,
    SourceDocumentPreprocessError,
    SourceDocumentPreprocessor,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    CanonicalExtractionItem,
    ComparisonRule,
    ExpectedField,
    ExpectedFieldInput,
    FieldVerificationResult,
    NormalizedDocument,
    PipelineProfile,
    TranscriptBlock,
    TranscriptLine,
    VerificationEvidence,
    VerificationResult,
    VerificationSummary,
    WorkflowStage,
)
from backlabel_verify_service.domain.verification import compare_extractions
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)


@dataclass(slots=True)
class AgentVerificationExecutionResult:
    transcription_result: TranscriptionResult
    verification_result: VerificationResult
    stage_artifacts: list[StageArtifact]
    stage_metrics: list[StageMetric]
    provider_events: list[dict[str, object]]


def _stage_metric(stage_name: str, provider_name: str, started_at: float) -> StageMetric:
    return StageMetric(
        stage_name=stage_name,
        provider_name=provider_name,
        status="succeeded",
        duration_ms=(perf_counter() - started_at) * 1000,
    )


class AgentOrchestratorUseCase:
    def __init__(
        self,
        *,
        source_document_preprocessor: SourceDocumentPreprocessor,
        prompt_registry: PromptRegistry,
        document_field_capture_runtime: DocumentFieldCaptureRuntime,
        field_workflow_runtime: FieldWorkflowRuntime,
    ) -> None:
        self._source_document_preprocessor = source_document_preprocessor
        self._prompt_registry = prompt_registry
        self._document_field_capture_runtime = document_field_capture_runtime
        self._field_workflow_runtime = field_workflow_runtime

    @traceable_stage("agent_field_execute", run_type="chain")
    async def execute(
        self,
        *,
        filename: str,
        content_type: str | None,
        source_file_bytes: bytes,
        expected_fields: list[ExpectedFieldInput],
        document_id: str | None,
        debug: bool,
        trace_id: str = "agent-trace",
    ) -> AgentVerificationExecutionResult:
        bind_run_metadata(trace_id=trace_id, document_id=document_id, pipeline_profile=PipelineProfile.AGENT_VLM_ONLY.value)
        stage_artifacts: list[StageArtifact] = []
        stage_metrics: list[StageMetric] = []
        provider_events: list[dict[str, object]] = []

        normalize_started_at = perf_counter()
        try:
            prepared_source = await self._source_document_preprocessor.preprocess(
                filename=filename,
                content_type=content_type,
                file_bytes=source_file_bytes,
            )
        except SourceDocumentPreprocessError:
            raise
        except Exception as error:
            raise SourceDocumentPreprocessError(str(error)) from error
        self._ensure_supported_image(prepared_source.content_type)
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.NORMALIZE.value,
                provider_name=prepared_source.preprocessor_name or "source-document-preprocessor",
                content_type=prepared_source.content_type,
                content=prepared_source.file_bytes,
                always_include=debug,
                summary={
                    "sourceFilename": filename,
                    "targetFilename": prepared_source.filename,
                    "preprocessed": prepared_source.preprocessed,
                },
            )
        )
        stage_metrics.append(
            _stage_metric(
                WorkflowStage.NORMALIZE.value,
                prepared_source.preprocessor_name or "source-document-preprocessor",
                normalize_started_at,
            )
        )

        prompt_manifest_started_at = perf_counter()
        prompt_manifest = self._prompt_registry.build_manifest(
            ["document_field_capture", "field_referee", "provider_region_ocr", "pixel_glyph_refine"]
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name="agent_prompt_manifest",
                provider_name="prompt-registry",
                content_type="application/json",
                content=json.dumps(
                    [
                        {
                            "name": item.name,
                            "path": item.path,
                            "version": item.version,
                            "sha256": item.sha256,
                        }
                        for item in prompt_manifest
                    ],
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={
                    "promptCount": len(prompt_manifest),
                    "promptNames": [item.name for item in prompt_manifest],
                    "promptVersions": {item.name: item.version for item in prompt_manifest},
                    "promptSha256ByName": {item.name: item.sha256 for item in prompt_manifest},
                    "manifestDigest": build_prompt_manifest_digest(prompt_manifest),
                },
            )
        )
        stage_metrics.append(_stage_metric("agent_prompt_manifest", "prompt-registry", prompt_manifest_started_at))

        field_plans = [
            AgentFieldPlan(field_key=item.field_key)
            for item in expected_fields
            if item.required
        ]
        resolved_expected_fields = {
            item.field_key: ExpectedField(
                field_key=item.field_key,
                expected_text=item.expected_text,
                comparison_rule=item.comparison_rule if item.comparison_rule is not None else ComparisonRule.VERBATIM_MATCH,
                review_confidence_threshold=item.review_confidence_threshold,
            )
            for item in expected_fields
            if item.required
        }
        stage_artifacts.append(
            StageArtifact(
                stage_name="agent_field_plan",
                provider_name="agent-harness",
                content_type="application/json",
                content=json.dumps(
                    {"fields": [{"fieldKey": plan.field_key} for plan in field_plans]},
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={"fieldCount": len(field_plans), "documentId": document_id},
            )
        )

        document_capture_result = await self._document_field_capture_runtime.prepare_document(
            field_plans=field_plans,
            image_bytes=prepared_source.file_bytes,
            image_mime_type=prepared_source.content_type,
            trace_id=trace_id,
            debug=debug,
        )
        stage_artifacts.extend(
            self._build_document_capture_artifacts(
                bundle=document_capture_result,
                debug=debug,
            )
        )
        stage_metrics.extend(document_capture_result.stage_metrics)

        field_executions: list[FieldAgentExecution] = []
        for field_capture in document_capture_result.prepared_fields:
            execution = await self._field_workflow_runtime.run_field(
                field_capture=field_capture,
                trace_id=trace_id,
                debug=debug,
            )
            field_executions.append(execution)
            stage_artifacts.extend(self._build_field_stage_artifacts(execution=execution, debug=debug))
            stage_metrics.extend(execution.stage_metrics)

        transcription_started_at = perf_counter()
        transcription_result = self._build_transcription_result(
            filename=prepared_source.filename,
            content_type=prepared_source.content_type,
            source_filename=filename,
            source_content_type=self._resolve_content_type(content_type),
            field_executions=field_executions,
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.FUSE_TRANSCRIPT.value,
                provider_name="agent-harness",
                content_type="application/json",
                content=json.dumps(
                    {
                        "fullText": transcription_result.full_text,
                        "blockCount": len(transcription_result.blocks),
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
            )
        )
        stage_metrics.append(_stage_metric(WorkflowStage.FUSE_TRANSCRIPT.value, "agent-harness", transcription_started_at))

        verification_started_at = perf_counter()
        verification_result = self._build_verification_result(
            expected_fields=resolved_expected_fields,
            field_executions=field_executions,
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name="agent_verification_result",
                provider_name="agent-harness",
                content_type="application/json",
                content=json.dumps(
                    {
                        "status": verification_result.status.value,
                        "checkedFieldCount": verification_result.summary.checked_field_count,
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
            )
        )
        stage_metrics.append(_stage_metric("compare_fields", "agent-harness", verification_started_at))
        return AgentVerificationExecutionResult(
            transcription_result=transcription_result,
            verification_result=verification_result,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
            provider_events=provider_events,
        )

    def _build_document_capture_artifacts(
        self,
        *,
        bundle,
        debug: bool,
    ) -> list[StageArtifact]:
        artifacts: list[StageArtifact] = []
        artifacts.append(
            StageArtifact(
                stage_name="document_field_capture_plan",
                provider_name="document-field-capture-planner",
                content_type="application/json",
                content=json.dumps(
                    {
                        "fields": [
                            {
                                "fieldKey": field.field_key,
                                "candidates": [
                                    {
                                        "candidateId": candidate.candidate_id,
                                        "score": candidate.score,
                                        "rationale": candidate.rationale,
                                        "bbox": {
                                            "left": candidate.bounding_box.left,
                                            "top": candidate.bounding_box.top,
                                            "width": candidate.bounding_box.width,
                                            "height": candidate.bounding_box.height,
                                        },
                                    }
                                    for candidate in field.candidates
                                ],
                            }
                            for field in bundle.plan.fields
                        ]
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={"fieldCount": len(bundle.plan.fields)},
            )
        )
        if bundle.capture_sheet_png is not None:
            artifacts.append(
                StageArtifact(
                    stage_name="document_field_capture_sheet",
                    provider_name="document-field-capture-planner",
                    content_type="image/png",
                    content=bundle.capture_sheet_png,
                    always_include=debug,
                    summary={"fieldCount": len(bundle.plan.fields)},
                )
            )
        return artifacts

    def _build_field_stage_artifacts(
        self,
        *,
        execution: FieldAgentExecution,
        debug: bool,
    ) -> list[StageArtifact]:
        artifacts: list[StageArtifact] = []
        for attempt_index, candidates in enumerate(execution.candidate_attempts, start=1):
            artifacts.append(
                StageArtifact(
                    stage_name="field_region_candidates",
                    provider_name="field-locator-tool",
                    content_type="application/json",
                    content=json.dumps(
                        {
                            "fieldKey": execution.field_plan.field_key,
                            "attemptIndex": attempt_index,
                            "candidates": [
                                {
                                    "candidateId": candidate.candidate_id,
                                    "score": candidate.score,
                                    "rationale": candidate.rationale,
                                    "bbox": {
                                        "left": candidate.bounding_box.left,
                                        "top": candidate.bounding_box.top,
                                        "width": candidate.bounding_box.width,
                                        "height": candidate.bounding_box.height,
                                    },
                                }
                                for candidate in candidates
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    always_include=True,
                    summary={
                        "fieldKey": execution.field_plan.field_key,
                        "attemptIndex": attempt_index,
                        "candidateCount": len(candidates),
                    },
                )
            )
        for matrix in execution.candidate_matrices:
            if matrix.crop is not None:
                artifacts.append(
                    StageArtifact(
                        stage_name="field_region_crop",
                        provider_name="lossless-region-cropper",
                        content_type=matrix.crop.image_mime_type,
                        content=matrix.crop.image_bytes,
                        always_include=debug,
                        summary={
                            "fieldKey": execution.field_plan.field_key,
                            "candidateId": matrix.candidate.candidate_id,
                            "width": matrix.crop.width,
                            "height": matrix.crop.height,
                        },
                    )
                )
            artifacts.append(
                StageArtifact(
                    stage_name="field_provider_matrix",
                    provider_name="provider-fanout-service",
                    content_type="application/json",
                    content=json.dumps(
                        {
                            "fieldKey": execution.field_plan.field_key,
                            "candidateId": matrix.candidate.candidate_id,
                            "cropError": matrix.crop_error,
                            "providerResults": [
                                {
                                    "providerName": result.provider_name,
                                    "providerRequestId": result.provider_request_id,
                                    "providerOutputPreview": result.provider_output_preview,
                                    "providerOutputSha256": result.provider_output_sha256,
                                    "rawText": result.raw_text,
                                    "auditedText": result.text,
                                    "text": result.text,
                                    "confidence": result.confidence,
                                    "rationale": result.rationale,
                                    "normalizedText": result.normalized_text,
                                    "errorMessage": result.error_message,
                                    "auditTriggered": bool(result.audit_flags),
                                    "auditFlags": result.audit_flags,
                                    "auditEvents": result.pixel_refine_events,
                                    "unresolvedAmbiguities": result.unresolved_ambiguities,
                                }
                                for result in matrix.provider_results
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    always_include=True,
                    summary={
                        "fieldKey": execution.field_plan.field_key,
                        "candidateId": matrix.candidate.candidate_id,
                        "candidateScore": matrix.candidate.score,
                        "candidateBoundingBox": {
                            "left": matrix.candidate.bounding_box.left,
                            "top": matrix.candidate.bounding_box.top,
                            "width": matrix.candidate.bounding_box.width,
                            "height": matrix.candidate.bounding_box.height,
                        },
                        "cropError": matrix.crop_error,
                        "providerCount": len(matrix.provider_results),
                        "providerAudit": [
                            {
                                "providerName": result.provider_name,
                                "providerRequestId": result.provider_request_id,
                                "providerOutputPreview": result.provider_output_preview,
                                "providerOutputSha256": result.provider_output_sha256,
                                "rawText": result.raw_text,
                                "auditedText": result.text,
                                "normalizedText": result.normalized_text,
                                "confidence": result.confidence,
                                "rationale": result.rationale,
                                "errorMessage": result.error_message,
                                "providerTier": result.provider_tier,
                                "circuitState": result.circuit_state,
                                "providerInflight": result.provider_inflight,
                                "providerWaitTimeoutCount": result.provider_wait_timeout_count,
                                "providerWaitMs": result.provider_wait_ms,
                                "auditTriggered": bool(result.audit_flags),
                                "auditFlags": result.audit_flags,
                                "auditEvents": result.pixel_refine_events,
                                "unresolvedAmbiguities": result.unresolved_ambiguities,
                            }
                            for result in matrix.provider_results
                        ],
                    },
                )
            )
        artifacts.append(
            StageArtifact(
                stage_name="field_referee_decision",
                provider_name="field-referee",
                content_type="application/json",
                content=json.dumps(
                    {
                        "fieldKey": execution.decision.field_key,
                        "rawRecognizedText": execution.decision.raw_recognized_text,
                        "recognizedText": execution.decision.recognized_text,
                        "auditApplied": execution.decision.audit_applied,
                        "decisionReason": execution.decision.decision_reason,
                        "selectedCandidateId": execution.decision.selected_candidate_id,
                        "selectedProviderName": execution.decision.selected_provider_name,
                        "disagreeingProviders": execution.decision.disagreeing_providers,
                        "managerNotes": execution.manager_notes,
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={
                    "fieldKey": execution.decision.field_key,
                    "recognizedText": execution.decision.recognized_text,
                    "selectedProviderName": execution.decision.selected_provider_name,
                    "selectedCandidateId": execution.decision.selected_candidate_id,
                    "decisionReason": execution.decision.decision_reason,
                    "confidence": execution.decision.confidence,
                    "boundingBox": (
                        {
                            "left": execution.decision.bounding_box.left,
                            "top": execution.decision.bounding_box.top,
                            "width": execution.decision.bounding_box.width,
                            "height": execution.decision.bounding_box.height,
                        }
                        if execution.decision.bounding_box is not None
                        else None
                    ),
                    "auditApplied": execution.decision.audit_applied,
                    "rawRecognizedText": execution.decision.raw_recognized_text,
                },
            )
        )
        return artifacts

    def _build_transcription_result(
        self,
        *,
        filename: str,
        content_type: str,
        source_filename: str,
        source_content_type: str,
        field_executions: list[FieldAgentExecution],
    ) -> TranscriptionResult:
        blocks: list[TranscriptBlock] = []
        for execution in field_executions:
            bbox = execution.decision.bounding_box or (execution.candidate_matrices[0].candidate.bounding_box if execution.candidate_matrices else None)
            resolved_bbox = bbox or self._empty_bbox()
            line = TranscriptLine(
                text=execution.decision.recognized_text,
                confidence=execution.decision.confidence,
                provider_name=execution.decision.selected_provider_name or "field-referee",
                bounding_box=resolved_bbox,
                source_stage="field_referee_decision",
            )
            blocks.append(
                TranscriptBlock(
                    block_id=execution.field_plan.field_key,
                    page_number=1,
                    text=execution.decision.recognized_text,
                    provider_name=execution.decision.selected_provider_name or "field-referee",
                    confidence=execution.decision.confidence,
                    bounding_box=resolved_bbox,
                    source_stage="field_referee_decision",
                    block_type="agent_field",
                    lines=[line],
                )
            )
        return TranscriptionResult(
            normalized_document=NormalizedDocument(
                filename=filename,
                content_type=content_type,
                source_filename=source_filename,
                source_content_type=source_content_type,
            ),
            blocks=blocks,
            full_text="\n".join(block.text for block in blocks if block.text.strip()),
            executed_stages=[
                WorkflowStage.NORMALIZE,
                WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK,
                WorkflowStage.FUSE_TRANSCRIPT,
            ],
        )

    def _build_verification_result(
        self,
        *,
        expected_fields: dict[str, ExpectedField],
        field_executions: list[FieldAgentExecution],
    ) -> VerificationResult:
        extraction_items = [
            CanonicalExtractionItem(
                field_key=execution.decision.field_key,
                text=execution.decision.recognized_text,
                confidence=execution.decision.confidence,
                provider_name=execution.decision.selected_provider_name or "field-referee",
                pipeline_profile=PipelineProfile.AGENT_VLM_ONLY,
                evidence_bbox=execution.decision.bounding_box,
                source_stage="field_referee_decision",
                ocr_raw_text=execution.decision.raw_recognized_text or execution.decision.recognized_text,
            )
            for execution in field_executions
        ]
        report = compare_extractions(
            expected_fields=list(expected_fields.values()),
            extraction_items=extraction_items,
            pipeline_profile=PipelineProfile.AGENT_VLM_ONLY,
        )
        return VerificationResult(
            status=report.status,
            summary=VerificationSummary(
                checked_field_count=report.summary.checked_field_count,
                pass_count=report.summary.pass_count,
                fail_count=report.summary.fail_count,
                review_count=report.summary.review_count,
            ),
            items=[
                FieldVerificationResult(
                    field_key=item.field_key,
                    expected_text=item.expected_text,
                    actual_text=item.actual_text,
                    status=item.status,
                    matched_rule=item.matched_rule,
                    decision_reason=item.decision_reason,
                    recognized_text=item.recognized_text,
                    ocr_raw_text=item.ocr_raw_text,
                    llm_corrected_text=None,
                    diffs=item.diffs,
                    mismatch_location=item.mismatch_location,
                    evidence=VerificationEvidence(
                        provider_name=item.evidence.provider_name,
                        confidence=item.evidence.confidence,
                        pipeline_profile=item.evidence.pipeline_profile,
                        source_stage=item.evidence.source_stage,
                        bounding_box=item.evidence.bounding_box,
                    )
                    if item.evidence is not None
                    else None,
                )
                for item in report.items
            ],
        )

    def _resolve_content_type(self, content_type: str | None) -> str:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        return normalized_content_type or "application/octet-stream"

    def _ensure_supported_image(self, content_type: str) -> None:
        if content_type not in {"image/png", "image/jpeg", "image/jpg"}:
            raise RuntimeError("agent_vlm_only 当前仅支持 PNG/JPG 单页图片")

    def _empty_bbox(self):
        return BoundingBox(left=0, top=0, width=0, height=0)


AgentVerifyDocumentUseCase = AgentOrchestratorUseCase

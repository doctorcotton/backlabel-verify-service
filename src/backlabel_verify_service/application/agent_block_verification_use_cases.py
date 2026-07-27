from __future__ import annotations

import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from time import perf_counter

from backlabel_verify_service.application.block_verification_input_assembler import (
    BlockVerificationInputAssembler,
)
from backlabel_verify_service.application.models import (
    AgentRuntimeEngine,
    BlockAgentExecution,
    build_prompt_manifest_digest,
)
from backlabel_verify_service.application.pipeline_registry import (
    StageArtifact,
    StageMetric,
)
from backlabel_verify_service.application.ports import (
    BlockWorkflowRuntime,
    PromptRegistry,
    SourceDocumentPreprocessError,
    SourceDocumentPreprocessor,
    TaskLogManagerFactory,
    VisualEvidenceService,
)
from backlabel_verify_service.domain.models import (
    ExpectedFieldInput,
    FieldVerificationResult,
    FullDocumentVerification,
    NormalizedDocument,
    PipelineProfile,
    TranscriptBlock,
    TranscriptLine,
    VerificationEvidence,
    VerificationMismatchLocation,
    VerificationOverlaySummary,
    VerificationResult,
    VerificationReviewItem,
    VerificationStatus,
    VerificationSummary,
    WorkflowStage,
)
from backlabel_verify_service.domain.verification import (
    apply_deterministic_visual_gate,
    build_character_diffs,
    compare_extractions,
    normalize_text,
)
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)


@dataclass(slots=True)
class AgentBlockVerificationExecutionResult:
    transcription_result: object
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


class AgentBlockOrchestratorUseCase:
    def __init__(
        self,
        *,
        source_document_preprocessor: SourceDocumentPreprocessor,
        prompt_registry: PromptRegistry,
        block_workflow_runtime: BlockWorkflowRuntime,
        block_verification_input_assembler: BlockVerificationInputAssembler,
        task_log_manager_factory: TaskLogManagerFactory,
        visual_evidence_service: VisualEvidenceService | None = None,
    ) -> None:
        self._source_document_preprocessor = source_document_preprocessor
        self._prompt_registry = prompt_registry
        self._block_workflow_runtime = block_workflow_runtime
        self._block_verification_input_assembler = block_verification_input_assembler
        self._task_log_manager_factory = task_log_manager_factory
        self._visual_evidence_service = visual_evidence_service

    @traceable_stage("agent_block_execute", run_type="chain")
    async def execute(
        self,
        *,
        task_id: str,
        filename: str,
        content_type: str | None,
        source_file_bytes: bytes,
        expected_fields: list[ExpectedFieldInput],
        expected_full_text: str | None,
        layout_evidence_bytes: bytes | None = None,
        document_id: str | None,
        debug: bool,
        trace_id: str = "agent-block-trace",
        agent_runtime_engine: AgentRuntimeEngine | None = None,
    ) -> AgentBlockVerificationExecutionResult:
        bind_run_metadata(
            trace_id=trace_id,
            task_id=task_id,
            document_id=document_id,
            pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM.value,
        )
        stage_artifacts: list[StageArtifact] = []
        stage_metrics: list[StageMetric] = []
        provider_events: list[dict[str, object]] = []
        task_log_manager = self._task_log_manager_factory.create(
            task_id=task_id,
            trace_id=trace_id,
            pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM.value,
        )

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
        task_log_manager.record(
            stage_name=WorkflowStage.NORMALIZE.value,
            event_name="source_prepared",
            status="succeeded",
            payload={
                "sourceFilename": filename,
                "targetFilename": prepared_source.filename,
                "preprocessed": prepared_source.preprocessed,
            },
        )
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
        if prepared_source.preprocessed:
            stage_artifacts.append(
                StageArtifact(
                    stage_name="svg_to_png",
                    provider_name=prepared_source.preprocessor_name or "source-document-preprocessor",
                    content_type=prepared_source.content_type,
                    content=prepared_source.file_bytes,
                    always_include=debug,
                    summary={
                        "sourceFilename": filename,
                        "targetFilename": prepared_source.filename,
                        "sourceContentType": self._resolve_content_type(content_type),
                        "targetContentType": prepared_source.content_type,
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
            ["block_agent_manager", "block_referee", "block_region_ocr"]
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

        task_log_manager.record(
            stage_name="agent_block_plan",
            event_name="task_initialized",
            status="succeeded",
            payload={"documentId": document_id, "expectedFieldCount": len([item for item in expected_fields if item.required])},
        )

        block_execution = await self._block_workflow_runtime.run_document(
            image_bytes=prepared_source.file_bytes,
            image_mime_type=prepared_source.content_type,
            task_id=task_id,
            trace_id=trace_id,
            debug=debug,
            task_log_manager=task_log_manager,
            agent_runtime_engine=agent_runtime_engine,
            field_keys=[
                item.field_key
                for item in expected_fields
                if item.required
            ],
        )
        stage_artifacts.extend(self._build_block_stage_artifacts(execution=block_execution, debug=debug))
        stage_metrics.extend(block_execution.stage_metrics)

        transcription_started_at = perf_counter()
        transcription_result = self._build_transcription_result(
            filename=prepared_source.filename,
            content_type=prepared_source.content_type,
            source_filename=filename,
            source_content_type=self._resolve_content_type(content_type),
            execution=block_execution,
        )
        task_log_manager.record(
            stage_name=WorkflowStage.FUSE_TRANSCRIPT.value,
            event_name="document_fused",
            status="succeeded",
            payload={
                "blockCount": len(transcription_result.blocks),
                "fullTextLength": len(transcription_result.full_text),
            },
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
            expected_fields=expected_fields,
            transcription_result=transcription_result,
            execution=block_execution,
            expected_full_text=expected_full_text,
        )
        if self._visual_evidence_service is not None:
            visual_started_at = perf_counter()
            visual_evidence, overlay_image = await self._visual_evidence_service.assess(
                image_bytes=prepared_source.file_bytes,
                expected_fields=expected_fields,
                verification_result=verification_result,
                layout_evidence_bytes=layout_evidence_bytes,
            )
            apply_deterministic_visual_gate(
                verification_result,
                visual_evidence=visual_evidence,
                has_unresolved_ambiguity=self._has_unresolved_provider_ambiguity(block_execution),
            )
            visual_status = "succeeded" if visual_evidence.layout_evidence_error is None else "unresolved"
            stage_metrics.append(
                StageMetric(
                    stage_name="visual_evidence",
                    provider_name=self._visual_evidence_service.provider_name,
                    status=visual_status,
                    duration_ms=(perf_counter() - visual_started_at) * 1000,
                )
            )
            task_log_manager.record(
                stage_name="visual_evidence",
                event_name="outline_evidence_assessed",
                status=visual_status,
                payload={
                    "evidenceSource": visual_evidence.evidence_source,
                    "referenceImageVerified": visual_evidence.reference_image_verified,
                    "layoutEvidenceError": visual_evidence.layout_evidence_error,
                    "unknownGlyphCount": visual_evidence.unknown_glyph_count,
                    "ambiguousGlyphCount": visual_evidence.ambiguous_glyph_count,
                    "finalStatus": verification_result.status.value,
                },
            )
            stage_artifacts.append(
                StageArtifact(
                    stage_name="visual_evidence",
                    provider_name=self._visual_evidence_service.provider_name,
                    content_type="application/json",
                    content=json.dumps(
                        {
                            "evidenceLevel": visual_evidence.evidence_level.value,
                            "layoutEvidenceError": visual_evidence.layout_evidence_error,
                            "fieldCount": len(visual_evidence.fields),
                            "referenceImageVerified": visual_evidence.reference_image_verified,
                            "unknownGlyphCount": visual_evidence.unknown_glyph_count,
                            "ambiguousGlyphCount": visual_evidence.ambiguous_glyph_count,
                        },
                        ensure_ascii=False,
                    ),
                    always_include=True,
                )
                )
            if visual_evidence.unknown_glyphs:
                stage_artifacts.append(
                    StageArtifact(
                        stage_name="unknown_glyphs",
                        provider_name=self._visual_evidence_service.provider_name,
                        content_type="application/json",
                        content=json.dumps(
                            {
                                "schemaVersion": "unknown-glyphs/v1",
                                "visualProfileVersion": visual_evidence.visual_profile_version,
                                "glyphs": visual_evidence.unknown_glyphs,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        always_include=True,
                    )
                )
            if overlay_image is not None:
                stage_artifacts.append(
                    StageArtifact(
                        stage_name="verification_overlay_image",
                        provider_name=self._visual_evidence_service.provider_name,
                        content_type="image/png",
                        content=overlay_image,
                        always_include=True,
                        summary={"evidenceLevel": visual_evidence.evidence_level.value},
                    )
                )
                if visual_evidence.unknown_glyphs:
                    contact_sheet = self._visual_evidence_service.render_unknown_glyph_contact_sheet(
                        image_bytes=prepared_source.file_bytes,
                        visual_evidence=visual_evidence,
                    )
                    if contact_sheet is None:
                        contact_sheet = overlay_image
                    stage_artifacts.append(
                        StageArtifact(
                            stage_name="unknown_glyphs_contact_sheet",
                            provider_name=self._visual_evidence_service.provider_name,
                            content_type="image/png",
                            content=contact_sheet,
                            always_include=True,
                            summary={"unknownGlyphCount": visual_evidence.unknown_glyph_count},
                        )
                    )
        task_log_manager.record(
            stage_name="compare_fields",
            event_name="verification_finished",
            status="succeeded",
            payload={
                "status": verification_result.status.value,
                "checkedFieldCount": verification_result.summary.checked_field_count,
                "autoPassEligible": verification_result.full_document.auto_pass_eligible if verification_result.full_document is not None else None,
            },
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
                        "autoPassEligible": verification_result.full_document.auto_pass_eligible if verification_result.full_document is not None else None,
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
            )
        )
        if verification_result.full_document is not None:
            stage_artifacts.append(
                StageArtifact(
                    stage_name="verification_overlay",
                    provider_name="verification-overlay-builder",
                    content_type="application/json",
                    content=json.dumps(
                        {
                            "overlaySummary": {
                                "textBlockCount": verification_result.full_document.overlay_summary.text_block_count if verification_result.full_document.overlay_summary is not None else 0,
                                "suspiciousBlockCount": verification_result.full_document.overlay_summary.suspicious_block_count if verification_result.full_document.overlay_summary is not None else 0,
                                "suspiciousCharCount": verification_result.full_document.overlay_summary.suspicious_char_count if verification_result.full_document.overlay_summary is not None else 0,
                                "lowConfidenceBlockCount": verification_result.full_document.overlay_summary.low_confidence_block_count if verification_result.full_document.overlay_summary is not None else 0,
                            },
                            "reviewItems": [
                                {
                                    "blockId": item.block_id,
                                    "reason": item.reason,
                                    "recognizedText": item.recognized_text,
                                    "confidence": item.confidence,
                                    "boundingBox": (
                                        {
                                            "left": item.bounding_box.left,
                                            "top": item.bounding_box.top,
                                            "width": item.bounding_box.width,
                                            "height": item.bounding_box.height,
                                        }
                                        if item.bounding_box is not None
                                        else None
                                    ),
                                }
                                for item in verification_result.full_document.review_items
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    always_include=True,
                    summary={
                        "reviewItemCount": len(verification_result.full_document.review_items),
                        "autoPassEligible": verification_result.full_document.auto_pass_eligible,
                    },
                )
            )
        stage_metrics.append(_stage_metric("compare_fields", "agent-harness", verification_started_at))
        stage_artifacts.append(
            StageArtifact(
                stage_name="task_log",
                provider_name="task-log-manager",
                content_type="application/x-ndjson",
                content=task_log_manager.build_artifact(),
                always_include=True,
                summary={"lineCount": len(task_log_manager.build_artifact().splitlines())},
            )
        )
        return AgentBlockVerificationExecutionResult(
            transcription_result=transcription_result,
            verification_result=verification_result,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
            provider_events=provider_events,
        )

    def _has_unresolved_provider_ambiguity(self, execution: BlockAgentExecution) -> bool:
        return any(
            provider_result.unresolved_ambiguities
            for decision in execution.decisions
            for provider_result in decision.provider_results
        )

    def _build_block_stage_artifacts(
        self,
        *,
        execution: BlockAgentExecution,
        debug: bool,
    ) -> list[StageArtifact]:
        artifacts: list[StageArtifact] = [
            StageArtifact(
                stage_name="page_layout_plan",
                provider_name="block-manager-agent",
                content_type="application/json",
                content=json.dumps(
                    {
                        "chunks": [
                            {
                                "chunkId": chunk.chunk_id,
                                "chunkType": chunk.chunk_type,
                                "bbox": {
                                    "left": chunk.bounding_box.left,
                                    "top": chunk.bounding_box.top,
                                    "width": chunk.bounding_box.width,
                                    "height": chunk.bounding_box.height,
                                },
                                "readingOrder": chunk.reading_order,
                                "duplicateGroup": chunk.duplicate_group,
                                "ignore": chunk.ignore,
                                "rationale": chunk.rationale,
                            }
                            for chunk in execution.block_plan.chunks
                        ]
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={"chunkCount": len(execution.block_plan.chunks)},
            )
        ]
        artifacts.extend(
            StageArtifact(
                stage_name=item.name,
                provider_name="pi-review-runtime",
                content_type="application/jsonl"
                if item.name == "pi_agent_events"
                else "application/json",
                content=item.content,
                always_include=True,
                summary=item.summary,
            )
            for item in execution.runtime_artifacts
        )
        for chunk in execution.split_chunks:
            artifacts.append(
                StageArtifact(
                    stage_name="block_split_execute",
                    provider_name="pillow-block-split-executor",
                    content_type=chunk.image_mime_type,
                    content=chunk.image_bytes,
                    always_include=debug,
                    summary={
                        "chunkId": chunk.chunk_id,
                        "chunkType": chunk.chunk_type,
                        "width": chunk.width,
                        "height": chunk.height,
                        "readingOrder": chunk.reading_order,
                        "ignore": chunk.ignore,
                        "storageUri": chunk.storage_pointer.storage_uri if chunk.storage_pointer is not None else None,
                    },
                    artifact_id=chunk.artifact_id,
                    storage_pointer=chunk.storage_pointer,
                )
            )
        for matrix in execution.chunk_matrices:
            artifacts.append(
                StageArtifact(
                    stage_name="block_provider_matrix",
                    provider_name="provider-fanout-service",
                    content_type="application/json",
                    content=json.dumps(
                        {
                            "chunkId": matrix.chunk.chunk_id,
                            "chunkType": matrix.chunk.chunk_type,
                            "providerResults": [
                                {
                                    "providerName": result.provider_name,
                                    "text": result.text,
                                    "confidence": result.confidence,
                                    "rationale": result.rationale,
                                    "normalizedText": result.normalized_text,
                                    "errorMessage": result.error_message,
                                    "tier": result.provider_tier,
                                    "circuitState": result.circuit_state,
                                    "inflight": result.provider_inflight,
                                    "waitTimeoutCount": result.provider_wait_timeout_count,
                                    "waitMs": result.provider_wait_ms,
                                }
                                for result in matrix.provider_results
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    always_include=True,
                    summary={
                        "chunkId": matrix.chunk.chunk_id,
                        "providerCount": len(matrix.provider_results),
                    },
                )
            )
        for decision in execution.decisions:
            artifacts.append(
                StageArtifact(
                    stage_name="block_referee_decision",
                    provider_name="block-referee",
                    content_type="application/json",
                    content=json.dumps(
                        {
                            "chunkId": decision.chunk_id,
                            "chunkType": decision.chunk_type,
                            "recognizedText": decision.recognized_text,
                            "decisionReason": decision.decision_reason,
                            "selectedProviderName": decision.selected_provider_name,
                            "disagreeingProviders": decision.disagreeing_providers,
                        },
                        ensure_ascii=False,
                    ),
                    always_include=True,
                    summary={
                        "chunkId": decision.chunk_id,
                        "selectedProviderName": decision.selected_provider_name,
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
        execution: BlockAgentExecution,
    ):
        blocks: list[TranscriptBlock] = []
        for decision in sorted(execution.decisions, key=lambda item: item.reading_order):
            if decision.ignore:
                continue
            line = TranscriptLine(
                text=decision.recognized_text,
                confidence=decision.confidence,
                provider_name=decision.selected_provider_name or "block-referee",
                bounding_box=decision.bounding_box,
                source_stage="block_referee_decision",
            )
            blocks.append(
                TranscriptBlock(
                    block_id=decision.chunk_id,
                    page_number=1,
                    text=decision.recognized_text,
                    provider_name=decision.selected_provider_name or "block-referee",
                    confidence=decision.confidence,
                    bounding_box=decision.bounding_box,
                    source_stage="block_referee_decision",
                    block_type=decision.chunk_type,
                    lines=[line],
                )
            )
        from backlabel_verify_service.domain.models import TranscriptionResult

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
        expected_fields: list[ExpectedFieldInput],
        transcription_result,
        execution: BlockAgentExecution,
        expected_full_text: str | None,
    ) -> VerificationResult:
        required_fields = self._block_verification_input_assembler.resolve_expected_fields(expected_fields)
        extraction_items = self._block_verification_input_assembler.assemble(
            transcription_result=transcription_result,
            expected_fields=required_fields,
            pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        )
        report = compare_extractions(
            expected_fields=required_fields,
            extraction_items=extraction_items,
            pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        )
        full_document = self._build_full_document_verification(
            transcription_result=transcription_result,
            execution=execution,
            expected_full_text=expected_full_text,
        )
        result = VerificationResult(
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
            full_document=full_document,
        )
        if execution.force_review_reason:
            result.status = VerificationStatus.REVIEW
            converted_count = 0
            for item in result.items:
                if item.status == VerificationStatus.PASS:
                    item.status = VerificationStatus.REVIEW
                    item.decision_reason = execution.force_review_reason
                    converted_count += 1
            result.summary.pass_count -= converted_count
            result.summary.review_count += converted_count
        return result

    def _build_full_document_verification(
        self,
        *,
        transcription_result,
        execution: BlockAgentExecution,
        expected_full_text: str | None,
    ) -> FullDocumentVerification | None:
        if not expected_full_text:
            return None
        actual_text = transcription_result.full_text
        diffs = build_character_diffs(expected_full_text, actual_text)
        suspicious_blocks: list[VerificationReviewItem] = []
        suspicious_char_count = 0
        low_confidence_block_count = 0
        for decision in sorted(execution.decisions, key=lambda item: item.reading_order):
            if decision.ignore:
                continue
            reason_parts: list[str] = []
            if decision.confidence < 0.9:
                reason_parts.append("low_confidence_block")
                low_confidence_block_count += 1
            if decision.disagreeing_providers:
                reason_parts.append("provider_conflict")
            unresolved_ambiguities = [
                ambiguity
                for provider_result in decision.provider_results
                for ambiguity in provider_result.unresolved_ambiguities
            ]
            if unresolved_ambiguities:
                reason_parts.append("unresolved_ambiguity")
            if not reason_parts:
                continue
            suspicious_char_count += max(len(unresolved_ambiguities), 1)
            suspicious_blocks.append(
                VerificationReviewItem(
                    block_id=decision.chunk_id,
                    reason=",".join(reason_parts),
                    recognized_text=decision.recognized_text,
                    bounding_box=decision.bounding_box,
                    confidence=decision.confidence,
                )
            )
        exact_match = actual_text == expected_full_text
        normalized_match = normalize_text(actual_text) == normalize_text(expected_full_text)
        auto_pass_eligible = exact_match and not suspicious_blocks
        if auto_pass_eligible:
            status = VerificationStatus.REVIEW
            decision_reason = "full_text_exact_match_but_manual_gate_required"
        elif exact_match or normalized_match:
            status = VerificationStatus.REVIEW
            decision_reason = "full_text_matched_but_manual_gate_required"
        else:
            similarity = SequenceMatcher(a=normalize_text(expected_full_text), b=normalize_text(actual_text)).ratio()
            status = VerificationStatus.REVIEW
            decision_reason = "full_text_mismatch_requires_review" if similarity < 1.0 else "manual_gate_required"
        return FullDocumentVerification(
            expected_text=expected_full_text,
            actual_text=actual_text,
            status=status,
            matched_rule="verbatim_match",
            decision_reason=decision_reason,
            review_items=suspicious_blocks,
            mismatch_location=VerificationMismatchLocation(
                bounding_box=None,
                diff_spans=diffs,
            )
            if diffs
            else None,
            auto_pass_eligible=auto_pass_eligible,
            overlay_summary=VerificationOverlaySummary(
                text_block_count=len([decision for decision in execution.decisions if not decision.ignore]),
                suspicious_block_count=len(suspicious_blocks),
                suspicious_char_count=suspicious_char_count,
                low_confidence_block_count=low_confidence_block_count,
            ),
        )

    def _resolve_content_type(self, content_type: str | None) -> str:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        return normalized_content_type or "application/octet-stream"

    def _ensure_supported_image(self, content_type: str) -> None:
        if content_type not in {"image/png", "image/jpeg", "image/jpg"}:
            raise RuntimeError("agent_block_vlm 当前仅支持 PNG/JPG 单页图片")


AgentBlockVerifyDocumentUseCase = AgentBlockOrchestratorUseCase

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from time import perf_counter

from backlabel_verify_service.application.models import (
    BlockConfidence,
    BlockOcrHint,
    ParsedDocument,
    PreparedSourceDocument,
)
from backlabel_verify_service.application.pipeline_registry import PipelineContext, StageArtifact, StageMetric
from backlabel_verify_service.application.ports import (
    BlockCropError,
    BlockCropper,
    OcrProvider,
    SourceDocumentPreprocessError,
    SourceDocumentPreprocessor,
    StructuredDocumentParseError,
    StructuredDocumentParser,
    TextPostProcessor,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedField,
    ExpectedFieldInput,
    FieldVerificationResult,
    NormalizedDocument,
    PipelineProfile,
    RecognizedTextLine,
    TranscriptBlock,
    TranscriptLine,
    TranscriptionResult,
    VerificationResult,
    VerificationStatus,
    VerificationSummary,
    WorkflowStage,
)
from backlabel_verify_service.domain.verification import compare_extractions, normalize_text, project_text_lines_to_extractions

_BLOCK_TEXT_CONFIDENCE_THRESHOLD = 0.85


@dataclass(slots=True)
class TranscriptionExecutionResult:
    prepared_source: PreparedSourceDocument
    parsed_document: ParsedDocument | None
    transcription_result: TranscriptionResult
    stage_artifacts: list[StageArtifact]
    stage_metrics: list[StageMetric]
    provider_events: list[dict[str, object]]


@dataclass(slots=True)
class VerificationExecutionResult:
    verification_result: VerificationResult
    stage_artifacts: list[StageArtifact]
    stage_metrics: list[StageMetric]


def _stage_metric(stage_name: str, provider_name: str, started_at: float) -> StageMetric:
    return StageMetric(
        stage_name=stage_name,
        provider_name=provider_name,
        status="succeeded",
        duration_ms=(perf_counter() - started_at) * 1000,
    )


class TranscribeDocumentUseCase:
    # 转写用例只负责“输入标准化 -> 文本转写”，不感知期望字段和核对规则。
    def __init__(
        self,
        *,
        source_document_preprocessor: SourceDocumentPreprocessor,
        ocr_provider: OcrProvider,
        structured_document_parser: StructuredDocumentParser | None = None,
        block_cropper: BlockCropper | None = None,
        block_ocr_provider: OcrProvider | None = None,
    ) -> None:
        self._source_document_preprocessor = source_document_preprocessor
        self._ocr_provider = ocr_provider
        self._structured_document_parser = structured_document_parser
        self._block_cropper = block_cropper
        self._block_ocr_provider = block_ocr_provider or ocr_provider

    async def execute(
        self,
        *,
        filename: str,
        content_type: str | None,
        source_file_bytes: bytes,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
    ) -> TranscriptionExecutionResult:
        stage_artifacts: list[StageArtifact] = []
        stage_metrics: list[StageMetric] = []
        provider_events: list[dict[str, object]] = []
        executed_stages: list[WorkflowStage] = []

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
        executed_stages.append(WorkflowStage.NORMALIZE)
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

        parsed_document: ParsedDocument | None = None
        if self._structured_document_parser is not None and self._is_pdf(filename, content_type):
            parse_started_at = perf_counter()
            try:
                parsed_document = await self._structured_document_parser.parse(
                    filename=filename,
                    content_type=content_type,
                    file_bytes=source_file_bytes,
                )
            except StructuredDocumentParseError:
                raise
            except Exception as error:
                raise StructuredDocumentParseError(str(error)) from error
            executed_stages.append(WorkflowStage.PARSE_STRUCTURED)
            stage_artifacts.append(
                StageArtifact(
                    stage_name=WorkflowStage.PARSE_STRUCTURED.value,
                    provider_name=parsed_document.parser_name,
                    content_type="application/json",
                    content=json.dumps(self._serialize_parsed_document(parsed_document), ensure_ascii=False),
                    always_include=True,
                    summary={
                        "pageCount": len(parsed_document.pages),
                        "blockCount": len(parsed_document.blocks),
                    },
                )
            )
            stage_metrics.append(
                _stage_metric(WorkflowStage.PARSE_STRUCTURED.value, parsed_document.parser_name, parse_started_at)
            )

        transcribe_started_at = perf_counter()
        transcription_blocks = await self._transcribe_document(
            filename=filename,
            content_type=content_type,
            source_file_bytes=source_file_bytes,
            prepared_source=prepared_source,
            parsed_document=parsed_document,
            document_id=document_id,
            template_id=template_id,
            debug=debug,
            stage_artifacts=stage_artifacts,
        )
        executed_stages.append(WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK)
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                provider_name=self._resolve_transcribe_provider_name(parsed_document),
                content_type="application/json",
                content=json.dumps(
                    {
                        "blockCount": len(transcription_blocks),
                        "texts": [block.text for block in transcription_blocks],
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
            )
        )
        stage_metrics.append(
            _stage_metric(
                WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                self._resolve_transcribe_provider_name(parsed_document),
                transcribe_started_at,
            )
        )

        rewrite_started_at = perf_counter()
        executed_stages.append(WorkflowStage.REWRITE_OR_RECOVER)
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.REWRITE_OR_RECOVER.value,
                provider_name="transcription-rewriter",
                content_type="application/json",
                content='{"mode":"passthrough"}',
                always_include=True,
            )
        )
        stage_metrics.append(
            _stage_metric(WorkflowStage.REWRITE_OR_RECOVER.value, "transcription-rewriter", rewrite_started_at)
        )

        fuse_started_at = perf_counter()
        full_text = "\n".join(block.text for block in transcription_blocks if block.text.strip())
        executed_stages.append(WorkflowStage.FUSE_TRANSCRIPT)
        normalized_document = NormalizedDocument(
            filename=prepared_source.filename,
            content_type=prepared_source.content_type,
            source_filename=filename,
            source_content_type=self._resolve_content_type(content_type),
        )
        transcription_result = TranscriptionResult(
            normalized_document=normalized_document,
            blocks=transcription_blocks,
            full_text=full_text,
            executed_stages=executed_stages,
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.FUSE_TRANSCRIPT.value,
                provider_name="transcript-fuser",
                content_type="application/json",
                content=json.dumps(self._serialize_transcription_result(transcription_result), ensure_ascii=False),
                always_include=True,
            )
        )
        stage_metrics.append(_stage_metric(WorkflowStage.FUSE_TRANSCRIPT.value, "transcript-fuser", fuse_started_at))

        return TranscriptionExecutionResult(
            prepared_source=prepared_source,
            parsed_document=parsed_document,
            transcription_result=transcription_result,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
            provider_events=provider_events,
        )

    async def _transcribe_document(
        self,
        *,
        filename: str,
        content_type: str | None,
        source_file_bytes: bytes,
        prepared_source: PreparedSourceDocument,
        parsed_document: ParsedDocument | None,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
        stage_artifacts: list[StageArtifact],
    ) -> list[TranscriptBlock]:
        if parsed_document is not None:
            return await self._transcribe_parsed_document(
                filename=filename,
                content_type=content_type,
                source_file_bytes=source_file_bytes,
                prepared_source=prepared_source,
                parsed_document=parsed_document,
                document_id=document_id,
                template_id=template_id,
                debug=debug,
                stage_artifacts=stage_artifacts,
            )
        context = PipelineContext(
            task_id="transcription-preview",
            trace_id="transcription-preview",
            filename=prepared_source.filename,
            file_bytes=prepared_source.file_bytes,
            document_id=document_id or "transcription-only",
            template_id=template_id,
            debug=debug,
            pipeline_profile=PipelineProfile.OCR_ONLY,
            expected_fields=[],
            source_filename=filename,
            source_file_bytes=source_file_bytes,
            source_content_type=content_type,
            parsed_document=None,
        )
        ocr_result = await self._ocr_provider.recognize(context)
        ordered_lines = sorted(ocr_result.lines, key=lambda item: (item.bounding_box.top, item.bounding_box.left))
        blocks: list[TranscriptBlock] = []
        for index, line in enumerate(ordered_lines, start=1):
            transcript_line = TranscriptLine(
                text=line.text,
                confidence=line.confidence,
                provider_name=line.provider_name,
                bounding_box=line.bounding_box,
                source_stage=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                polygon=line.polygon,
            )
            blocks.append(
                TranscriptBlock(
                    block_id=f"line_{index}",
                    page_number=1,
                    text=line.text,
                    provider_name=line.provider_name,
                    confidence=line.confidence,
                    bounding_box=line.bounding_box,
                    source_stage=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                    lines=[transcript_line],
                )
            )
        return blocks

    async def _transcribe_parsed_document(
        self,
        *,
        filename: str,
        content_type: str | None,
        source_file_bytes: bytes,
        prepared_source: PreparedSourceDocument,
        parsed_document: ParsedDocument,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
        stage_artifacts: list[StageArtifact],
    ) -> list[TranscriptBlock]:
        blocks: list[TranscriptBlock] = []
        for block in sorted(parsed_document.blocks, key=lambda item: (item.page_number, item.reading_order)):
            if self._should_use_block_text(block):
                confidence = block.confidence.text if block.confidence is not None and block.confidence.text is not None else 0.99
                transcript_line = TranscriptLine(
                    text=block.text,
                    confidence=confidence,
                    provider_name=parsed_document.parser_name,
                    bounding_box=block.bounding_box,
                    source_stage=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                )
                blocks.append(
                    TranscriptBlock(
                        block_id=block.block_id,
                        page_number=block.page_number,
                        text=block.text,
                        provider_name=parsed_document.parser_name,
                        confidence=confidence,
                        bounding_box=block.bounding_box,
                        source_stage=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                        block_type=block.block_type,
                        lines=[transcript_line],
                    )
                )
                continue
            if self._block_cropper is None:
                continue
            page_image = next((page.image_ref for page in parsed_document.pages if page.page_number == block.page_number), None)
            if page_image is None:
                continue
            try:
                cropped_image = await self._block_cropper.crop(page_image=page_image, block=block)
            except BlockCropError:
                raise
            except Exception as error:
                raise BlockCropError(str(error)) from error
            stage_artifacts.append(
                StageArtifact(
                    stage_name="block_crop",
                    provider_name=self._block_cropper.provider_name,
                    content_type=cropped_image.mime_type,
                    content=cropped_image.image_bytes,
                    always_include=debug,
                    summary={"blockId": block.block_id, "pageNumber": block.page_number},
                )
            )
            context = PipelineContext(
                task_id="transcription-block-fallback",
                trace_id="transcription-block-fallback",
                filename=f"block-{block.block_id}.png",
                file_bytes=cropped_image.image_bytes,
                document_id=document_id or "transcription-only",
                template_id=template_id,
                debug=debug,
                pipeline_profile=PipelineProfile.OCR_ONLY,
                expected_fields=[],
                source_filename=filename,
                source_file_bytes=source_file_bytes,
                source_content_type=content_type,
                parsed_document=parsed_document,
                block_ocr_hint=BlockOcrHint(
                    block_id=block.block_id,
                    block_type=block.block_type,
                    fallback_reason="low_block_confidence",
                    page_number=block.page_number,
                    reading_order=block.reading_order,
                    bounding_box=block.bounding_box,
                    mineru_text=block.text,
                    mineru_confidence=block.confidence.text if block.confidence is not None else None,
                ),
            )
            ocr_result = await self._block_ocr_provider.recognize(context)
            ordered_lines = sorted(ocr_result.lines, key=lambda item: (item.bounding_box.top, item.bounding_box.left))
            transcript_lines = [
                TranscriptLine(
                    text=line.text,
                    confidence=line.confidence,
                    provider_name=line.provider_name,
                    bounding_box=line.bounding_box,
                    source_stage=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                    polygon=line.polygon,
                )
                for line in ordered_lines
            ]
            blocks.append(
                TranscriptBlock(
                    block_id=block.block_id,
                    page_number=block.page_number,
                    text="\n".join(line.text for line in transcript_lines if line.text.strip()),
                    provider_name=self._block_ocr_provider.provider_name,
                    confidence=max((line.confidence for line in transcript_lines), default=0.0),
                    bounding_box=block.bounding_box,
                    source_stage=WorkflowStage.TRANSCRIBE_PAGE_OR_BLOCK.value,
                    block_type=block.block_type,
                    lines=transcript_lines,
                )
            )
        return blocks

    def _should_use_block_text(self, block) -> bool:
        if not block.text.strip():
            return False
        if block.block_type.lower() == "table":
            return False
        if block.confidence is None or block.confidence.text is None:
            return True
        return block.confidence.text >= _BLOCK_TEXT_CONFIDENCE_THRESHOLD

    def _resolve_transcribe_provider_name(self, parsed_document: ParsedDocument | None) -> str:
        if parsed_document is not None:
            return parsed_document.parser_name
        return self._ocr_provider.provider_name

    def _resolve_content_type(self, content_type: str | None) -> str:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        return normalized_content_type or "application/octet-stream"

    def _is_pdf(self, filename: str, content_type: str | None) -> bool:
        resolved_content_type = self._resolve_content_type(content_type)
        return resolved_content_type == "application/pdf" or filename.lower().endswith(".pdf")

    def _serialize_parsed_document(self, parsed_document: ParsedDocument) -> dict[str, object]:
        return {
            "filename": parsed_document.filename,
            "contentType": parsed_document.content_type,
            "parserName": parsed_document.parser_name,
            "pageCount": len(parsed_document.pages),
            "blockCount": len(parsed_document.blocks),
        }

    def _serialize_transcription_result(self, transcription_result: TranscriptionResult) -> dict[str, object]:
        return {
            "fullText": transcription_result.full_text,
            "blocks": [
                {
                    "blockId": block.block_id,
                    "pageNumber": block.page_number,
                    "text": block.text,
                    "providerName": block.provider_name,
                    "confidence": block.confidence,
                    "sourceStage": block.source_stage,
                }
                for block in transcription_result.blocks
            ],
        }


class VerifyTranscriptionUseCase:
    # 核对用例只消费转写结果和期望字段，不回头依赖数据源查询。
    def __init__(self, *, text_post_processor: TextPostProcessor | None = None) -> None:
        self._text_post_processor = text_post_processor

    async def execute(
        self,
        *,
        transcription_result: TranscriptionResult,
        expected_fields: list[ExpectedFieldInput],
        pipeline_context: PipelineContext | None = None,
    ) -> VerificationExecutionResult:
        compare_started_at = perf_counter()
        recognized_lines = self._build_recognized_lines(transcription_result)
        resolved_expected_fields = [
            ExpectedField(
                field_key=item.field_key,
                expected_text=item.expected_text,
                comparison_rule=item.comparison_rule if item.comparison_rule is not None else ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=item.review_confidence_threshold,
            )
            for item in expected_fields
            if item.required
        ]
        extraction_items = project_text_lines_to_extractions(
            expected_fields=resolved_expected_fields,
            recognized_lines=recognized_lines,
            pipeline_profile=PipelineProfile.OCR_ONLY,
            source_stage=WorkflowStage.COMPARE_FIELDS.value,
        )
        stage_metrics = [ _stage_metric(WorkflowStage.COMPARE_FIELDS.value, "transcript-matcher", compare_started_at) ]
        stage_artifacts = [
            StageArtifact(
                stage_name=WorkflowStage.COMPARE_FIELDS.value,
                provider_name="transcript-matcher",
                content_type="application/json",
                content=json.dumps({"fieldCount": len(resolved_expected_fields)}, ensure_ascii=False),
                always_include=True,
            )
        ]
        if self._text_post_processor is not None and pipeline_context is not None:
            expected_field_map = {
                field.field_key: field
                for field in resolved_expected_fields
            }
            rewritten_items = list(extraction_items)
            rewrite_started_at = perf_counter()
            rewritten_field_count = 0
            rewrite_indexes: list[int] = []
            rewrite_coroutines: list[object] = []
            for index, item in enumerate(extraction_items):
                expected_field = expected_field_map.get(item.field_key)
                if expected_field is not None and self._already_matches_expected(
                    expected_field=expected_field,
                    extracted_text=item.text,
                ):
                    # OCR 已经命中时直接保留，避免额外耗时和回归风险。
                    continue

                rewrite_indexes.append(index)
                rewrite_coroutines.append(
                    self._text_post_processor.process(
                        field_key=item.field_key,
                        ocr_text=item.ocr_raw_text or item.text,
                        ocr_confidence=item.confidence,
                        evidence_bbox=item.evidence_bbox,
                        context=pipeline_context,
                        recognized_lines=recognized_lines,
                    )
                )
                rewritten_field_count += 1

            if rewrite_coroutines:
                processed_results = await asyncio.gather(*rewrite_coroutines)
                for index, processed in zip(rewrite_indexes, processed_results):
                    item = extraction_items[index]
                    rewritten_items[index] = replace(
                        item,
                        text=processed.text,
                        confidence=processed.confidence,
                        provider_name=processed.provider_name,
                        source_stage=WorkflowStage.REWRITE_OR_RECOVER.value,
                        llm_corrected_text=processed.text,
                    )
            extraction_items = rewritten_items
            if rewritten_field_count > 0:
                stage_artifacts.append(
                    StageArtifact(
                        stage_name=WorkflowStage.REWRITE_OR_RECOVER.value,
                        provider_name=self._text_post_processor.provider_name,
                        content_type="application/json",
                        content=json.dumps(
                            {
                                "rewrittenFieldCount": rewritten_field_count,
                                "skippedFieldCount": len(extraction_items) - rewritten_field_count,
                            },
                            ensure_ascii=False,
                        ),
                        always_include=True,
                    )
                )
                stage_metrics.append(
                    StageMetric(
                        stage_name=WorkflowStage.REWRITE_OR_RECOVER.value,
                        provider_name=self._text_post_processor.provider_name,
                        status="succeeded",
                        duration_ms=(perf_counter() - rewrite_started_at) * 1000,
                    )
                )

        build_view_started_at = perf_counter()
        report = compare_extractions(
            expected_fields=resolved_expected_fields,
            extraction_items=extraction_items,
            pipeline_profile=PipelineProfile.OCR_THEN_LLM if self._text_post_processor is not None else PipelineProfile.OCR_ONLY,
        )
        verification_result = VerificationResult(
            status=report.status,
            summary=report.summary,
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
                    llm_corrected_text=item.llm_corrected_text,
                    diffs=item.diffs,
                    mismatch_location=item.mismatch_location,
                    evidence=item.evidence,
                )
                for item in report.items
            ],
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.BUILD_VIEW.value,
                provider_name="verification-view-builder",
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
        stage_metrics.append(_stage_metric(WorkflowStage.BUILD_VIEW.value, "verification-view-builder", build_view_started_at))
        return VerificationExecutionResult(
            verification_result=verification_result,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
        )

    def _already_matches_expected(
        self,
        *,
        expected_field: ExpectedField,
        extracted_text: str,
    ) -> bool:
        if extracted_text == expected_field.expected_text:
            return True
        if expected_field.comparison_rule == ComparisonRule.VERBATIM_MATCH:
            return False
        return normalize_text(extracted_text) == normalize_text(expected_field.expected_text)

    def _build_recognized_lines(self, transcription_result: TranscriptionResult) -> list[RecognizedTextLine]:
        lines: list[RecognizedTextLine] = []
        for block in transcription_result.blocks:
            source_lines = block.lines or [
                TranscriptLine(
                    text=block.text,
                    confidence=block.confidence,
                    provider_name=block.provider_name,
                    bounding_box=block.bounding_box,
                    source_stage=block.source_stage,
                )
            ]
            for line in source_lines:
                lines.append(
                    RecognizedTextLine(
                        text=line.text,
                        confidence=line.confidence,
                        provider_name=line.provider_name,
                        bounding_box=line.bounding_box,
                        polygon=line.polygon,
                    )
                )
        return lines

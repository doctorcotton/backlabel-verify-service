from __future__ import annotations

import json
from dataclasses import replace
from time import perf_counter

from backlabel_verify_service.application.models import (
    BlockOcrHint,
    BlockPlanAction,
    CroppedBlockImage,
    ParsedDocument,
    PlannedDocumentBlock,
)
from backlabel_verify_service.application.pipeline_registry import (
    PipelineContext,
    PipelineRunResult,
    StageArtifact,
    StageMetric,
)
from backlabel_verify_service.application.ports import (
    BlockCropper,
    OcrProvider,
    TextPostProcessor,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    CanonicalExtractionItem,
    PipelineProfile,
    RecognizedTextLine,
)
from backlabel_verify_service.domain.verification import (
    project_text_lines_to_extractions,
)

BLOCK_TEXT_CONFIDENCE_THRESHOLD = 0.85


def _stream_pipeline_progress(context: PipelineContext, message: str) -> None:
    if context.debug:
        print(message, flush=True)


def _stage_metric(stage_name: str, provider_name: str, started_at: float) -> StageMetric:
    return StageMetric(
        stage_name=stage_name,
        provider_name=provider_name,
        status="succeeded",
        duration_ms=(perf_counter() - started_at) * 1000,
    )


def _provider_name(provider: object, default: str) -> str:
    return getattr(provider, "provider_name", default)


class PaddleOcrOnlyRunner:
    profile = PipelineProfile.OCR_ONLY

    def __init__(
        self,
        *,
        ocr_provider: OcrProvider,
        block_cropper: BlockCropper | None = None,
        block_ocr_provider: OcrProvider | None = None,
    ) -> None:
        self._ocr_provider = ocr_provider
        self._block_cropper = block_cropper
        self._block_ocr_provider = block_ocr_provider or ocr_provider
        self.providers = ["mock-rasterizer", "mock-roi", self._ocr_provider.provider_name]
        if self._block_ocr_provider.provider_name != self._ocr_provider.provider_name:
            self.providers.append(self._block_ocr_provider.provider_name)

    async def run(self, context: PipelineContext) -> PipelineRunResult:
        ocr_stage_result = await _run_ocr_stage(
            context=context,
            ocr_provider=self._ocr_provider,
            canonical_provider_name=self._ocr_provider.provider_name,
            block_cropper=self._block_cropper,
            block_ocr_provider=self._block_ocr_provider,
        )
        return PipelineRunResult(
            extraction_items=ocr_stage_result["extraction_items"],
            stage_artifacts=ocr_stage_result["stage_artifacts"],
            stage_metrics=ocr_stage_result["stage_metrics"],
        )


class MockVlmOnlyRunner:
    profile = PipelineProfile.VLM_ONLY
    providers = ["mock-rasterizer", "mock-roi", "mock-vlm"]

    async def run(self, context: PipelineContext) -> PipelineRunResult:
        stage_artifacts: list[StageArtifact] = []
        stage_metrics: list[StageMetric] = []

        rasterize_started_at = perf_counter()
        stage_artifacts.append(
            StageArtifact(
                stage_name="rasterize",
                provider_name="mock-rasterizer",
                content_type="application/json",
                content='{"mode":"bitmap"}',
            )
        )
        stage_metrics.append(_stage_metric("rasterize", "mock-rasterizer", rasterize_started_at))

        roi_started_at = perf_counter()
        stage_artifacts.append(
            StageArtifact(
                stage_name="roi_detect",
                provider_name="mock-roi",
                content_type="application/json",
                content='{"region":"right-panel"}',
            )
        )
        stage_metrics.append(_stage_metric("roi_detect", "mock-roi", roi_started_at))

        extract_started_at = perf_counter()
        extraction_items = [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂唐",
                confidence=0.42 if context.document_id == "doc-low-confidence" else 0.93,
                provider_name="mock-vlm",
                pipeline_profile=context.pipeline_profile,
                source_stage="extract",
            )
        ]
        stage_artifacts.append(
            StageArtifact(
                stage_name="canonical_extraction",
                provider_name="mock-vlm",
                content_type="application/json",
                content='{"fieldCount":1,"provider":"mock-vlm"}',
                always_include=True,
            )
        )
        stage_metrics.append(_stage_metric("extract", "mock-vlm", extract_started_at))
        return PipelineRunResult(
            extraction_items=extraction_items,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
        )


class PaddleOcrThenLlmRunner:
    profile = PipelineProfile.OCR_THEN_LLM

    def __init__(
        self,
        *,
        ocr_provider: OcrProvider,
        block_cropper: BlockCropper | None = None,
        block_ocr_provider: OcrProvider | None = None,
        text_post_processor: TextPostProcessor,
    ) -> None:
        self._ocr_provider = ocr_provider
        self._block_cropper = block_cropper
        self._block_ocr_provider = block_ocr_provider or ocr_provider
        self._text_post_processor = text_post_processor
        self.providers = [
            "mock-rasterizer",
            "mock-roi",
            self._ocr_provider.provider_name,
            self._text_post_processor.provider_name,
        ]
        if self._block_ocr_provider.provider_name != self._ocr_provider.provider_name:
            self.providers.append(self._block_ocr_provider.provider_name)

    async def run(self, context: PipelineContext) -> PipelineRunResult:
        _stream_pipeline_progress(context, "[pipeline] OCR 开始")
        ocr_started_at = perf_counter()
        ocr_stage_result = await _run_ocr_stage(
            context=context,
            ocr_provider=self._ocr_provider,
            canonical_provider_name=self._ocr_provider.provider_name,
            block_cropper=self._block_cropper,
            block_ocr_provider=self._block_ocr_provider,
        )
        field_items = list(ocr_stage_result["extraction_items"])
        ocr_duration_ms = (perf_counter() - ocr_started_at) * 1000
        _stream_pipeline_progress(
            context,
            f"[pipeline] OCR 完成，共 {len(field_items)} 个字段 ({ocr_duration_ms:.0f}ms)",
        )

        post_process_started_at = perf_counter()
        extraction_items: list[CanonicalExtractionItem] = []
        if field_items:
            _stream_pipeline_progress(context, f"[pipeline] 视觉后处理开始，共 {len(field_items)} 个字段")
        for index, item in enumerate(field_items, start=1):
            progress = f"[{index}/{len(field_items)}]"
            _stream_pipeline_progress(context, f"[pipeline] {progress} {item.field_key} 开始")
            field_started_at = perf_counter()
            ocr_raw_text = item.ocr_raw_text or item.text
            processed = await self._text_post_processor.process(
                field_key=item.field_key,
                ocr_text=ocr_raw_text,
                ocr_confidence=item.confidence,
                evidence_bbox=item.evidence_bbox,
                context=context,
                recognized_lines=ocr_stage_result["recognized_lines"],
            )
            field_duration_ms = (perf_counter() - field_started_at) * 1000
            _stream_pipeline_progress(
                context,
                f"[pipeline] {progress} {item.field_key} 完成 ({field_duration_ms:.0f}ms)",
            )
            extraction_items.append(
                replace(
                    item,
                    text=processed.text,
                    confidence=processed.confidence,
                    provider_name=processed.provider_name,
                    source_stage="post_process",
                    llm_corrected_text=processed.text,
                )
            )
        if field_items:
            post_process_duration_ms = (perf_counter() - post_process_started_at) * 1000
            _stream_pipeline_progress(
                context,
                f"[pipeline] 视觉后处理完成 ({post_process_duration_ms:.0f}ms)",
            )

        stage_artifacts = list(ocr_stage_result["stage_artifacts"])
        stage_artifacts.append(
            StageArtifact(
                stage_name="canonical_extraction",
                provider_name=self._text_post_processor.provider_name,
                content_type="application/json",
                content=f'{{"fieldCount":{len(extraction_items)},"provider":"{self._text_post_processor.provider_name}"}}',
                always_include=True,
            )
        )
        stage_metrics = list(ocr_stage_result["stage_metrics"])
        stage_metrics.append(
            _stage_metric("post_process", self._text_post_processor.provider_name, post_process_started_at)
        )
        return PipelineRunResult(
            extraction_items=extraction_items,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
        )


async def _run_ocr_stage(
    *,
    context: PipelineContext,
    ocr_provider: OcrProvider,
    canonical_provider_name: str,
    block_cropper: BlockCropper | None = None,
    block_ocr_provider: OcrProvider | None = None,
) -> dict[str, object]:
    if context.parsed_document is not None:
        return await _run_parsed_document_ocr_stage(
            context=context,
            parsed_document=context.parsed_document,
            ocr_provider=ocr_provider,
            canonical_provider_name=canonical_provider_name,
            block_cropper=block_cropper,
            block_ocr_provider=block_ocr_provider or ocr_provider,
        )

    stage_artifacts: list[StageArtifact] = []
    stage_metrics: list[StageMetric] = []

    rasterize_started_at = perf_counter()
    stage_artifacts.append(
        StageArtifact(
            stage_name="rasterize",
            provider_name="mock-rasterizer",
            content_type="application/json",
            content='{"mode":"bitmap"}',
        )
    )
    stage_metrics.append(_stage_metric("rasterize", "mock-rasterizer", rasterize_started_at))

    roi_started_at = perf_counter()
    stage_artifacts.append(
        StageArtifact(
            stage_name="roi_detect",
            provider_name="mock-roi",
            content_type="application/json",
            content='{"region":"full-image"}',
        )
    )
    stage_metrics.append(_stage_metric("roi_detect", "mock-roi", roi_started_at))

    extract_started_at = perf_counter()
    ocr_result = await ocr_provider.recognize(context)
    extraction_items = project_text_lines_to_extractions(
        expected_fields=context.expected_fields,
        recognized_lines=ocr_result.lines,
        pipeline_profile=context.pipeline_profile,
        source_stage="extract",
    )
    stage_artifacts.append(
        StageArtifact(
            stage_name="extract",
            provider_name=ocr_provider.provider_name,
            content_type="application/json",
            content=ocr_result.artifact_json,
            summary=ocr_result.summary,
        )
    )
    stage_artifacts.append(
        StageArtifact(
            stage_name="canonical_extraction",
            provider_name=canonical_provider_name,
            content_type="application/json",
            content=f'{{"fieldCount":{len(extraction_items)},"provider":"{canonical_provider_name}"}}',
            always_include=True,
        )
    )
    stage_metrics.append(_stage_metric("extract", ocr_provider.provider_name, extract_started_at))
    return {
        "extraction_items": extraction_items,
        "stage_artifacts": stage_artifacts,
        "stage_metrics": stage_metrics,
        "recognized_lines": ocr_result.lines,
    }


async def _run_parsed_document_ocr_stage(
    *,
    context: PipelineContext,
    parsed_document: ParsedDocument,
    ocr_provider: OcrProvider,
    canonical_provider_name: str,
    block_cropper: BlockCropper | None,
    block_ocr_provider: OcrProvider,
) -> dict[str, object]:
    stage_artifacts: list[StageArtifact] = []
    stage_metrics: list[StageMetric] = []
    block_route_debug: list[dict[str, object]] = []
    planned_blocks = context.planned_blocks or _plan_document_blocks(
        parsed_document,
        allow_fallback=block_cropper is not None,
    )

    block_plan_started_at = perf_counter()
    stage_artifacts.append(
        StageArtifact(
            stage_name="block_plan",
            provider_name="mineru-block-planner",
            content_type="application/json",
            content=json.dumps(
                {
                    "plannedBlocks": [
                        {
                            "blockId": item.block.block_id,
                            "pageNumber": item.block.page_number,
                            "action": item.action.value,
                            "reason": item.reason,
                        }
                        for item in planned_blocks
                    ]
                },
                ensure_ascii=False,
            ),
            summary={"plannedBlockCount": len(planned_blocks)},
        )
    )
    stage_metrics.append(_stage_metric("block_plan", "mineru-block-planner", block_plan_started_at))

    recognized_lines: list[RecognizedTextLine] = []
    for planned_block in planned_blocks:
        if planned_block.action == BlockPlanAction.USE_BLOCK_TEXT:
            recognized_lines.append(_line_from_block(planned_block.block))
            continue
        if block_cropper is None:
            recognized_lines.append(_line_from_block(planned_block.block))
            continue

        page_image = _find_page_image(parsed_document, planned_block.block.page_number)
        crop_started_at = perf_counter()
        cropped = await block_cropper.crop(page_image=page_image, block=planned_block.block)
        cropper_provider_name = _provider_name(block_cropper, "block-cropper")
        stage_metrics.append(_stage_metric("block_crop", cropper_provider_name, crop_started_at))
        stage_artifacts.append(
            StageArtifact(
                stage_name="block_crop",
                provider_name=cropper_provider_name,
                content_type=cropped.mime_type,
                content=cropped.image_bytes,
                summary={
                    "blockId": planned_block.block.block_id,
                    "pageNumber": planned_block.block.page_number,
                    "offsetX": cropped.offset_x,
                    "offsetY": cropped.offset_y,
                    "scale": cropped.scale,
                },
            )
        )

        extract_started_at = perf_counter()
        block_context = replace(
            context,
            filename=f"block-{planned_block.block.block_id}.png",
            file_bytes=cropped.image_bytes,
            block_ocr_hint=_build_block_ocr_hint(planned_block),
        )
        ocr_result = await block_ocr_provider.recognize(block_context)
        stage_metrics.append(_stage_metric("extract", block_ocr_provider.provider_name, extract_started_at))
        block_route_debug.append(_build_block_route_debug(planned_block=planned_block, ocr_result=ocr_result))
        recognized_lines.extend(_restore_cropped_lines(ocr_result.lines, cropped))

    extraction_items = project_text_lines_to_extractions(
        expected_fields=context.expected_fields,
        recognized_lines=recognized_lines,
        pipeline_profile=context.pipeline_profile,
        source_stage="extract",
    )
    stage_artifacts.append(
        StageArtifact(
            stage_name="extract",
            provider_name=block_ocr_provider.provider_name,
            content_type="application/json",
            content=json.dumps(
                {
                    "recognizedLineCount": len(recognized_lines),
                    "provider": block_ocr_provider.provider_name,
                    "blockTextLineCount": sum(
                        1 for item in planned_blocks if item.action == BlockPlanAction.USE_BLOCK_TEXT
                    ),
                    "blockRouteDebug": block_route_debug,
                },
                ensure_ascii=False,
            ),
            summary={
                "recognizedLineCount": len(recognized_lines),
                "fallbackBlockCount": len(block_route_debug),
            },
        )
    )
    stage_artifacts.append(
        StageArtifact(
            stage_name="canonical_extraction",
            provider_name=canonical_provider_name,
            content_type="application/json",
            content=f'{{"fieldCount":{len(extraction_items)},"provider":"{canonical_provider_name}"}}',
            always_include=True,
        )
    )
    return {
        "extraction_items": extraction_items,
        "stage_artifacts": stage_artifacts,
        "stage_metrics": stage_metrics,
        "recognized_lines": recognized_lines,
    }


def _build_block_ocr_hint(planned_block: PlannedDocumentBlock) -> BlockOcrHint:
    block = planned_block.block
    confidence = block.confidence.text if block.confidence is not None else None
    return BlockOcrHint(
        block_id=block.block_id,
        block_type=block.block_type,
        fallback_reason=planned_block.reason,
        page_number=block.page_number,
        reading_order=block.reading_order,
        bounding_box=block.bounding_box,
        mineru_text=block.text.strip() or None,
        mineru_confidence=confidence,
        spans=list(block.spans),
    )


def _build_block_route_debug(
    *,
    planned_block: PlannedDocumentBlock,
    ocr_result,
) -> dict[str, object]:
    parsed_artifact = _safe_load_json(ocr_result.artifact_json)
    summary = dict(ocr_result.summary)
    return {
        "blockId": planned_block.block.block_id,
        "pageNumber": planned_block.block.page_number,
        "fallbackReason": planned_block.reason,
        "selectedRoute": summary.get("selectedRoute"),
        "candidateScores": summary.get("candidateScores"),
        "artifact": parsed_artifact,
    }


def _safe_load_json(payload: str) -> object:
    try:
        return json.loads(payload)
    except Exception:
        return payload


def _plan_document_blocks(
    parsed_document: ParsedDocument,
    *,
    allow_fallback: bool,
) -> list[PlannedDocumentBlock]:
    planned: list[PlannedDocumentBlock] = []
    for block in sorted(
        parsed_document.blocks,
        key=lambda item: (item.page_number, item.reading_order, item.bounding_box.top, item.bounding_box.left),
    ):
        block_text = block.text.strip()
        confidence = block.confidence.text if block.confidence is not None else None
        if not block_text:
            planned.append(
                PlannedDocumentBlock(
                    block=block,
                    action=BlockPlanAction.FALLBACK_OCR,
                    reason="missing_text",
                )
            )
            continue
        if allow_fallback and confidence is not None and confidence < BLOCK_TEXT_CONFIDENCE_THRESHOLD:
            planned.append(
                PlannedDocumentBlock(
                    block=block,
                    action=BlockPlanAction.FALLBACK_OCR,
                    reason="low_text_confidence",
                )
            )
            continue
        if allow_fallback and "table" in block.block_type.lower():
            planned.append(
                PlannedDocumentBlock(
                    block=block,
                    action=BlockPlanAction.FALLBACK_OCR,
                    reason="table_block",
                )
            )
            continue
        planned.append(
            PlannedDocumentBlock(
                block=block,
                action=BlockPlanAction.USE_BLOCK_TEXT,
                reason="mineru_text_preferred",
            )
        )
    return planned


def _line_from_block(block) -> RecognizedTextLine:
    confidence = block.confidence.text if block.confidence is not None and block.confidence.text is not None else 1.0
    bbox = block.bounding_box
    return RecognizedTextLine(
        text=block.text,
        confidence=confidence,
        provider_name=block.source.value,
        bounding_box=BoundingBox(
            left=bbox.left,
            top=bbox.top,
            width=bbox.width,
            height=bbox.height,
        ),
        polygon=(),
    )


def _find_page_image(parsed_document: ParsedDocument, page_number: int):
    for page in parsed_document.pages:
        if page.page_number == page_number:
            return page.image_ref
    raise LookupError(f"missing page image for page {page_number}")


def _restore_cropped_lines(
    lines: list[RecognizedTextLine],
    cropped: CroppedBlockImage,
) -> list[RecognizedTextLine]:
    restored_lines: list[RecognizedTextLine] = []
    for line in lines:
        restored_lines.append(
            RecognizedTextLine(
                text=line.text,
                confidence=line.confidence,
                provider_name=line.provider_name,
                bounding_box=BoundingBox(
                    left=cropped.offset_x + line.bounding_box.left / cropped.scale,
                    top=cropped.offset_y + line.bounding_box.top / cropped.scale,
                    width=line.bounding_box.width / cropped.scale,
                    height=line.bounding_box.height / cropped.scale,
                ),
                polygon=tuple(
                    (
                        cropped.offset_x + point[0] / cropped.scale,
                        cropped.offset_y + point[1] / cropped.scale,
                    )
                    for point in line.polygon
                ),
            )
        )
    return restored_lines

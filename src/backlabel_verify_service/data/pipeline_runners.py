from __future__ import annotations

from dataclasses import replace
from time import perf_counter

from backlabel_verify_service.application.pipeline_registry import PipelineContext, PipelineRunResult, StageArtifact, StageMetric
from backlabel_verify_service.application.ports import OcrProvider, TextPostProcessor
from backlabel_verify_service.domain.models import CanonicalExtractionItem, PipelineProfile
from backlabel_verify_service.domain.verification import project_text_lines_to_extractions


def _stage_metric(stage_name: str, provider_name: str, started_at: float) -> StageMetric:
    return StageMetric(
        stage_name=stage_name,
        provider_name=provider_name,
        status="succeeded",
        duration_ms=(perf_counter() - started_at) * 1000,
    )


class PaddleOcrOnlyRunner:
    profile = PipelineProfile.OCR_ONLY

    def __init__(self, *, ocr_provider: OcrProvider) -> None:
        self._ocr_provider = ocr_provider
        self.providers = ["mock-rasterizer", "mock-roi", self._ocr_provider.provider_name]

    async def run(self, context: PipelineContext) -> PipelineRunResult:
        ocr_stage_result = await _run_ocr_stage(
            context=context,
            ocr_provider=self._ocr_provider,
            canonical_provider_name=self._ocr_provider.provider_name,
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
        text_post_processor: TextPostProcessor,
    ) -> None:
        self._ocr_provider = ocr_provider
        self._text_post_processor = text_post_processor
        self.providers = [
            "mock-rasterizer",
            "mock-roi",
            self._ocr_provider.provider_name,
            self._text_post_processor.provider_name,
        ]

    async def run(self, context: PipelineContext) -> PipelineRunResult:
        ocr_stage_result = await _run_ocr_stage(
            context=context,
            ocr_provider=self._ocr_provider,
            canonical_provider_name=self._ocr_provider.provider_name,
        )

        post_process_started_at = perf_counter()
        extraction_items: list[CanonicalExtractionItem] = []
        for item in ocr_stage_result["extraction_items"]:
            ocr_raw_text = item.ocr_raw_text or item.text
            processed = await self._text_post_processor.process(
                field_key=item.field_key,
                ocr_text=ocr_raw_text,
                context=context,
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
) -> dict[str, list[StageArtifact] | list[StageMetric] | list[CanonicalExtractionItem]]:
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
    }

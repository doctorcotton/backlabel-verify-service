from __future__ import annotations

from time import perf_counter

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import CanonicalExtractionItem, PipelineProfile


class MockOcrOnlyRunner:
    profile = PipelineProfile.OCR_ONLY
    providers = ["mock-rasterizer", "mock-roi", "mock-ocr"]

    async def run(self, context: PipelineContext) -> list[CanonicalExtractionItem]:
        started_at = perf_counter()
        items = [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂唐" if context.document_id == "doc-low-confidence" else "饮用水，白砂糖",
                confidence=0.99,
                provider_name="mock-ocr",
                pipeline_profile=context.pipeline_profile,
                source_stage="ocr_extraction",
            )
        ]
        context.record_provider_stage(
            provider_name="mock-ocr",
            stage_name="ocr_extraction",
            duration_ms=(perf_counter() - started_at) * 1000,
        )
        return items


class MockVlmOnlyRunner:
    profile = PipelineProfile.VLM_ONLY
    providers = ["mock-rasterizer", "mock-roi", "mock-vlm"]

    async def run(self, context: PipelineContext) -> list[CanonicalExtractionItem]:
        started_at = perf_counter()
        items = [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂唐",
                confidence=0.42 if context.document_id == "doc-low-confidence" else 0.93,
                provider_name="mock-vlm",
                pipeline_profile=context.pipeline_profile,
                source_stage="vlm_extraction",
            )
        ]
        context.record_provider_stage(
            provider_name="mock-vlm",
            stage_name="vlm_extraction",
            duration_ms=(perf_counter() - started_at) * 1000,
        )
        return items


class MockOcrThenLlmRunner:
    profile = PipelineProfile.OCR_THEN_LLM
    providers = ["mock-rasterizer", "mock-roi", "mock-ocr", "mock-llm"]

    async def run(self, context: PipelineContext) -> list[CanonicalExtractionItem]:
        ocr_started_at = perf_counter()
        ocr_raw_text = "饮用水，白砂唐"
        context.record_provider_stage(
            provider_name="mock-ocr",
            stage_name="ocr_extraction",
            duration_ms=(perf_counter() - ocr_started_at) * 1000,
        )

        llm_started_at = perf_counter()
        items = [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂糖",
                confidence=0.98,
                provider_name="mock-llm",
                pipeline_profile=context.pipeline_profile,
                source_stage="llm_structuring",
                ocr_raw_text=ocr_raw_text,
                llm_corrected_text="饮用水，白砂糖",
            )
        ]
        context.record_provider_stage(
            provider_name="mock-llm",
            stage_name="llm_structuring",
            duration_ms=(perf_counter() - llm_started_at) * 1000,
        )
        return items

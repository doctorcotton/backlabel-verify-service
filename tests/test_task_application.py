from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.adaptive_block_ocr_provider import AdaptiveBlockOcrProvider
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedFieldInput,
    ExpectedField,
    OcrProviderResult,
    PipelineProfile,
    RecognizedTextLine,
)
from tests.support import build_test_service


async def test_ocr_then_llm_task_keeps_ocr_and_llm_text() -> None:
    service = build_test_service()

    task = await service.submit_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.report is not None
    assert finished_task.report.pipeline_profile == "ocr_then_llm"
    assert finished_task.report.items[0].ocr_raw_text == "饮用水，白砂唐"
    assert finished_task.report.items[0].llm_corrected_text == "饮用水，白砂糖"
    assert finished_task.report.items[0].decision_reason == "exact_text_matched"


async def test_vlm_only_task_exposes_artifacts() -> None:
    service = build_test_service()

    task = await service.submit_task(
        filename="sample.svg",
        file_bytes=b"<svg />",
        content_type="image/svg+xml",
        document_id="doc-low-confidence",
        pipeline_profile=PipelineProfile.VLM_ONLY,
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    artifacts = await service.list_artifacts(task.task_id)

    stage_names = [artifact.stage_name for artifact in artifacts]
    assert "source_file" in stage_names
    assert "canonical_extraction" in stage_names
    assert "verification_report" in stage_names


class StubExpectedFieldProvider:
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        return [
            ExpectedField(
                field_key="product_name",
                expected_text="外星人电解质",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.6,
            )
        ]


class StubRealFileOcrProvider:
    provider_name = "paddleocr-ppocrv5-server"
    model_profile = "ppocrv5-server"

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="外星人电解质",
                    confidence=0.99,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=10, top=10, width=80, height=20),
                    polygon=((10, 10), (90, 10), (90, 30), (10, 30)),
                )
            ],
            artifact_json='{"rec_texts":["外星人电解质"],"rec_scores":[0.99]}',
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": 0.99,
            },
        )


async def test_build_default_allows_injecting_expected_field_provider() -> None:
    service = VerificationApplicationService.build_default(
        expected_field_provider=StubExpectedFieldProvider(),
        ocr_provider=StubRealFileOcrProvider(),
    )

    task = await service.submit_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="real-svg-smoke",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.report is not None
    assert finished_task.report.items[0].field_key == "product_name"
    assert finished_task.report.items[0].expected_text == "外星人电解质"


def test_build_default_uses_adaptive_block_ocr_provider_for_pdf_fallback() -> None:
    service = VerificationApplicationService.build_default()

    pipeline_registry = service._use_case._pipeline_registry
    ocr_runner = pipeline_registry._runners[PipelineProfile.OCR_ONLY]
    llm_runner = pipeline_registry._runners[PipelineProfile.OCR_THEN_LLM]

    assert isinstance(ocr_runner._block_ocr_provider, AdaptiveBlockOcrProvider)
    assert isinstance(llm_runner._block_ocr_provider, AdaptiveBlockOcrProvider)


async def test_submit_transcription_task_returns_transcription_result() -> None:
    service = build_test_service()

    task = await service.submit_transcription_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-pass",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.transcription is not None
    assert finished_task.transcription.full_text == "饮用水，白砂唐"
    assert finished_task.transcription.blocks[0].text == "饮用水，白砂唐"
    assert finished_task.verification is None


async def test_submit_verification_task_accepts_inline_expected_fields() -> None:
    service = build_test_service()

    task = await service.submit_verification_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="doc-pass",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.transcription is not None
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].actual_text == "饮用水，白砂糖"
    assert finished_task.verification.items[0].status == "PASS"

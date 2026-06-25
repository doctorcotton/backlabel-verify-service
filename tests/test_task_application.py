import asyncio

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.adaptive_block_ocr_provider import AdaptiveBlockOcrProvider
from backlabel_verify_service.data.text_post_processors import (
    MockTextPostProcessor,
    OpenAiVisionTextPostProcessor,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedFieldInput,
    ExpectedField,
    OcrProviderResult,
    PipelineProfile,
    RecognizedTextLine,
    TextPostProcessResult,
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


def test_build_default_keeps_mock_post_processor_without_explicit_opt_in(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-for-test")
    monkeypatch.delenv("BACKLABEL_ENABLE_DEFAULT_VISION_POST_PROCESSOR", raising=False)

    service = VerificationApplicationService.build_default()

    llm_runner = service._use_case._pipeline_registry._runners[PipelineProfile.OCR_THEN_LLM]
    assert isinstance(llm_runner._text_post_processor, MockTextPostProcessor)


def test_build_default_uses_openai_post_processor_after_explicit_opt_in(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-for-test")
    monkeypatch.setenv("BACKLABEL_ENABLE_DEFAULT_VISION_POST_PROCESSOR", "1")

    service = VerificationApplicationService.build_default()

    llm_runner = service._use_case._pipeline_registry._runners[PipelineProfile.OCR_THEN_LLM]
    assert isinstance(llm_runner._text_post_processor, OpenAiVisionTextPostProcessor)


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


class ExactMatchOcrProvider:
    provider_name = "paddleocr-ppocrv5-server"
    model_profile = "ppocrv5-server"

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="饮用水，白砂糖",
                    confidence=0.99,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=10, top=10, width=80, height=20),
                    polygon=((10, 10), (90, 10), (90, 30), (10, 30)),
                )
            ],
            artifact_json='{"rec_texts":["饮用水，白砂糖"],"rec_scores":[0.99]}',
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": 0.99,
            },
        )


class CountingTextPostProcessor:
    provider_name = "counting-llm"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult:
        del ocr_confidence, evidence_bbox, context, recognized_lines
        self.calls.append(field_key)
        return TextPostProcessResult(
            text=f"{ocr_text}-llm",
            confidence=0.98,
            provider_name=self.provider_name,
        )


class SlowTextPostProcessor:
    provider_name = "slow-llm"

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult:
        del field_key, ocr_confidence, evidence_bbox, context, recognized_lines
        await asyncio.sleep(0.01)
        return TextPostProcessResult(
            text=ocr_text.replace("唐", "糖"),
            confidence=0.98,
            provider_name=self.provider_name,
        )


class TwoFieldOcrProvider:
    provider_name = "paddleocr-ppocrv5-server"
    model_profile = "ppocrv5-server"

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="饮用水，白砂唐",
                    confidence=0.93,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=10, top=10, width=100, height=20),
                    polygon=((10, 10), (110, 10), (110, 30), (10, 30)),
                ),
                RecognizedTextLine(
                    text="净含量:600m1",
                    confidence=0.92,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=10, top=40, width=100, height=20),
                    polygon=((10, 40), (110, 40), (110, 60), (10, 60)),
                ),
            ],
            artifact_json='{"rec_texts":["饮用水，白砂唐","净含量:600m1"],"rec_scores":[0.93,0.92]}',
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 2,
                "avgConfidence": 0.925,
            },
        )


class ConcurrencyGateTextPostProcessor:
    provider_name = "gate-llm"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._gate = asyncio.Event()

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult:
        del ocr_confidence, evidence_bbox, context, recognized_lines
        self.calls.append(field_key)
        if len(self.calls) >= 2:
            self._gate.set()
        await self._gate.wait()
        replacements = {
            "ingredients": "饮用水，白砂糖",
            "net_volume": "净含量:600mL",
        }
        return TextPostProcessResult(
            text=replacements[field_key],
            confidence=0.98,
            provider_name=self.provider_name,
        )


async def test_submit_verification_task_skips_llm_when_ocr_already_exact_match() -> None:
    text_post_processor = CountingTextPostProcessor()
    service = build_test_service(
        ocr_provider=ExactMatchOcrProvider(),
        text_post_processor=text_post_processor,
    )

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
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].actual_text == "饮用水，白砂糖"
    assert finished_task.verification.items[0].llm_corrected_text is None
    assert text_post_processor.calls == []


async def test_submit_verification_task_records_real_rewrite_duration() -> None:
    service = build_test_service(
        text_post_processor=SlowTextPostProcessor(),
    )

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

    recorder = service._use_case.telemetry_recorder
    rewrite_metrics = [
        metric
        for metric in recorder.provider_stage_metrics
        if metric["stage_name"] == "rewrite_or_recover" and metric["provider_name"] == "slow-llm"
    ]

    assert len(rewrite_metrics) == 1
    assert rewrite_metrics[0]["duration_ms"] > 0


async def test_submit_verification_task_rewrites_multiple_fields_concurrently() -> None:
    text_post_processor = ConcurrencyGateTextPostProcessor()
    service = build_test_service(
        ocr_provider=TwoFieldOcrProvider(),
        text_post_processor=text_post_processor,
    )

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
            ),
            ExpectedFieldInput(
                field_key="net_volume",
                expected_text="净含量:600mL",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            ),
        ],
        document_id="doc-two-fields",
        template_id=None,
        debug=True,
    )

    await asyncio.wait_for(service.run_task(task.task_id), timeout=0.1)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.verification is not None
    assert {item.field_key for item in finished_task.verification.items} == {"ingredients", "net_volume"}
    assert text_post_processor.calls == ["ingredients", "net_volume"]

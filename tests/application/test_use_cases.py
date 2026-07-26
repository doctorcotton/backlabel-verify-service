from collections import Counter
from datetime import datetime

from backlabel_verify_service.application.models import (
    PreparedSourceDocument,
    TaskStatus,
    VerificationTask,
)
from backlabel_verify_service.application.pipeline_registry import (
    PipelineContext,
    PipelineRegistry,
    PipelineRunResult,
    StageArtifact,
    StageMetric,
)
from backlabel_verify_service.application.ports import SourceDocumentPreprocessError
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.data.pipeline_runners import PaddleOcrOnlyRunner
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
    BoundingBox,
    CanonicalExtractionItem,
    ComparisonRule,
    ExpectedField,
    OcrProviderResult,
    PipelineProfile,
    RecognizedTextLine,
)
from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


class StubTaskRepository:
    def __init__(self) -> None:
        self.saved: dict[str, VerificationTask] = {}

    async def save_task(self, task: VerificationTask) -> None:
        self.saved[task.task_id] = task

    async def get_task(self, task_id: str) -> VerificationTask | None:
        return self.saved.get(task_id)

    async def update_task(self, task: VerificationTask) -> None:
        self.saved[task.task_id] = task

    async def claim_task(
        self,
        task_id: str,
        *,
        from_statuses: tuple[TaskStatus, ...],
        started_at: datetime,
    ) -> VerificationTask | None:
        task = self.saved.get(task_id)
        if task is None or task.status not in from_statuses:
            return None
        task.status = TaskStatus.RUNNING
        task.started_at = started_at
        self.saved[task_id] = task
        return task


class StubExpectedFieldProvider:
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        return [
            ExpectedField(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.6,
            )
        ]


class StubArtifactIndexRepository:
    def __init__(self) -> None:
        self.items: dict[str, list[ArtifactReference]] = {}

    async def save_reference(self, task_id: str, artifact: ArtifactReference) -> None:
        self.items.setdefault(task_id, []).append(artifact)

    async def list_by_task(self, task_id: str) -> list[ArtifactReference]:
        return list(self.items.get(task_id, []))

    async def get_by_id(self, artifact_id: str) -> ArtifactReference | None:
        for artifacts in self.items.values():
            for artifact in artifacts:
                if artifact.artifact_id == artifact_id:
                    return artifact
        return None


class StubArtifactContentStore:
    def __init__(self) -> None:
        self.contents: dict[str, bytes] = {}

    async def put_bytes(self, *, task_id: str, artifact_id: str, content: bytes, content_type: str) -> ArtifactStoragePointer:
        storage_key = f"{task_id}/{artifact_id}"
        self.contents[storage_key] = content
        return ArtifactStoragePointer(
            storage_key=storage_key,
            storage_uri=f"memory://artifacts/{storage_key}",
            content_length=len(content),
        )

    async def get_bytes(self, storage_key: str) -> bytes | None:
        return self.contents.get(storage_key)


class StubJobDispatcher:
    def __init__(self) -> None:
        self.task_ids: list[str] = []

    async def dispatch(self, task_id: str) -> None:
        self.task_ids.append(task_id)


class PassthroughSourceDocumentPreprocessor:
    async def preprocess(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> PreparedSourceDocument:
        return PreparedSourceDocument(
            filename=filename,
            content_type=content_type or "application/octet-stream",
            file_bytes=file_bytes,
        )


class SvgToPngSourceDocumentPreprocessor:
    provider_name = "stub-svg-renderer"
    rendered_png_bytes = b"\x89PNG\r\n\x1a\nstub"

    async def preprocess(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> PreparedSourceDocument:
        return PreparedSourceDocument(
            filename="label.png",
            content_type="image/png",
            file_bytes=self.rendered_png_bytes,
            preprocessed=True,
            preprocessor_name=self.provider_name,
        )


class FailingSourceDocumentPreprocessor:
    async def preprocess(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> PreparedSourceDocument:
        raise SourceDocumentPreprocessError("svg boom")


class StubStructuredDocumentParser:
    def __init__(self) -> None:
        self.calls = 0

    async def parse(self, *, filename: str, content_type: str | None, file_bytes: bytes):
        self.calls += 1
        models = __import__("backlabel_verify_service.application.models", fromlist=["BlockCoordinateSpace", "BlockImageRef", "BlockSource", "DocumentBlock", "ParsedDocument", "ParsedPage", "BlockConfidence"])
        return models.ParsedDocument(
            filename=filename,
            content_type=content_type or "application/pdf",
            parser_name="mineru-cli",
            pages=[
                models.ParsedPage(
                    page_number=1,
                    width=640,
                    height=480,
                    image_ref=models.BlockImageRef(
                        page_number=1,
                        image_bytes=b"page-image",
                        mime_type="image/png",
                        width=640,
                        height=480,
                    ),
                )
            ],
            blocks=[
                models.DocumentBlock(
                    block_id="block_ingredients",
                    page_number=1,
                    bounding_box=BoundingBox(left=120, top=220, width=160, height=40),
                    block_type="text",
                    text="饮用水，白砂唐",
                    reading_order=1,
                    source=models.BlockSource.MINERU,
                    coordinate_space=models.BlockCoordinateSpace.PIXEL,
                    confidence=models.BlockConfidence(text=0.2),
                )
            ],
            raw_summary={"blockCount": 1, "pageCount": 1},
        )


class StubCropper:
    async def crop(self, *, page_image, block):
        models = __import__("backlabel_verify_service.application.models", fromlist=["CroppedBlockImage"])
        return models.CroppedBlockImage(
            block_id=block.block_id,
            page_number=page_image.page_number,
            image_bytes=b"cropped-image",
            mime_type="image/png",
            offset_x=block.bounding_box.left,
            offset_y=block.bounding_box.top,
            scale=1.0,
            original_width=block.bounding_box.width,
            original_height=block.bounding_box.height,
        )


class StubFallbackOcrProvider:
    provider_name = "stub-paddleocr"
    model_profile = "ppocrv5-server"

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="饮用水，白砂糖",
                    confidence=0.99,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=0, top=0, width=90, height=20),
                    polygon=((0, 0), (90, 0), (90, 20), (0, 20)),
                )
            ],
            artifact_json='{"rec_texts":["饮用水，白砂糖"],"rec_scores":[0.99]}',
            summary={"lineCount": 1, "avgConfidence": 0.99},
        )


class StubOcrRunner:
    profile = PipelineProfile.OCR_ONLY
    providers = ["stub-rasterizer", "stub-roi", "stub-ocr"]
    run_counter = 0
    last_context: PipelineContext | None = None

    async def run(self, context: PipelineContext) -> PipelineRunResult:
        type(self).run_counter += 1
        type(self).last_context = context
        extraction_items = [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂糖",
                confidence=0.99,
                provider_name="stub-ocr",
                pipeline_profile=PipelineProfile.OCR_ONLY,
                source_stage="extract",
                ocr_raw_text="饮用水，白砂糖",
            )
        ]
        return PipelineRunResult(
            extraction_items=extraction_items,
            stage_artifacts=[
                StageArtifact(
                    stage_name="rasterize",
                    provider_name="stub-rasterizer",
                    content_type="application/json",
                    content='{"mode":"bitmap"}',
                    always_include=False,
                ),
                StageArtifact(
                    stage_name="roi_detect",
                    provider_name="stub-roi",
                    content_type="application/json",
                    content='{"region":"right-panel"}',
                    always_include=False,
                ),
                StageArtifact(
                    stage_name="canonical_extraction",
                    provider_name="stub-ocr",
                    content_type="application/json",
                    content='{"fieldCount":1}',
                    always_include=True,
                ),
            ],
            stage_metrics=[
                StageMetric(stage_name="rasterize", provider_name="stub-rasterizer", status="succeeded", duration_ms=0.2),
                StageMetric(stage_name="roi_detect", provider_name="stub-roi", status="succeeded", duration_ms=0.3),
                StageMetric(stage_name="extract", provider_name="stub-ocr", status="succeeded", duration_ms=1.0),
            ],
            provider_events=[],
        )


class StubTimeoutRunner:
    profile = PipelineProfile.VLM_ONLY
    providers = ["stub-vlm"]

    async def run(self, context: object) -> PipelineRunResult:
        raise TimeoutError("mock timeout")


async def test_submit_queues_task_and_persists_source_file_reference() -> None:
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    job_dispatcher = StubJobDispatcher()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        source_document_preprocessor=PassthroughSourceDocumentPreprocessor(),
        pipeline_registry=PipelineRegistry(runners=[StubOcrRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=job_dispatcher,
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )

    assert task.status == TaskStatus.QUEUED
    assert task.source_file_ref is not None
    assert len(artifact_content_store.contents) == 1
    assert task.content_type == "image/png"
    assert job_dispatcher.task_ids == [task.task_id]
    assert [event["name"] for event in telemetry_recorder.events] == ["task_submitted", "task_queued"]


async def test_verify_use_case_runs_once_and_persists_minimum_artifacts() -> None:
    StubOcrRunner.run_counter = 0
    StubOcrRunner.last_context = None
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        source_document_preprocessor=PassthroughSourceDocumentPreprocessor(),
        pipeline_registry=PipelineRegistry(runners=[StubOcrRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=False,
    )
    await use_case.run(task.task_id)
    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.report is not None
    assert saved_task.started_at is not None
    assert saved_task.finished_at is not None
    assert saved_task.status == TaskStatus.SUCCEEDED
    assert StubOcrRunner.run_counter == 1
    assert StubOcrRunner.last_context is not None
    assert StubOcrRunner.last_context.filename == "label.png"
    assert StubOcrRunner.last_context.file_bytes == b"fake-image"
    assert [event["name"] for event in telemetry_recorder.events] == [
        "task_submitted",
        "task_queued",
        "task_started",
        "task_finished",
    ]
    assert Counter(artifact.stage_name for artifact in saved_task.artifacts) == Counter(
        ["source_file", "canonical_extraction", "verification_report"]
    )
    assert len(artifact_content_store.contents) == 3


async def test_provider_timeout_marks_task_failed_with_structured_error() -> None:
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        source_document_preprocessor=PassthroughSourceDocumentPreprocessor(),
        pipeline_registry=PipelineRegistry(runners=[StubTimeoutRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.VLM_ONLY,
        template_id=None,
        debug=True,
    )

    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.status == TaskStatus.FAILED
    assert saved_task.error is not None
    assert saved_task.error.code == "PROVIDER_TIMEOUT"
    assert saved_task.error.retryable is True


async def test_svg_submit_and_run_preprocesses_source_before_pipeline() -> None:
    StubOcrRunner.run_counter = 0
    StubOcrRunner.last_context = None
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        source_document_preprocessor=SvgToPngSourceDocumentPreprocessor(),
        pipeline_registry=PipelineRegistry(runners=[StubOcrRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.svg",
        file_bytes=b"<svg />",
        content_type="image/svg+xml",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )

    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.status == TaskStatus.SUCCEEDED
    assert StubOcrRunner.last_context is not None
    assert StubOcrRunner.last_context.filename == "label.png"
    assert StubOcrRunner.last_context.file_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert Counter(artifact.stage_name for artifact in saved_task.artifacts) == Counter(
        ["source_file", "svg_to_png", "rasterize", "roi_detect", "canonical_extraction", "verification_report"]
    )
    assert saved_task.artifacts[0].content_type == "image/svg+xml"
    assert any(artifact.stage_name == "svg_to_png" and artifact.content_type == "image/png" for artifact in saved_task.artifacts)
    assert [event["name"] for event in telemetry_recorder.events] == [
        "task_submitted",
        "task_queued",
        "task_started",
        "source_document_preprocessed",
        "task_finished",
    ]


async def test_preprocess_failure_marks_task_failed_with_structured_error() -> None:
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        source_document_preprocessor=FailingSourceDocumentPreprocessor(),
        pipeline_registry=PipelineRegistry(runners=[StubOcrRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.svg",
        file_bytes=b"<svg />",
        content_type="image/svg+xml",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )

    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.status == TaskStatus.FAILED
    assert saved_task.error is not None
    assert saved_task.error.code == "SOURCE_FILE_PREPROCESS_FAILED"
    assert saved_task.error.retryable is False


async def test_pdf_submit_and_run_persists_document_parse_and_block_artifacts() -> None:
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    structured_parser = StubStructuredDocumentParser()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        source_document_preprocessor=PassthroughSourceDocumentPreprocessor(),
        structured_document_parser=structured_parser,
        pipeline_registry=PipelineRegistry(
            runners=[
                PaddleOcrOnlyRunner(
                    ocr_provider=StubFallbackOcrProvider(),
                    block_cropper=StubCropper(),
                )
            ]
        ),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.pdf",
        file_bytes=b"%PDF-1.7 fake",
        content_type="application/pdf",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )

    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.status == TaskStatus.SUCCEEDED
    assert structured_parser.calls == 1
    assert Counter(artifact.stage_name for artifact in saved_task.artifacts) == Counter(
        ["source_file", "document_parse", "block_plan", "block_crop", "extract", "canonical_extraction", "verification_report"]
    )

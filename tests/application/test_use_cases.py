from collections import Counter
from datetime import datetime

from backlabel_verify_service.application.models import TaskStatus, VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineRegistry, PipelineRunResult, StageArtifact, StageMetric
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
    CanonicalExtractionItem,
    ComparisonRule,
    ExpectedField,
    PipelineProfile,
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


class StubOcrRunner:
    profile = PipelineProfile.OCR_ONLY
    providers = ["stub-rasterizer", "stub-roi", "stub-ocr"]
    run_counter = 0

    async def run(self, context: object) -> PipelineRunResult:
        type(self).run_counter += 1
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
        pipeline_registry=PipelineRegistry(runners=[StubOcrRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=job_dispatcher,
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )

    assert task.status == TaskStatus.QUEUED
    assert task.source_file_ref is not None
    assert len(artifact_content_store.contents) == 1
    assert job_dispatcher.task_ids == [task.task_id]
    assert [event["name"] for event in telemetry_recorder.events] == ["task_submitted", "task_queued"]


async def test_verify_use_case_runs_once_and_persists_minimum_artifacts() -> None:
    StubOcrRunner.run_counter = 0
    task_repository = StubTaskRepository()
    artifact_index_repository = StubArtifactIndexRepository()
    artifact_content_store = StubArtifactContentStore()
    telemetry_recorder = InMemoryTelemetryRecorder()
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=StubExpectedFieldProvider(),
        pipeline_registry=PipelineRegistry(runners=[StubOcrRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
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
        pipeline_registry=PipelineRegistry(runners=[StubTimeoutRunner()]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=StubJobDispatcher(),
        telemetry_recorder=telemetry_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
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

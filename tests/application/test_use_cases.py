from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineContext, PipelineRegistry
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.domain.models import ArtifactReference, ArtifactStoragePointer, CanonicalExtractionItem, ExpectedField, PipelineProfile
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


class StubExpectedFieldProvider:
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        return [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")]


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


class StubOcrRunner:
    profile = PipelineProfile.OCR_ONLY
    providers = ["stub-rasterizer", "stub-roi", "stub-ocr"]

    async def run(self, context: PipelineContext) -> list[CanonicalExtractionItem]:
        items = [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂糖",
                confidence=0.99,
                provider_name="stub-ocr",
                pipeline_profile=context.pipeline_profile,
                source_stage="ocr_extraction",
            )
        ]
        context.record_provider_stage(
            provider_name="stub-ocr",
            stage_name="ocr_extraction",
            duration_ms=1.0,
        )
        return items


async def test_verify_use_case_uses_ports_in_order() -> None:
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

    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.report is not None
    assert [event["name"] for event in telemetry_recorder.events] == ["task_submitted", "task_started", "task_finished"]
    assert len(saved_task.artifacts) == 5
    assert len(artifact_content_store.contents) == 5
    assert telemetry_recorder.provider_stage_metrics[0]["provider_name"] == "mock-rasterizer"
    assert telemetry_recorder.provider_stage_metrics[-1]["provider_name"] == "stub-ocr"

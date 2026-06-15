from __future__ import annotations

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineRegistry
from backlabel_verify_service.application.ports import OcrProvider, TextPostProcessor
from backlabel_verify_service.application.repository import InMemoryTaskRepository
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.data.artifact_store import InMemoryArtifactContentStore, InMemoryArtifactIndexRepository
from backlabel_verify_service.data.expected_field_provider import MockExpectedFieldProvider
from backlabel_verify_service.data.job_dispatcher import InMemoryJobDispatcher
from backlabel_verify_service.data.paddle_ocr_provider import PaddleOcrProvider
from backlabel_verify_service.data.pipeline_runners import MockVlmOnlyRunner, PaddleOcrOnlyRunner, PaddleOcrThenLlmRunner
from backlabel_verify_service.data.text_post_processors import MockTextPostProcessor
from backlabel_verify_service.domain.models import ArtifactReference, PipelineProfile
from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


class VerificationApplicationService:
    # 兼容现有入口，内部只保留薄封装。
    def __init__(self, use_case: VerifyDocumentUseCase) -> None:
        self._use_case = use_case

    @classmethod
    def build_default(
        cls,
        *,
        ocr_provider: OcrProvider | None = None,
        text_post_processor: TextPostProcessor | None = None,
    ) -> "VerificationApplicationService":
        repository = InMemoryTaskRepository()
        artifact_index_repository = InMemoryArtifactIndexRepository()
        artifact_content_store = InMemoryArtifactContentStore()
        job_dispatcher = InMemoryJobDispatcher()
        telemetry_recorder = InMemoryTelemetryRecorder()
        resolved_ocr_provider = ocr_provider or PaddleOcrProvider()
        resolved_text_post_processor = text_post_processor or MockTextPostProcessor()
        use_case = VerifyDocumentUseCase(
            task_repository=repository,
            expected_field_provider=MockExpectedFieldProvider(),
            pipeline_registry=PipelineRegistry(
                runners=[
                    PaddleOcrOnlyRunner(ocr_provider=resolved_ocr_provider),
                    MockVlmOnlyRunner(),
                    PaddleOcrThenLlmRunner(
                        ocr_provider=resolved_ocr_provider,
                        text_post_processor=resolved_text_post_processor,
                    ),
                ]
            ),
            artifact_index_repository=artifact_index_repository,
            artifact_content_store=artifact_content_store,
            job_dispatcher=job_dispatcher,
            telemetry_recorder=telemetry_recorder,
        )
        job_dispatcher.bind_handler(use_case.run)
        return cls(use_case=use_case)

    async def submit_task(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_id: str,
        pipeline_profile: PipelineProfile,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        return await self._use_case.submit(
            filename=filename,
            file_bytes=file_bytes,
            document_id=document_id,
            pipeline_profile=pipeline_profile,
            template_id=template_id,
            debug=debug,
        )

    async def run_task(self, task_id: str) -> None:
        await self._use_case.run(task_id)

    async def get_task(self, task_id: str) -> VerificationTask | None:
        return await self._use_case.get_task(task_id)

    async def list_artifacts(self, task_id: str) -> list[ArtifactReference]:
        return await self._use_case.list_artifacts(task_id)

    def list_pipeline_capabilities(self) -> list[dict[str, object]]:
        return self._use_case.list_pipeline_capabilities()

    def render_metrics(self) -> str:
        return self._use_case.telemetry_recorder.render_metrics()

    async def run_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_id: str,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> list[VerificationTask]:
        return await self._use_case.run_benchmark(
            filename=filename,
            file_bytes=file_bytes,
            document_id=document_id,
            pipeline_profiles=pipeline_profiles,
            debug=debug,
        )

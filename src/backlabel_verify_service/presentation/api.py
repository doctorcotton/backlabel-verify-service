from __future__ import annotations

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import PipelineProfile


def create_api_router(service: VerificationApplicationService) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/pipelines")
    async def list_pipelines() -> dict[str, object]:
        return {"items": service.list_pipeline_capabilities()}

    @router.post("/verify", status_code=202)
    async def submit_verify_task(
        file: UploadFile = File(...),
        documentId: str = Form(...),
        pipelineProfile: PipelineProfile = Form(...),
        templateId: str | None = Form(default=None),
        debug: bool = Form(default=False),
    ) -> dict[str, str]:
        task = await service.submit_task(
            filename=file.filename or "uploaded-file",
            file_bytes=await file.read(),
            document_id=documentId,
            pipeline_profile=pipelineProfile,
            template_id=templateId,
            debug=debug,
        )
        await service.launch_task(task.task_id)
        return {"taskId": task.task_id, "traceId": task.trace_id}

    @router.get("/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, object]:
        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return serialize_task(task)

    @router.get("/tasks/{task_id}/artifacts")
    async def get_artifacts(task_id: str) -> dict[str, object]:
        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        artifacts = await service.list_artifacts(task_id)
        return {
            "items": [
                {
                    "artifactId": artifact.artifact_id,
                    "stageName": artifact.stage_name,
                    "providerName": artifact.provider_name,
                    "contentType": artifact.content_type,
                    "content": artifact.content,
                }
                for artifact in artifacts
            ]
        }

    @router.post("/benchmarks/verify")
    async def benchmark_verify(
        file: UploadFile = File(...),
        documentId: str = Form(...),
        pipelineProfiles: list[PipelineProfile] = Form(...),
        debug: bool = Form(default=False),
    ) -> dict[str, object]:
        tasks = await service.run_benchmark(
            filename=file.filename or "uploaded-file",
            file_bytes=await file.read(),
            document_id=documentId,
            pipeline_profiles=pipelineProfiles,
            debug=debug,
        )
        return {"items": [serialize_task(task) for task in tasks]}

    return router


def create_app(service: VerificationApplicationService | None = None) -> FastAPI:
    resolved_service = service or VerificationApplicationService.build_default()
    app = FastAPI(title="Backlabel Verify Service")
    app.include_router(create_api_router(resolved_service))
    return app


def serialize_task(task: VerificationTask) -> dict[str, object]:
    payload: dict[str, object] = {
        "taskId": task.task_id,
        "traceId": task.trace_id,
        "documentId": task.document_id,
        "pipelineProfile": task.pipeline_profile.value,
        "status": task.status.value,
        "errorMessage": task.error_message,
    }
    if task.report is not None:
        payload["report"] = {
            "status": task.report.status.value,
            "pipelineProfile": task.report.pipeline_profile.value,
            "summary": {
                "checkedFieldCount": task.report.summary.checked_field_count,
                "passCount": task.report.summary.pass_count,
                "failCount": task.report.summary.fail_count,
                "reviewCount": task.report.summary.review_count,
            },
            "items": [
                {
                    "fieldKey": item.field_key,
                    "expectedText": item.expected_text,
                    "actualText": item.actual_text,
                    "status": item.status.value,
                    "ocrRawText": item.ocr_raw_text,
                    "llmCorrectedText": item.llm_corrected_text,
                    "diffs": item.diffs,
                }
                for item in task.report.items
            ],
        }
    return payload

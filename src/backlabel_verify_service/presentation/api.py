from __future__ import annotations

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import PipelineProfile
from backlabel_verify_service.presentation.schemas import (
    ArtifactReferencePayload,
    TaskPayload,
    VerificationErrorPayload,
    VerificationEvidencePayload,
)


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
    ) -> JSONResponse:
        task = await service.submit_task(
            filename=file.filename or "uploaded-file",
            file_bytes=await file.read(),
            content_type=file.content_type,
            document_id=documentId,
            pipeline_profile=pipelineProfile,
            template_id=templateId,
            debug=debug,
        )
        return JSONResponse(
            status_code=202,
            content={"taskId": task.task_id, "traceId": task.trace_id},
            headers={"X-Trace-Id": task.trace_id},
        )

    @router.get("/tasks/{task_id}")
    async def get_task(task_id: str, response: Response) -> dict[str, object]:
        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        response.headers["X-Trace-Id"] = task.trace_id
        return serialize_task(task)

    @router.get("/tasks/{task_id}/artifacts")
    async def get_artifacts(task_id: str, response: Response) -> dict[str, object]:
        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        response.headers["X-Trace-Id"] = task.trace_id
        artifacts = await service.list_artifacts(task_id)
        return {
            "items": [
                {
                    "artifactId": artifact.artifact_id,
                    "stageName": artifact.stage_name,
                    "providerName": artifact.provider_name,
                    "contentType": artifact.content_type,
                    "storageUri": artifact.storage_uri,
                    "summary": artifact.summary,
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
            content_type=file.content_type,
            document_id=documentId,
            pipeline_profiles=pipelineProfiles,
            debug=debug,
        )
        return {"items": [serialize_task(task) for task in tasks]}

    return router


def create_app(service: VerificationApplicationService | None = None) -> FastAPI:
    resolved_service = service or VerificationApplicationService.build_default()
    app = FastAPI(title="Backlabel Verify Service")

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(resolved_service.render_metrics())

    app.include_router(create_api_router(resolved_service))
    return app


def serialize_task(task: VerificationTask) -> dict[str, object]:
    payload = TaskPayload(
        taskId=task.task_id,
        traceId=task.trace_id,
        documentId=task.document_id,
        pipelineProfile=task.pipeline_profile.value,
        status=task.status.value,
        createdAt=task.created_at.isoformat(),
        startedAt=task.started_at.isoformat() if task.started_at is not None else None,
        finishedAt=task.finished_at.isoformat() if task.finished_at is not None else None,
        error=(
            VerificationErrorPayload(
                code=task.error.code,
                message=task.error.message,
                retryable=task.error.retryable,
            )
            if task.error is not None
            else None
        ),
    ).model_dump()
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
                    "matchedRule": item.matched_rule,
                    "decisionReason": item.decision_reason,
                    "ocrRawText": item.ocr_raw_text,
                    "llmCorrectedText": item.llm_corrected_text,
                    "diffs": item.diffs,
                    "evidence": (
                        VerificationEvidencePayload(
                            providerName=item.evidence.provider_name,
                            confidence=item.evidence.confidence,
                            pipelineProfile=item.evidence.pipeline_profile.value,
                            sourceStage=item.evidence.source_stage,
                            boundingBox=(
                                {
                                    "left": item.evidence.bounding_box.left,
                                    "top": item.evidence.bounding_box.top,
                                    "width": item.evidence.bounding_box.width,
                                    "height": item.evidence.bounding_box.height,
                                }
                                if item.evidence is not None and item.evidence.bounding_box is not None
                                else None
                            ),
                        ).model_dump()
                        if item.evidence is not None
                        else None
                    ),
                }
                for item in task.report.items
            ],
            "artifacts": [
                ArtifactReferencePayload(
                    artifactId=artifact.artifact_id,
                    stageName=artifact.stage_name,
                    providerName=artifact.provider_name,
                    contentType=artifact.content_type,
                    storageUri=artifact.storage_uri,
                    summary=artifact.summary,
                ).model_dump()
                for artifact in task.report.artifacts
            ],
        }
    return payload

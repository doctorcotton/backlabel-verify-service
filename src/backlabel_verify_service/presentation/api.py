from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.pipeline_registry import (
    PipelineNotSupportedError,
)
from backlabel_verify_service.application.ports import JobQueueSaturatedError
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.application.task_workflow.errors import (
    ExpectedFieldsNotFoundError,
)
from backlabel_verify_service.bootstrap.distributed_runtime import (
    DistributedRuntimeResources,
    build_distributed_runtime,
)
from backlabel_verify_service.bootstrap.service_builder import build_default_service
from backlabel_verify_service.data.agent_env_config import (
    backlabel_layout_evidence_max_bytes,
    backlabel_max_upload_bytes,
)
from backlabel_verify_service.data.pi_runtime_settings import (
    load_pi_runtime_settings,
    ping_pi_socket,
)
from backlabel_verify_service.data.runtime_settings import load_runtime_settings
from backlabel_verify_service.domain.models import (
    ComparisonRule,
    ExpectedFieldInput,
    PipelineProfile,
)
from backlabel_verify_service.observability.json_logging import configure_json_logging
from backlabel_verify_service.presentation.report import (
    build_structured_report,
    render_task_report_html,
)
from backlabel_verify_service.presentation.schemas import (
    ArtifactReferencePayload,
    TaskPayload,
    VerificationErrorPayload,
    VerificationEvidencePayload,
)


class _ServiceHolder:
    def __init__(self, service: VerificationApplicationService | None = None) -> None:
        self.service = service

    def __getattr__(self, name: str) -> Any:
        if self.service is None:
            raise RuntimeError("应用服务尚未完成启动")
        return getattr(self.service, name)


def create_api_router(service: VerificationApplicationService | _ServiceHolder) -> APIRouter:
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
        del file, documentId, pipelineProfile, templateId, debug
        _raise_formal_verification_only("旧 verify 入口")

    @router.get("/tasks/{task_id}")
    async def get_task(task_id: str, response: Response) -> dict[str, object]:
        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        response.headers["X-Trace-Id"] = task.trace_id
        return serialize_task(task)

    @router.get("/tasks/{task_id}/report")
    async def get_task_report(task_id: str, response: Response) -> dict[str, object]:
        """返回稳定的报告合同，供前端或离线导出器复用。"""

        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        response.headers["X-Trace-Id"] = task.trace_id
        payload = serialize_task(task)
        payload["artifacts"] = _serialize_artifacts(task.artifacts)
        return build_structured_report(payload)

    @router.get("/tasks/{task_id}/report.html", response_class=HTMLResponse)
    async def get_task_report_html(task_id: str, response: Response) -> HTMLResponse:
        """返回单文件 HTML；页面只展示执行结果，不会再次调用模型 API。"""

        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        response.headers["X-Trace-Id"] = task.trace_id
        payload = serialize_task(task)
        payload["artifacts"] = _serialize_artifacts(task.artifacts)
        report_html = render_task_report_html(payload, artifacts=payload["artifacts"])
        return HTMLResponse(
            content=report_html,
            headers={"X-Trace-Id": task.trace_id, "Cache-Control": "no-store"},
        )

    @router.get("/tasks/{task_id}/artifacts")
    async def get_artifacts(task_id: str, response: Response) -> dict[str, object]:
        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        response.headers["X-Trace-Id"] = task.trace_id
        artifacts = await service.list_artifacts(task_id)
        return {"items": _serialize_artifacts(artifacts)}

    @router.get("/tasks/{task_id}/artifacts/{artifact_id}/content")
    async def get_artifact_content(task_id: str, artifact_id: str) -> Response:
        """提供同任务内 artifact 的只读内容，供报告画布加载原图与布局合同。"""

        task = await service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        result = await service.get_artifact_content(task_id, artifact_id)
        if result is None:
            raise HTTPException(status_code=404, detail="任务产物不存在")
        artifact, content = result
        return Response(
            content=content,
            media_type=artifact.content_type,
            headers={
                "X-Trace-Id": task.trace_id,
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/benchmarks/verify")
    async def benchmark_verify(
        file: UploadFile = File(...),
        documentId: str = Form(...),
        templateId: str | None = Form(default=None),
        pipelineProfiles: list[PipelineProfile] = Form(...),
        debug: bool = Form(default=False),
    ) -> dict[str, object]:
        _ensure_formal_verification_upload_supported(filename=file.filename or "uploaded-file", content_type=file.content_type)
        try:
            benchmark_result = await service.run_verification_benchmark(
                filename=file.filename or "uploaded-file",
                file_bytes=await _read_upload_limited(file, max_bytes=backlabel_max_upload_bytes()),
                content_type=file.content_type,
                document_id=documentId,
                template_id=templateId,
                pipeline_profiles=pipelineProfiles,
                debug=debug,
            )
        except PipelineNotSupportedError as error:
            raise HTTPException(status_code=400, detail=f"benchmark 暂不支持 pipelineProfile={error}") from error
        except ExpectedFieldsNotFoundError as error:
            raise HTTPException(status_code=404, detail=f"未找到 documentId={documentId} 对应的期望字段") from error
        return _serialize_benchmark_result(benchmark_result)

    @router.post("/transcriptions", status_code=202)
    async def submit_transcription_task(
        file: UploadFile = File(...),
        documentId: str | None = Form(default=None),
        templateId: str | None = Form(default=None),
        debug: bool = Form(default=False),
    ) -> JSONResponse:
        del file, documentId, templateId, debug
        _raise_formal_verification_only("旧转写入口")

    @router.post("/verifications", status_code=202)
    async def submit_verification_task(
        file: UploadFile = File(...),
        layoutEvidence: UploadFile | None = File(default=None),
        expectedFields: str | None = Form(default=None),
        expectedFullText: str | None = Form(default=None),
        documentId: str | None = Form(default=None),
        templateId: str | None = Form(default=None),
        debug: bool = Form(default=False),
    ) -> JSONResponse:
        del templateId
        _ensure_formal_verification_upload_supported(filename=file.filename or "uploaded-file", content_type=file.content_type)
        parsed_expected_fields = _parse_expected_fields(expectedFields) if expectedFields else []
        if not parsed_expected_fields and not (expectedFullText or "").strip():
            raise HTTPException(status_code=400, detail="expectedFields 和 expectedFullText 不能同时为空")
        task = await service.submit_verification_task(
            filename=file.filename or "uploaded-file",
            file_bytes=await _read_upload_limited(file, max_bytes=backlabel_max_upload_bytes()),
            content_type=file.content_type,
            expected_fields=parsed_expected_fields,
            expected_full_text=(expectedFullText or "").strip() or None,
            layout_evidence_bytes=await _read_layout_evidence(layoutEvidence),
            document_id=documentId,
            template_id=None,
            debug=debug,
        )
        return JSONResponse(
            status_code=202,
            content={"taskId": task.task_id, "traceId": task.trace_id},
            headers={"X-Trace-Id": task.trace_id},
        )

    @router.post("/agent-verifications", status_code=202)
    async def submit_agent_verification_task(
        file: UploadFile = File(...),
        expectedFields: str = Form(...),
        documentId: str | None = Form(default=None),
        debug: bool = Form(default=False),
    ) -> JSONResponse:
        _ensure_formal_verification_upload_supported(filename=file.filename or "uploaded-file", content_type=file.content_type)
        task = await service.submit_agent_block_verification_task(
            filename=file.filename or "uploaded-file",
            file_bytes=await _read_upload_limited(file, max_bytes=backlabel_max_upload_bytes()),
            content_type=file.content_type,
            expected_fields=_parse_expected_fields(
                expectedFields,
                default_comparison_rule=ComparisonRule.VERBATIM_MATCH,
            ),
            document_id=documentId,
            debug=debug,
        )
        return JSONResponse(
            status_code=202,
            content={"taskId": task.task_id, "traceId": task.trace_id},
            headers={"X-Trace-Id": task.trace_id},
        )

    @router.post("/consensus-transcriptions", status_code=202)
    async def submit_consensus_transcription_task(
        file: UploadFile = File(...),
        documentId: str | None = Form(default=None),
        templateId: str | None = Form(default=None),
        debug: bool = Form(default=False),
    ) -> JSONResponse:
        _ensure_consensus_upload_supported(filename=file.filename or "uploaded-file", content_type=file.content_type)
        task = await service.submit_consensus_transcription_task(
            filename=file.filename or "uploaded-file",
            file_bytes=await _read_upload_limited(file, max_bytes=backlabel_max_upload_bytes()),
            content_type=file.content_type,
            document_id=documentId,
            template_id=templateId,
            debug=debug,
        )
        return JSONResponse(
            status_code=202,
            content={"taskId": task.task_id, "traceId": task.trace_id},
            headers={"X-Trace-Id": task.trace_id},
        )

    return router


def create_app(service: VerificationApplicationService | None = None) -> FastAPI:
    holder = _ServiceHolder(service)
    runtime_settings = load_runtime_settings() if service is None else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resources: DistributedRuntimeResources | None = None
        configure_json_logging()
        if holder.service is None:
            if runtime_settings is not None and runtime_settings.distributed:
                resources = build_distributed_runtime(runtime_settings)
                holder.service = resources.service
            else:
                holder.service = build_default_service()
        app.state.runtime_resources = resources
        try:
            yield
        finally:
            if resources is not None:
                await resources.close()

    app = FastAPI(title="Backlabel Verify Service", lifespan=lifespan)

    @app.exception_handler(JobQueueSaturatedError)
    async def task_queue_saturated_handler(_request, _error) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": "任务队列已满，请稍后重试", "code": "task_queue_saturated"},
            headers={"Retry-After": "5"},
        )

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(holder.render_metrics())

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        resources = getattr(app.state, "runtime_resources", None)
        if resources is None:
            checks = {"runtime": "memory"}
            pi_settings = load_pi_runtime_settings()
            if pi_settings.may_select_pi:
                try:
                    await ping_pi_socket(pi_settings)
                except (OSError, TimeoutError):
                    checks["pi_sidecar"] = "failed"
                    return JSONResponse(
                        status_code=503,
                        content={"status": "unavailable", "checks": checks},
                    )
                checks["pi_sidecar"] = "ok"
            return JSONResponse({"status": "ok", "checks": checks})
        checks = await resources.readiness()
        ready_status = all(status == "ok" for status in checks.values())
        return JSONResponse(
            status_code=200 if ready_status else 503,
            content={"status": "ok" if ready_status else "unavailable", "checks": checks},
        )

    app.include_router(create_api_router(holder))
    return app


def serialize_task(task: VerificationTask) -> dict[str, object]:
    payload = TaskPayload(
        taskId=task.task_id,
        traceId=task.trace_id,
        taskKind=task.task_kind.value,
        documentId=task.document_id,
        pipelineProfile=task.pipeline_profile.value if task.pipeline_profile is not None else None,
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
        transcription=_serialize_transcription(task),
        verification=_serialize_verification(task),
        consensusTranscription=_serialize_consensus_transcription(task),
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
                    "recognizedText": item.recognized_text,
                    "ocrRawText": item.ocr_raw_text,
                    "llmCorrectedText": item.llm_corrected_text,
                    "diffs": item.diffs,
                    "mismatchLocation": _serialize_mismatch_location(item.mismatch_location),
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


def _serialize_artifacts(artifacts) -> list[dict[str, object]]:
    """统一 artifact 序列化，避免任务详情与报告页面出现两套字段。"""

    return [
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


def _serialize_benchmark_result(result) -> dict[str, object]:
    return {
        "documentId": result.document_id,
        "templateId": result.template_id,
        "pipelineResults": [
            {
                "pipelineProfile": item.pipeline_profile.value,
                **_serialize_verification_result_payload(item.verification_result),
            }
            for item in result.pipeline_results
        ],
        "fieldComparisons": [
            {
                "fieldKey": comparison.field_key,
                "expectedText": comparison.expected_text,
                "pipelines": [
                    {
                        "pipelineProfile": item.pipeline_profile.value,
                        "status": item.field_result.status.value,
                        "decisionReason": item.field_result.decision_reason,
                        "matchedRule": item.field_result.matched_rule,
                        "actualText": item.field_result.actual_text,
                        "recognizedText": item.field_result.recognized_text,
                    }
                    for item in comparison.pipeline_items
                ],
            }
            for comparison in result.field_comparisons
        ],
    }


def _serialize_verification_result_payload(verification_result) -> dict[str, object]:
    return {
        "status": verification_result.status.value,
        "summary": {
            "checkedFieldCount": verification_result.summary.checked_field_count,
            "passCount": verification_result.summary.pass_count,
            "failCount": verification_result.summary.fail_count,
            "reviewCount": verification_result.summary.review_count,
        },
        "items": [
            {
                "fieldKey": item.field_key,
                "expectedText": item.expected_text,
                "actualText": item.actual_text,
                "status": item.status.value,
                "matchedRule": item.matched_rule,
                "decisionReason": item.decision_reason,
                "recognizedText": item.recognized_text,
                "diffs": item.diffs,
            }
            for item in verification_result.items
        ],
    }


def _parse_expected_fields(
    payload: str,
    *,
    default_comparison_rule: ComparisonRule = ComparisonRule.EXACT_MATCH,
) -> list[ExpectedFieldInput]:
    try:
        raw_items = json.loads(payload)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=400, detail=f"expectedFields 不是合法 JSON: {error}") from error
    if not isinstance(raw_items, list):
        raise HTTPException(status_code=400, detail="expectedFields 必须是 JSON 数组")
    items: list[ExpectedFieldInput] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            raise HTTPException(status_code=400, detail="expectedFields 项必须是对象")
        try:
            comparison_rule = ComparisonRule(str(raw_item.get("comparisonRule") or default_comparison_rule.value))
            items.append(
                ExpectedFieldInput(
                    field_key=str(raw_item["fieldKey"]),
                    expected_text=str(raw_item["expectedText"]),
                    comparison_rule=comparison_rule,
                    required=bool(raw_item.get("required", True)),
                    review_confidence_threshold=float(raw_item.get("reviewConfidenceThreshold", 0.6)),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(status_code=400, detail=f"expectedFields 项格式非法: {error}") from error
    return items


def _ensure_consensus_upload_supported(*, filename: str, content_type: str | None) -> None:
    normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_content_type in {"image/png", "image/jpeg", "image/jpg"}:
        return
    lower_filename = filename.lower()
    if lower_filename.endswith(".png") or lower_filename.endswith(".jpg") or lower_filename.endswith(".jpeg"):
        return
    raise HTTPException(status_code=400, detail="共识转写当前仅支持 PNG/JPG 单页图片")


def _ensure_agent_verification_upload_supported(*, filename: str, content_type: str | None) -> None:
    normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_content_type in {"image/png", "image/jpeg", "image/jpg"}:
        return
    lower_filename = filename.lower()
    if lower_filename.endswith(".png") or lower_filename.endswith(".jpg") or lower_filename.endswith(".jpeg"):
        return
    raise HTTPException(status_code=400, detail="agent_vlm_only 当前仅支持 PNG/JPG 单页图片")


def _ensure_formal_verification_upload_supported(*, filename: str, content_type: str | None) -> None:
    normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_content_type in {"image/png", "image/jpeg", "image/jpg"}:
        return
    lower_filename = filename.lower()
    if lower_filename.endswith(".png") or lower_filename.endswith(".jpg") or lower_filename.endswith(".jpeg"):
        return
    raise HTTPException(status_code=400, detail="正式核对入口当前仅支持 Adobe 导出的 PNG/JPG 单页大图，SVG/PDF 请改走单独方案")


def _raise_formal_verification_only(endpoint_label: str) -> None:
    raise HTTPException(
        status_code=410,
        detail=f"{endpoint_label} 已下线，请改用 /api/v1/verifications",
    )


def _serialize_transcription(task: VerificationTask) -> dict[str, object] | None:
    if task.transcription is None:
        return None
    return {
        "fullText": task.transcription.full_text,
        "normalizedDocument": {
            "filename": task.transcription.normalized_document.filename,
            "contentType": task.transcription.normalized_document.content_type,
            "sourceFilename": task.transcription.normalized_document.source_filename,
            "sourceContentType": task.transcription.normalized_document.source_content_type,
        },
        "executedStages": [stage.value for stage in task.transcription.executed_stages],
        "blocks": [
            {
                "blockId": block.block_id,
                "pageNumber": block.page_number,
                "text": block.text,
                "providerName": block.provider_name,
                "confidence": block.confidence,
                "sourceStage": block.source_stage,
                "blockType": block.block_type,
                "boundingBox": {
                    "left": block.bounding_box.left,
                    "top": block.bounding_box.top,
                    "width": block.bounding_box.width,
                    "height": block.bounding_box.height,
                },
                "lines": [
                    {
                        "text": line.text,
                        "confidence": line.confidence,
                        "providerName": line.provider_name,
                        "sourceStage": line.source_stage,
                        "boundingBox": {
                            "left": line.bounding_box.left,
                            "top": line.bounding_box.top,
                            "width": line.bounding_box.width,
                            "height": line.bounding_box.height,
                        },
                    }
                    for line in block.lines
                ],
            }
            for block in task.transcription.blocks
        ],
    }


def _serialize_verification(task: VerificationTask) -> dict[str, object] | None:
    if task.verification is None:
        return None
    payload = {
        "status": task.verification.status.value,
        "summary": {
            "checkedFieldCount": task.verification.summary.checked_field_count,
            "passCount": task.verification.summary.pass_count,
            "failCount": task.verification.summary.fail_count,
            "reviewCount": task.verification.summary.review_count,
        },
        "items": [
            {
                "fieldKey": item.field_key,
                "expectedText": item.expected_text,
                "actualText": item.actual_text,
                "status": item.status.value,
                "matchedRule": item.matched_rule,
                "decisionReason": item.decision_reason,
                "recognizedText": item.recognized_text,
                "ocrRawText": item.ocr_raw_text,
                "llmCorrectedText": item.llm_corrected_text,
                "diffs": item.diffs,
                "mismatchLocation": _serialize_mismatch_location(item.mismatch_location),
                "evidence": (
                    {
                        "providerName": item.evidence.provider_name,
                        "confidence": item.evidence.confidence,
                        "sourceStage": item.evidence.source_stage,
                        "boundingBox": (
                            {
                                "left": item.evidence.bounding_box.left,
                                "top": item.evidence.bounding_box.top,
                                "width": item.evidence.bounding_box.width,
                                "height": item.evidence.bounding_box.height,
                            }
                            if item.evidence.bounding_box is not None
                            else None
                        ),
                    }
                    if item.evidence is not None
                    else None
                ),
            }
            for item in task.verification.items
        ],
    }
    if task.verification.full_document is not None:
        payload["fullDocument"] = {
            "expectedText": task.verification.full_document.expected_text,
            "actualText": task.verification.full_document.actual_text,
            "status": task.verification.full_document.status.value,
            "matchedRule": task.verification.full_document.matched_rule,
            "decisionReason": task.verification.full_document.decision_reason,
            "autoPassEligible": task.verification.full_document.auto_pass_eligible,
            "mismatchLocation": _serialize_mismatch_location(task.verification.full_document.mismatch_location),
            "overlaySummary": (
                {
                    "textBlockCount": task.verification.full_document.overlay_summary.text_block_count,
                    "suspiciousBlockCount": task.verification.full_document.overlay_summary.suspicious_block_count,
                    "suspiciousCharCount": task.verification.full_document.overlay_summary.suspicious_char_count,
                    "lowConfidenceBlockCount": task.verification.full_document.overlay_summary.low_confidence_block_count,
                }
                if task.verification.full_document.overlay_summary is not None
                else None
            ),
            "reviewItems": [
                {
                    "blockId": item.block_id,
                    "reason": item.reason,
                    "recognizedText": item.recognized_text,
                    "confidence": item.confidence,
                    "boundingBox": (
                        {
                            "left": item.bounding_box.left,
                            "top": item.bounding_box.top,
                            "width": item.bounding_box.width,
                            "height": item.bounding_box.height,
                        }
                        if item.bounding_box is not None
                        else None
                    ),
                }
                for item in task.verification.full_document.review_items
            ],
        }
    if task.verification.visual_evidence is not None:
        payload["visualEvidence"] = {
            "evidenceLevel": task.verification.visual_evidence.evidence_level.value,
            "evidenceSource": task.verification.visual_evidence.evidence_source,
            "verifierVersion": task.verification.visual_evidence.verifier_version,
            "visualProfileVersion": task.verification.visual_evidence.visual_profile_version,
            "referenceImageVerified": task.verification.visual_evidence.reference_image_verified,
            "dictionaryVersion": task.verification.visual_evidence.dictionary_version,
            "dictionaryDigest": task.verification.visual_evidence.dictionary_digest,
            "unknownGlyphCount": task.verification.visual_evidence.unknown_glyph_count,
            "ambiguousGlyphCount": task.verification.visual_evidence.ambiguous_glyph_count,
            "layoutEvidenceError": task.verification.visual_evidence.layout_evidence_error,
            "fields": [
                {
                    "fieldKey": item.field_key,
                    "status": item.status.value,
                    "evidenceLevel": item.evidence_level.value,
                    "decisionReason": item.decision_reason,
                    "boundingBox": _serialize_bounding_box(item.bounding_box),
                    "characters": [
                        {
                            "expectedChar": character.expected_char,
                            "observedChar": character.observed_char,
                            "charIndex": character.char_index,
                            "boundingBox": _serialize_bounding_box(character.bounding_box),
                            "candidates": character.candidates,
                            "outlineUnitId": character.outline_unit_id,
                            "fingerprint": character.fingerprint,
                            "status": character.status.value,
                            "decisionReason": character.decision_reason,
                        }
                        for character in item.characters
                    ],
                }
                for item in task.verification.visual_evidence.fields
            ],
        }
        payload["evidenceLevel"] = task.verification.visual_evidence.evidence_level.value
        payload["visualComparison"] = payload["visualEvidence"]
    payload["semanticComparison"] = {
        "fields": payload["items"],
        "fullDocument": payload.get("fullDocument"),
    }
    overlay = next((item for item in task.artifacts if item.stage_name == "verification_overlay_image"), None)
    if overlay is not None:
        payload["overlay"] = {
            "artifactId": overlay.artifact_id,
            "contentType": overlay.content_type,
            "storageUri": overlay.storage_uri,
        }
    return payload


async def _read_layout_evidence(upload: UploadFile | None) -> bytes | None:
    if upload is None:
        return None
    if upload.content_type not in {None, "application/json", "text/json"}:
        raise HTTPException(status_code=400, detail="layoutEvidence 必须是 JSON 文件")
    payload = await _read_upload_limited(upload, max_bytes=backlabel_layout_evidence_max_bytes())
    if not payload:
        raise HTTPException(status_code=400, detail="layoutEvidence 不能为空")
    return payload


async def _read_upload_limited(upload: UploadFile, *, max_bytes: int) -> bytes:
    """分块读取并在越界点立刻拒绝，避免无界 read() 放大内存。"""

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(min(1024 * 1024, max_bytes - total + 1))
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail=f"上传文件超过 {max_bytes} 字节限制")
        chunks.append(chunk)


def _serialize_bounding_box(bounding_box) -> dict[str, float] | None:
    if bounding_box is None:
        return None
    return {
        "left": bounding_box.left,
        "top": bounding_box.top,
        "width": bounding_box.width,
        "height": bounding_box.height,
    }


def _serialize_mismatch_location(mismatch_location) -> dict[str, object] | None:
    if mismatch_location is None:
        return None
    return {
        "boundingBox": (
            {
                "left": mismatch_location.bounding_box.left,
                "top": mismatch_location.bounding_box.top,
                "width": mismatch_location.bounding_box.width,
                "height": mismatch_location.bounding_box.height,
            }
            if mismatch_location.bounding_box is not None
            else None
        ),
        "diffSpans": mismatch_location.diff_spans,
    }


def _serialize_consensus_transcription(task: VerificationTask) -> dict[str, object] | None:
    if task.consensus_transcription is None:
        return None
    return {
        "summary": {
            "totalBlockCount": task.consensus_transcription.summary.total_block_count,
            "agreedBlockCount": task.consensus_transcription.summary.agreed_block_count,
            "reviewBlockCount": task.consensus_transcription.summary.review_block_count,
            "providerNames": task.consensus_transcription.summary.provider_names,
        },
        "fullText": task.consensus_transcription.full_text,
        "blocks": [
            {
                "blockId": block.block_id,
                "blockType": block.block_type,
                "bbox": {
                    "left": block.bounding_box.left,
                    "top": block.bounding_box.top,
                    "width": block.bounding_box.width,
                    "height": block.bounding_box.height,
                },
                "finalText": block.final_text,
                "consensusStatus": block.consensus_status.value,
                "recheckCount": block.recheck_count,
                "candidates": [
                    {
                        "providerName": candidate.provider_name,
                        "round": candidate.round_index,
                        "text": candidate.text,
                        "confidence": candidate.confidence,
                        "normalizedText": candidate.normalized_text,
                    }
                    for candidate in block.candidates
                ],
            }
            for block in task.consensus_transcription.blocks
        ],
        "reviewItems": [
            {
                "blockId": item.block_id,
                "reason": item.reason,
                "focusBbox": {
                    "left": item.focus_bounding_box.left,
                    "top": item.focus_bounding_box.top,
                    "width": item.focus_bounding_box.width,
                    "height": item.focus_bounding_box.height,
                },
                "providerDisagreements": item.provider_disagreements,
            }
            for item in task.consensus_transcription.review_items
        ],
    }

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from uuid import uuid4

from backlabel_verify_service.application.models import ArtifactRecord, TaskStatus, VerificationTask
from backlabel_verify_service.application.repository import InMemoryTaskRepository
from backlabel_verify_service.domain.models import CanonicalExtractionItem, ExpectedField, PipelineProfile
from backlabel_verify_service.domain.verification import compare_extractions


class VerificationApplicationService:
    def __init__(self, repository: InMemoryTaskRepository) -> None:
        self._repository = repository
        self._expected_fields = {
            "doc-pass": [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
            "doc-low-confidence": [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
        }

    @classmethod
    def build_default(cls) -> "VerificationApplicationService":
        return cls(repository=InMemoryTaskRepository())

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
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=pipeline_profile,
            filename=filename,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
        )
        await self._repository.save_task(task)
        await self._save_artifact(
            task_id=task.task_id,
            stage_name="source_file",
            provider_name="upload",
            content_type="application/octet-stream",
            content=f"{filename}:{len(file_bytes)}",
        )
        return task

    async def run_task(self, task_id: str) -> None:
        task = await self._repository.get_task(task_id)
        if task is None:
            return
        task.status = TaskStatus.RUNNING
        await self._repository.update_task(task)
        try:
            expected_fields = self._expected_fields[task.document_id]
            await self._save_artifact(task_id=task_id, stage_name="rasterized_image", provider_name="mock-rasterizer", content_type="application/json", content=json.dumps({"mode": "bitmap"}))
            await self._save_artifact(task_id=task_id, stage_name="backlabel_roi", provider_name="mock-roi", content_type="application/json", content=json.dumps({"region": "right-panel"}))
            extraction_items = self._build_extraction_items(task.document_id, task.pipeline_profile)
            await self._save_artifact(task_id=task_id, stage_name="canonical_extraction", provider_name=self._resolve_last_provider(task.pipeline_profile), content_type="application/json", content=json.dumps([self._serialize_extraction(item) for item in extraction_items], ensure_ascii=False))
            report = compare_extractions(
                expected_fields=expected_fields,
                extraction_items=extraction_items,
                pipeline_profile=task.pipeline_profile,
            )
            await self._save_artifact(task_id=task_id, stage_name="verification_report", provider_name="verification-kernel", content_type="application/json", content=json.dumps(self._serialize_report(report), ensure_ascii=False))
            task.report = report
            task.status = TaskStatus.SUCCEEDED
            await self._repository.update_task(task)
        except Exception as error:
            task.status = TaskStatus.FAILED
            task.error_message = str(error)
            await self._repository.update_task(task)

    async def launch_task(self, task_id: str) -> None:
        asyncio.create_task(self.run_task(task_id))

    async def get_task(self, task_id: str) -> VerificationTask | None:
        return await self._repository.get_task(task_id)

    async def list_artifacts(self, task_id: str) -> list[ArtifactRecord]:
        return await self._repository.list_artifacts(task_id)

    def list_pipeline_capabilities(self) -> list[dict[str, object]]:
        return [
            {"pipelineProfile": "ocr_only", "providers": ["mock-rasterizer", "mock-roi", "mock-ocr"]},
            {"pipelineProfile": "vlm_only", "providers": ["mock-rasterizer", "mock-roi", "mock-vlm"]},
            {"pipelineProfile": "ocr_then_llm", "providers": ["mock-rasterizer", "mock-roi", "mock-ocr", "mock-llm"]},
        ]

    async def run_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_id: str,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> list[VerificationTask]:
        results: list[VerificationTask] = []
        for pipeline_profile in pipeline_profiles:
            task = await self.submit_task(
                filename=filename,
                file_bytes=file_bytes,
                document_id=document_id,
                pipeline_profile=pipeline_profile,
                template_id=None,
                debug=debug,
            )
            await self.run_task(task.task_id)
            finished_task = await self.get_task(task.task_id)
            if finished_task is not None:
                results.append(finished_task)
        return results

    async def _save_artifact(
        self,
        *,
        task_id: str,
        stage_name: str,
        provider_name: str,
        content_type: str,
        content: str,
    ) -> None:
        artifact = ArtifactRecord(
            artifact_id=f"artifact_{uuid4().hex}",
            task_id=task_id,
            stage_name=stage_name,
            content_type=content_type,
            provider_name=provider_name,
            content=content,
        )
        await self._repository.save_artifact(task_id, artifact)

    def _build_extraction_items(
        self,
        document_id: str,
        pipeline_profile: PipelineProfile,
    ) -> list[CanonicalExtractionItem]:
        if pipeline_profile == PipelineProfile.OCR_THEN_LLM:
            return [
                CanonicalExtractionItem(
                    field_key="ingredients",
                    text="饮用水，白砂糖",
                    confidence=0.98,
                    provider_name="mock-llm",
                    pipeline_profile=pipeline_profile,
                    ocr_raw_text="饮用水，白砂唐",
                    llm_corrected_text="饮用水，白砂糖",
                )
            ]
        if pipeline_profile == PipelineProfile.VLM_ONLY:
            return [
                CanonicalExtractionItem(
                    field_key="ingredients",
                    text="饮用水，白砂唐",
                    confidence=0.42 if document_id == "doc-low-confidence" else 0.93,
                    provider_name="mock-vlm",
                    pipeline_profile=pipeline_profile,
                )
            ]
        return [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂唐" if document_id == "doc-low-confidence" else "饮用水，白砂糖",
                confidence=0.99,
                provider_name="mock-ocr",
                pipeline_profile=pipeline_profile,
            )
        ]

    def _resolve_last_provider(self, pipeline_profile: PipelineProfile) -> str:
        if pipeline_profile == PipelineProfile.VLM_ONLY:
            return "mock-vlm"
        if pipeline_profile == PipelineProfile.OCR_THEN_LLM:
            return "mock-llm"
        return "mock-ocr"

    def _serialize_extraction(self, item: CanonicalExtractionItem) -> dict[str, object]:
        return {
            "fieldKey": item.field_key,
            "text": item.text,
            "confidence": item.confidence,
            "providerName": item.provider_name,
            "pipelineProfile": item.pipeline_profile.value,
            "ocrRawText": item.ocr_raw_text,
            "llmCorrectedText": item.llm_corrected_text,
        }

    def _serialize_report(self, report: object) -> dict[str, object]:
        if not hasattr(report, "items"):
            return {}
        report = replace(report)
        return {
            "status": report.status.value,
            "pipelineProfile": report.pipeline_profile.value,
            "summary": {
                "checkedFieldCount": report.summary.checked_field_count,
                "passCount": report.summary.pass_count,
                "failCount": report.summary.fail_count,
                "reviewCount": report.summary.review_count,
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
                for item in report.items
            ],
        }

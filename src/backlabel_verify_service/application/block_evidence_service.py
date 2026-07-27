from __future__ import annotations

from backlabel_verify_service.application.models import (
    ChunkOcrMatrix,
    ProviderRegionOcrResult,
    SplitChunkArtifact,
    StageMetricRecord,
    VisionModelRequest,
)
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    PromptRegistry,
    TaskLogManager,
    VisionModelClient,
)
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutResponse,
    ProviderFanoutService,
)
from backlabel_verify_service.application.provider_ocr_policy import (
    parse_provider_ocr_output,
)
from backlabel_verify_service.domain.verification import normalize_text


class BlockEvidenceService:
    """块 OCR 证据的唯一实现，供旧 Runtime 与 Pi Runtime 共同复用。"""

    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        artifact_content_store: ArtifactContentStore,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
    ) -> None:
        self._prompt_registry = prompt_registry
        self._artifact_content_store = artifact_content_store
        self._providers = list(providers)
        self._provider_fanout_service = provider_fanout_service

    async def recognize(
        self,
        *,
        chunk: SplitChunkArtifact,
        strategy: str,
        task_log_manager: TaskLogManager | None,
    ) -> tuple[
        ChunkOcrMatrix,
        list[StageMetricRecord],
        list[str],
        dict[str, int],
    ]:
        if strategy not in {"primary", "cascade"}:
            raise ValueError("块 OCR strategy 只允许 primary 或 cascade")
        if chunk.ignore:
            if task_log_manager is not None:
                task_log_manager.record(
                    stage_name="block_region_ocr",
                    event_name="chunk_ocr_skipped",
                    status="skipped",
                    chunk_id=chunk.chunk_id,
                    payload={"reason": "ignored_chunk"},
                )
            return (
                ChunkOcrMatrix(chunk=chunk, provider_results=[]),
                [],
                [],
                {"prompt": 0, "completion": 0, "total": 0},
            )
        request = VisionModelRequest(
            system_prompt=self._prompt_registry.render("block_region_ocr"),
            user_prompt=(
                f"块 id：{chunk.chunk_id}\n"
                f"块类型：{chunk.chunk_type}\n"
                "请返回该块图里的最终文字。"
            ),
            image_bytes=await self._load_chunk_image_bytes(chunk),
            image_mime_type=chunk.image_mime_type,
            json_schema_name="block_region_ocr",
            json_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["text", "confidence", "rationale"],
                "additionalProperties": False,
            },
        )
        providers = (
            self._providers[:1] if strategy == "primary" else self._providers
        )
        responses, raw_metrics = await self._provider_fanout_service.execute(
            providers=providers,
            request=request,
            stage_name="block_region_ocr",
            block_id=chunk.chunk_id,
            execution_mode="cascade",
        )
        metrics = [
            StageMetricRecord(
                stage_name=item.stage_name,
                provider_name=item.provider_name,
                status=item.status,
                duration_ms=item.duration_ms,
                block_id=item.block_id,
                round_index=item.round_index,
            )
            for item in raw_metrics
        ]
        provider_results: list[ProviderRegionOcrResult] = []
        request_ids: list[str] = []
        token_usage = {"prompt": 0, "completion": 0, "total": 0}
        for response in responses:
            request_id = getattr(response, "request_id", None)
            if request_id:
                request_ids.append(request_id)
            prompt_tokens = getattr(response, "prompt_tokens", None) or 0
            completion_tokens = (
                getattr(response, "completion_tokens", None) or 0
            )
            token_usage["prompt"] += prompt_tokens
            token_usage["completion"] += completion_tokens
            token_usage["total"] += prompt_tokens + completion_tokens
            if response.error_message:
                provider_results.append(
                    self._error_result(
                        response=response,
                        rationale="provider_failed",
                        error_message=response.error_message,
                    )
                )
                continue
            try:
                payload = parse_provider_ocr_output(response.output_text or "")
            except Exception as error:
                provider_results.append(
                    self._error_result(
                        response=response,
                        rationale="provider_output_invalid",
                        error_message=str(error),
                    )
                )
                continue
            provider_results.append(
                ProviderRegionOcrResult(
                    provider_name=response.provider_name,
                    text=payload.text,
                    confidence=payload.confidence,
                    rationale=payload.rationale,
                    normalized_text=normalize_text(payload.text),
                    **self._provider_snapshot(response),
                )
            )
        if task_log_manager is not None:
            task_log_manager.record(
                stage_name="block_region_ocr",
                event_name="chunk_ocr_finished",
                status="succeeded",
                chunk_id=chunk.chunk_id,
                payload={
                    "providerCount": len(provider_results),
                    "providers": [
                        {
                            "providerName": item.provider_name,
                            "confidence": item.confidence,
                            "textLength": len(item.text),
                            "errorMessage": item.error_message,
                            "tier": item.provider_tier,
                            "circuitState": item.circuit_state,
                            "inflight": item.provider_inflight,
                            "waitTimeoutCount": (
                                item.provider_wait_timeout_count
                            ),
                            "waitMs": item.provider_wait_ms,
                        }
                        for item in provider_results
                    ],
                },
            )
        return (
            ChunkOcrMatrix(chunk=chunk, provider_results=provider_results),
            metrics,
            request_ids,
            token_usage,
        )

    async def load_chunk_image_bytes(self, chunk: SplitChunkArtifact) -> bytes:
        return await self._load_chunk_image_bytes(chunk)

    async def _load_chunk_image_bytes(self, chunk: SplitChunkArtifact) -> bytes:
        if chunk.image_bytes is not None:
            return chunk.image_bytes
        if chunk.storage_pointer is None:
            raise RuntimeError(f"chunk image missing for {chunk.chunk_id}")
        content = await self._artifact_content_store.get_bytes(
            chunk.storage_pointer.storage_key
        )
        if content is None:
            raise RuntimeError(
                f"chunk artifact content missing for {chunk.chunk_id}"
            )
        return content

    @staticmethod
    def _error_result(
        *,
        response: ProviderFanoutResponse,
        rationale: str,
        error_message: str,
    ) -> ProviderRegionOcrResult:
        return ProviderRegionOcrResult(
            provider_name=response.provider_name,
            text="",
            confidence=0.0,
            rationale=rationale,
            normalized_text="",
            error_message=error_message,
            **BlockEvidenceService._provider_snapshot(response),
        )

    @staticmethod
    def _provider_snapshot(
        response: ProviderFanoutResponse,
    ) -> dict[str, object]:
        return {
            "provider_tier": getattr(response, "provider_tier", "unknown"),
            "circuit_state": getattr(
                response,
                "circuit_state",
                "unavailable",
            ),
            "provider_inflight": getattr(response, "inflight", 0),
            "provider_wait_timeout_count": getattr(
                response,
                "wait_timeout_count",
                0,
            ),
            "provider_wait_ms": getattr(response, "wait_ms", 0.0),
        }

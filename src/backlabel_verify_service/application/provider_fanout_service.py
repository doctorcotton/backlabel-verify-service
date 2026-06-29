from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import perf_counter

from backlabel_verify_service.application.models import VisionModelRequest
from backlabel_verify_service.application.pipeline_registry import StageMetric
from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.observability.langsmith_tracing import bind_run_metadata, traceable_stage


@dataclass(slots=True, frozen=True)
class ProviderFanoutResponse:
    provider_name: str
    output_text: str | None
    error_message: str | None
    duration_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ProviderFanoutService:
    # 多 provider 并发只收口在这里，字段流和块流都复用同一套隔离与计时逻辑。
    @traceable_stage("provider_ocr_fanout", run_type="tool")
    async def execute(
        self,
        *,
        providers: list[VisionModelClient],
        request: VisionModelRequest,
        stage_name: str,
        block_id: str | None = None,
        round_index: int | None = None,
    ) -> tuple[list[ProviderFanoutResponse], list[StageMetric]]:
        bind_run_metadata(
            stage_name=stage_name,
            block_id=block_id,
            round_index=round_index,
            provider_names=[provider.provider_name for provider in providers],
        )
        results = await asyncio.gather(
            *[
                self._invoke_provider(
                    provider=provider,
                    request=request,
                    stage_name=stage_name,
                    block_id=block_id,
                    round_index=round_index,
                )
                for provider in providers
            ]
        )
        responses = [response for response, _ in results]
        metrics = [metric for _, metric in results]
        return responses, metrics

    async def _invoke_provider(
        self,
        *,
        provider: VisionModelClient,
        request: VisionModelRequest,
        stage_name: str,
        block_id: str | None,
        round_index: int | None,
    ) -> tuple[ProviderFanoutResponse, StageMetric]:
        started_at = perf_counter()
        try:
            response = await provider.generate_json(request)
        except Exception as error:
            duration_ms = (perf_counter() - started_at) * 1000
            return (
                ProviderFanoutResponse(
                    provider_name=provider.provider_name,
                    output_text=None,
                    error_message=str(error),
                    duration_ms=duration_ms,
                ),
                StageMetric(
                    stage_name=stage_name,
                    provider_name=provider.provider_name,
                    status="failed",
                    duration_ms=duration_ms,
                    block_id=block_id,
                    round_index=round_index,
                ),
            )
        duration_ms = (perf_counter() - started_at) * 1000
        return (
            ProviderFanoutResponse(
                provider_name=provider.provider_name,
                output_text=response.output_text,
                error_message=None,
                duration_ms=duration_ms,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
            ),
            StageMetric(
                stage_name=stage_name,
                provider_name=provider.provider_name,
                status="succeeded",
                duration_ms=duration_ms,
                block_id=block_id,
                round_index=round_index,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
            ),
        )

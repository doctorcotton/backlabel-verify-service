from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from time import perf_counter

from backlabel_verify_service.application.models import TokenLogprob, VisionModelRequest
from backlabel_verify_service.application.pipeline_registry import StageMetric
from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)


@dataclass(slots=True, frozen=True)
class ProviderFanoutResponse:
    provider_name: str
    output_text: str | None
    error_message: str | None
    duration_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    token_logprobs: list[TokenLogprob] = field(default_factory=list)
    supports_logprobs: bool = False
    request_id: str | None = None
    provider_tier: str = "unknown"
    circuit_state: str = "unavailable"
    inflight: int = 0
    wait_timeout_count: int = 0
    wait_ms: float = 0.0


class ProviderFanoutService:
    # 多 provider 并发只收口在这里，字段流和块流都复用同一套隔离与计时逻辑。
    def __init__(self, *, escalation_confidence_threshold: float = 0.95) -> None:
        self._escalation_confidence_threshold = escalation_confidence_threshold

    @traceable_stage("provider_ocr_fanout", run_type="tool")
    async def execute(
        self,
        *,
        providers: list[VisionModelClient],
        request: VisionModelRequest,
        stage_name: str,
        block_id: str | None = None,
        round_index: int | None = None,
        execution_mode: str = "cascade",
    ) -> tuple[list[ProviderFanoutResponse], list[StageMetric]]:
        bind_run_metadata(
            stage_name=stage_name,
            block_id=block_id,
            round_index=round_index,
            provider_names=[provider.provider_name for provider in providers],
        )
        if not providers:
            return [], []
        if execution_mode == "all":
            results = []
            for provider in providers:
                results.append(
                    await self._invoke_provider(
                        provider=provider,
                        request=request,
                        stage_name=stage_name,
                        block_id=block_id,
                        round_index=round_index,
                    )
                )
            return [response for response, _ in results], [metric for _, metric in results]
        if execution_mode != "cascade":
            raise ValueError(f"unsupported provider execution mode: {execution_mode}")
        ordered = sorted(
            enumerate(providers),
            key=lambda item: (int(getattr(item[1], "priority", item[0])), item[0]),
        )
        primaries = [provider for index, provider in ordered if getattr(provider, "tier", "primary" if index == 0 else "secondary") == "primary"]
        secondaries = [provider for index, provider in ordered if getattr(provider, "tier", "primary" if index == 0 else "secondary") == "secondary"]
        selected_primary = primaries[0] if primaries else ordered[0][1]
        results = [
            await self._invoke_provider(
                provider=selected_primary,
                request=request,
                stage_name=stage_name,
                block_id=block_id,
                round_index=round_index,
            )
        ]
        if self._needs_secondary(results[0][0]) and secondaries:
            results.append(
                await self._invoke_provider(
                    provider=secondaries[0],
                    request=request,
                    stage_name=stage_name,
                    block_id=block_id,
                    round_index=round_index,
                )
            )
        responses = [response for response, _ in results]
        metrics = [metric for _, metric in results]
        return responses, metrics

    def _needs_secondary(self, response: ProviderFanoutResponse) -> bool:
        if response.error_message is not None or not response.output_text or not response.output_text.strip():
            return True
        try:
            payload = json.loads(response.output_text)
        except json.JSONDecodeError:
            return True
        if not isinstance(payload, dict):
            return True
        if not isinstance(payload.get("text"), str) or not str(payload["text"]).strip():
            return True
        if payload.get("unresolvedAmbiguities") or payload.get("unresolved_ambiguities"):
            return True
        if response.supports_logprobs and self._has_low_margin_token(response.token_logprobs):
            return True
        confidence = payload.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            return True
        return float(confidence) < self._escalation_confidence_threshold

    def _has_low_margin_token(self, token_logprobs: list[TokenLogprob]) -> bool:
        for token in token_logprobs:
            probabilities = [
                math.exp(min(0.0, value))
                for value in [token.logprob, *[candidate.logprob for candidate in token.top_candidates]]
                if value is not None
            ]
            probabilities.sort(reverse=True)
            if len(probabilities) >= 2 and probabilities[0] - probabilities[1] < 0.2:
                return True
        return False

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
                    **self._provider_snapshot(provider),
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
                token_logprobs=response.token_logprobs,
                supports_logprobs=response.supports_logprobs,
                request_id=response.request_id,
                **self._provider_snapshot(provider),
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

    def _provider_snapshot(self, provider: VisionModelClient) -> dict[str, object]:
        return {
            "provider_tier": str(getattr(provider, "tier", "unknown")),
            "circuit_state": str(getattr(provider, "circuit_state", "unavailable")),
            "inflight": int(getattr(provider, "inflight", 0)),
            "wait_timeout_count": int(getattr(provider, "wait_timeout_count", 0)),
            "wait_ms": float(getattr(provider, "last_wait_ms", 0.0)),
        }

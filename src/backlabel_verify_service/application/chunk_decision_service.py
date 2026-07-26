from __future__ import annotations

from dataclasses import dataclass

from backlabel_verify_service.application.models import (
    ChunkDecisionOutcome,
    ChunkOcrMatrix,
    ProviderRegionOcrResult,
)
from backlabel_verify_service.application.ports import ChunkRefereeGateway
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)


@dataclass(slots=True, frozen=True)
class _RankedProviderResult:
    result: ProviderRegionOcrResult
    provider_count: int
    average_confidence: float


class ChunkDecisionService:
    def __init__(self, referee_gateway: ChunkRefereeGateway | None = None) -> None:
        self._referee_gateway = referee_gateway

    @traceable_stage("block_decide", run_type="chain")
    async def decide(
        self,
        *,
        matrix: ChunkOcrMatrix,
        trace_id: str,
    ) -> ChunkDecisionOutcome:
        bind_run_metadata(trace_id=trace_id, chunk_id=matrix.chunk.chunk_id, chunk_type=matrix.chunk.chunk_type)
        if matrix.chunk.ignore:
            return ChunkDecisionOutcome(
                chunk_id=matrix.chunk.chunk_id,
                chunk_type=matrix.chunk.chunk_type,
                recognized_text="",
                confidence=1.0,
                decision_reason="ignored_chunk",
                selected_provider_name=None,
                bounding_box=matrix.chunk.bounding_box,
                reading_order=matrix.chunk.reading_order,
                ignore=True,
                provider_results=matrix.provider_results,
            )

        ranked_result = self._rank_provider_results(matrix.provider_results)
        if ranked_result is None:
            return ChunkDecisionOutcome(
                chunk_id=matrix.chunk.chunk_id,
                chunk_type=matrix.chunk.chunk_type,
                recognized_text="",
                confidence=0.0,
                decision_reason="chunk_no_usable_provider_text",
                selected_provider_name=None,
                bounding_box=matrix.chunk.bounding_box,
                reading_order=matrix.chunk.reading_order,
                provider_results=matrix.provider_results,
            )

        if self._has_disagreement(matrix.provider_results) and self._referee_gateway is not None:
            referee_decision = await self._referee_gateway.decide(
                chunk=matrix.chunk,
                provider_results=matrix.provider_results,
                trace_id=trace_id,
            )
            return ChunkDecisionOutcome(
                chunk_id=matrix.chunk.chunk_id,
                chunk_type=matrix.chunk.chunk_type,
                recognized_text=referee_decision.final_text.strip(),
                confidence=referee_decision.confidence,
                decision_reason=f"referee:{referee_decision.rationale}",
                selected_provider_name=referee_decision.selected_provider_name,
                bounding_box=matrix.chunk.bounding_box,
                reading_order=matrix.chunk.reading_order,
                disagreeing_providers=referee_decision.disagreeing_providers,
                provider_results=matrix.provider_results,
            )

        return ChunkDecisionOutcome(
            chunk_id=matrix.chunk.chunk_id,
            chunk_type=matrix.chunk.chunk_type,
            recognized_text=ranked_result.result.text.strip(),
            confidence=ranked_result.result.confidence,
            decision_reason=f"provider_consensus_selected:{ranked_result.provider_count}:{ranked_result.result.confidence:.2f}",
            selected_provider_name=ranked_result.result.provider_name,
            bounding_box=matrix.chunk.bounding_box,
            reading_order=matrix.chunk.reading_order,
            provider_results=matrix.provider_results,
        )

    def _rank_provider_results(
        self,
        provider_results: list[ProviderRegionOcrResult],
    ) -> _RankedProviderResult | None:
        usable_results = [result for result in provider_results if result.error_message is None and result.text.strip()]
        if not usable_results:
            return None
        grouped: dict[str, list[ProviderRegionOcrResult]] = {}
        for result in usable_results:
            grouped.setdefault(result.text, []).append(result)
        best_group = max(
            grouped.values(),
            key=lambda items: (len(items), max(item.confidence for item in items), sum(item.confidence for item in items)),
        )
        best_result = max(best_group, key=lambda item: item.confidence)
        return _RankedProviderResult(
            result=best_result,
            provider_count=len(best_group),
            average_confidence=sum(item.confidence for item in best_group) / len(best_group),
        )

    def _has_disagreement(self, provider_results: list[ProviderRegionOcrResult]) -> bool:
        text_values = {
            result.text.strip()
            for result in provider_results
            if result.error_message is None and result.text.strip()
        }
        return len(text_values) > 1

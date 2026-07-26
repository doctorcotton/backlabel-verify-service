from __future__ import annotations

from dataclasses import dataclass

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    FieldDecisionOutcome,
    ProviderRegionOcrResult,
)
from backlabel_verify_service.application.ports import RefereeAgentGateway
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)


@dataclass(slots=True, frozen=True)
class _RankedCandidate:
    matrix: CandidateOcrMatrix
    agreed_text: str
    best_provider_result: ProviderRegionOcrResult
    provider_count: int
    average_confidence: float


class FieldDecisionService:
    def __init__(self, referee_gateway: RefereeAgentGateway | None = None) -> None:
        self._referee_gateway = referee_gateway

    @traceable_stage("field_decide", run_type="chain")
    async def decide(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidate_matrices: list[CandidateOcrMatrix],
        trace_id: str,
    ) -> FieldDecisionOutcome:
        bind_run_metadata(trace_id=trace_id, field_key=field_plan.field_key)
        ranked_candidates = self._rank_candidates(candidate_matrices)
        if not ranked_candidates:
            fallback = self._best_display_fallback(candidate_matrices)
            if fallback is not None:
                matrix, provider_result = fallback
                return FieldDecisionOutcome(
                    field_key=field_plan.field_key,
                    recognized_text=provider_result.text.strip(),
                    confidence=provider_result.confidence,
                    decision_reason="all_provider_candidates_unresolved",
                    selected_candidate_id=matrix.candidate.candidate_id,
                    selected_provider_name=provider_result.provider_name,
                    bounding_box=matrix.crop.bounding_box if matrix.crop is not None else matrix.candidate.bounding_box,
                    provider_results=matrix.provider_results,
                    raw_recognized_text=provider_result.raw_text or provider_result.text,
                    audit_applied=self._has_audit_activity(provider_result),
                )
            return FieldDecisionOutcome(
                field_key=field_plan.field_key,
                recognized_text="",
                confidence=0.0,
                decision_reason="agent_no_usable_provider_text",
                selected_candidate_id=None,
                selected_provider_name=None,
                bounding_box=None,
                raw_recognized_text="",
                audit_applied=False,
            )

        top_candidate = ranked_candidates[0]
        has_disagreement = self._has_disagreement(top_candidate.matrix.provider_results)
        if has_disagreement and self._referee_gateway is not None:
            try:
                referee_decision = await self._referee_gateway.decide(
                    field_plan=field_plan,
                    candidate_matrices=self._resolved_matrices(candidate_matrices),
                    trace_id=trace_id,
                )
            except RuntimeError as error:
                final_text = top_candidate.agreed_text.strip()
                return FieldDecisionOutcome(
                    field_key=field_plan.field_key,
                    recognized_text=final_text,
                    confidence=top_candidate.best_provider_result.confidence,
                    decision_reason=f"referee_fallback:{error}",
                    selected_candidate_id=top_candidate.matrix.candidate.candidate_id,
                    selected_provider_name=top_candidate.best_provider_result.provider_name,
                    bounding_box=(
                        top_candidate.matrix.crop.bounding_box
                        if top_candidate.matrix.crop is not None
                        else top_candidate.matrix.candidate.bounding_box
                    ),
                    disagreeing_providers=[],
                    provider_results=top_candidate.matrix.provider_results,
                    raw_recognized_text=top_candidate.best_provider_result.raw_text or final_text,
                    audit_applied=self._has_audit_activity(top_candidate.best_provider_result),
                )
            final_text = referee_decision.final_text.strip()
            selected_matrix = self._select_matrix_by_candidate_id(candidate_matrices, referee_decision.selected_candidate_id)
            selected_bbox = selected_matrix.crop.bounding_box if selected_matrix is not None and selected_matrix.crop is not None else (
                selected_matrix.candidate.bounding_box if selected_matrix is not None else None
            )
            provider_results = selected_matrix.provider_results if selected_matrix is not None else []
            selected_provider_result = next(
                (
                    result
                    for result in provider_results
                    if result.provider_name == referee_decision.selected_provider_name
                ),
                provider_results[0] if provider_results else None,
            )
            return FieldDecisionOutcome(
                field_key=field_plan.field_key,
                recognized_text=final_text,
                confidence=referee_decision.confidence,
                decision_reason=f"referee:{referee_decision.rationale}",
                selected_candidate_id=referee_decision.selected_candidate_id,
                selected_provider_name=referee_decision.selected_provider_name,
                bounding_box=selected_bbox,
                disagreeing_providers=referee_decision.disagreeing_providers,
                provider_results=provider_results,
                raw_recognized_text=(
                    selected_provider_result.raw_text if selected_provider_result is not None else final_text
                ),
                audit_applied=(
                    self._has_audit_activity(selected_provider_result)
                    if selected_provider_result is not None
                    else False
                ),
            )

        final_text = top_candidate.agreed_text.strip()
        return FieldDecisionOutcome(
            field_key=field_plan.field_key,
            recognized_text=final_text,
            confidence=top_candidate.best_provider_result.confidence,
            decision_reason=self._build_consensus_reason(
                provider_count=top_candidate.provider_count,
                confidence=top_candidate.best_provider_result.confidence,
                provider_result=top_candidate.best_provider_result,
            ),
            selected_candidate_id=top_candidate.matrix.candidate.candidate_id,
            selected_provider_name=top_candidate.best_provider_result.provider_name,
            bounding_box=top_candidate.matrix.crop.bounding_box if top_candidate.matrix.crop is not None else top_candidate.matrix.candidate.bounding_box,
            disagreeing_providers=[],
            provider_results=top_candidate.matrix.provider_results,
            raw_recognized_text=top_candidate.best_provider_result.raw_text or final_text,
            audit_applied=self._has_audit_activity(top_candidate.best_provider_result),
        )

    def _rank_candidates(self, candidate_matrices: list[CandidateOcrMatrix]) -> list[_RankedCandidate]:
        ranked: list[_RankedCandidate] = []
        for matrix in candidate_matrices:
            usable_results = [
                result
                for result in matrix.provider_results
                if result.error_message is None and result.text.strip() and not result.unresolved_ambiguities
            ]
            if not usable_results:
                continue
            grouped: dict[str, list[ProviderRegionOcrResult]] = {}
            for result in usable_results:
                grouped.setdefault(result.text, []).append(result)
            best_group = max(
                grouped.values(),
                key=lambda items: (len(items), max(item.confidence for item in items), sum(item.confidence for item in items)),
            )
            best_provider_result = max(best_group, key=lambda item: item.confidence)
            ranked.append(
                _RankedCandidate(
                    matrix=matrix,
                    agreed_text=best_provider_result.text,
                    best_provider_result=best_provider_result,
                    provider_count=len(best_group),
                    average_confidence=sum(item.confidence for item in best_group) / len(best_group),
                )
            )
        return sorted(
            ranked,
            key=lambda item: (
                item.provider_count,
                item.average_confidence,
                item.best_provider_result.confidence,
                item.matrix.candidate.score,
            ),
            reverse=True,
        )

    def _has_disagreement(self, provider_results: list[ProviderRegionOcrResult]) -> bool:
        text_values = {
            result.text.strip()
            for result in provider_results
            if result.error_message is None and result.text.strip()
            and not result.unresolved_ambiguities
        }
        return len(text_values) > 1

    def _build_consensus_reason(
        self,
        *,
        provider_count: int,
        confidence: float,
        provider_result: ProviderRegionOcrResult,
    ) -> str:
        event_actions = {str(event.get("action")) for event in provider_result.pixel_refine_events}
        if provider_result.unresolved_ambiguities:
            return f"pixel_audit_unresolved:{provider_count}:{confidence:.2f}"
        if "suggested" in event_actions:
            return f"pixel_audit_suggestion_recorded:{provider_count}:{confidence:.2f}"
        return f"provider_consensus_selected:{provider_count}:{confidence:.2f}"

    def _best_display_fallback(
        self,
        candidate_matrices: list[CandidateOcrMatrix],
    ) -> tuple[CandidateOcrMatrix, ProviderRegionOcrResult] | None:
        candidates = [
            (matrix, result)
            for matrix in candidate_matrices
            for result in matrix.provider_results
            if result.error_message is None and result.text.strip()
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item[1].confidence, item[0].candidate.score))

    def _resolved_matrices(self, candidate_matrices: list[CandidateOcrMatrix]) -> list[CandidateOcrMatrix]:
        return [
            CandidateOcrMatrix(
                candidate=matrix.candidate,
                crop=matrix.crop,
                crop_error=matrix.crop_error,
                provider_results=[
                    result
                    for result in matrix.provider_results
                    if not result.unresolved_ambiguities and result.error_message is None and result.text.strip()
                ],
            )
            for matrix in candidate_matrices
        ]

    def _has_audit_activity(self, provider_result: ProviderRegionOcrResult | None) -> bool:
        if provider_result is None:
            return False
        return bool(provider_result.audit_flags or provider_result.pixel_refine_events)

    def _select_matrix_by_candidate_id(
        self,
        candidate_matrices: list[CandidateOcrMatrix],
        candidate_id: str | None,
    ) -> CandidateOcrMatrix | None:
        if candidate_id is None:
            return None
        for matrix in candidate_matrices:
            if matrix.candidate.candidate_id == candidate_id:
                return matrix
        return None

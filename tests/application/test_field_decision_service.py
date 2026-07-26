import pytest

from backlabel_verify_service.application.field_decision_service import (
    FieldDecisionService,
)
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    FieldDecisionOutcome,
    LosslessCropResult,
    ProviderRegionOcrResult,
    RefereeDecision,
    RegionCandidate,
)
from backlabel_verify_service.domain.models import BoundingBox


def _candidate(candidate_id: str = "cand-1") -> RegionCandidate:
    return RegionCandidate(
        candidate_id=candidate_id,
        bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
        score=0.9,
        rationale="center label",
    )


def _crop(candidate_id: str = "cand-1") -> LosslessCropResult:
    return LosslessCropResult(
        candidate_id=candidate_id,
        image_bytes=b"crop",
        image_mime_type="image/png",
        width=120,
        height=40,
        bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
    )


def _matrix(
    *,
    candidate_id: str = "cand-1",
    provider_results: list[ProviderRegionOcrResult],
) -> CandidateOcrMatrix:
    return CandidateOcrMatrix(
        candidate=_candidate(candidate_id),
        crop=_crop(candidate_id),
        provider_results=provider_results,
    )


def _provider(name: str, text: str, confidence: float = 0.95) -> ProviderRegionOcrResult:
    return ProviderRegionOcrResult(
        provider_name=name,
        text=text,
        confidence=confidence,
        rationale="ocr",
        normalized_text=text.replace(" ", "").lower(),
    )

class _StubRefereeGateway:
    def __init__(self, decision: RefereeDecision) -> None:
        self._decision = decision
        self.calls: list[dict[str, object]] = []

    async def decide(self, **kwargs) -> RefereeDecision:
        self.calls.append(kwargs)
        return self._decision


class _FailingRefereeGateway:
    def __init__(self, message: str = "field_referee 输出不是合法 JSON: 空响应") -> None:
        self._message = message
        self.calls: list[dict[str, object]] = []

    async def decide(self, **kwargs) -> RefereeDecision:
        self.calls.append(kwargs)
        raise RuntimeError(self._message)


@pytest.fixture
def field_plan() -> AgentFieldPlan:
    return AgentFieldPlan(field_key="net_content")


async def test_field_decision_returns_review_when_all_providers_empty(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "", 0.0),
                    _provider("vllm_b", "  ", 0.0),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert isinstance(outcome, FieldDecisionOutcome)
    assert outcome.decision_reason == "agent_no_usable_provider_text"
    assert outcome.recognized_text == ""


async def test_field_decision_passes_when_providers_agree(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：600mL"),
                    _provider("vllm_b", "净含量：600mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.recognized_text == "净含量：600mL"
    assert outcome.decision_reason == "provider_consensus_selected:2:0.95"


async def test_field_decision_fails_when_providers_agree_but_text_mismatches(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：500mL"),
                    _provider("vllm_b", "净含量：500mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.recognized_text == "净含量：500mL"
    assert outcome.decision_reason == "provider_consensus_selected:2:0.95"


async def test_field_decision_uses_referee_when_providers_disagree(field_plan: AgentFieldPlan) -> None:
    referee = _StubRefereeGateway(
        RefereeDecision(
            final_text="净含量：600mL",
            confidence=0.91,
            rationale="provider_b_more_plausible",
            selected_candidate_id="cand-1",
            selected_provider_name="vllm_b",
            disagreeing_providers=["vllm_a"],
        )
    )
    service = FieldDecisionService(referee_gateway=referee)

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：500mL"),
                    _provider("vllm_b", "净含量：600mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert len(referee.calls) == 1
    assert referee.calls[0]["trace_id"] == "trace-test"
    assert outcome.recognized_text == "净含量：600mL"
    assert outcome.decision_reason == "referee:provider_b_more_plausible"
    assert outcome.selected_provider_name == "vllm_b"
    assert outcome.disagreeing_providers == ["vllm_a"]


async def test_field_decision_uses_referee_when_raw_text_differs_but_normalized_matches(field_plan: AgentFieldPlan) -> None:
    referee = _StubRefereeGateway(
        RefereeDecision(
            final_text="净含量：600mL",
            confidence=0.91,
            rationale="kept_visible_spacing",
            selected_candidate_id="cand-1",
            selected_provider_name="vllm_a",
            disagreeing_providers=["vllm_b"],
        )
    )
    service = FieldDecisionService(referee_gateway=referee)

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：600mL"),
                    _provider("vllm_b", "净含量：600m L"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert len(referee.calls) == 1
    assert outcome.recognized_text == "净含量：600mL"
    assert outcome.decision_reason == "referee:kept_visible_spacing"


async def test_field_decision_skips_referee_when_providers_agree_on_raw_text(field_plan: AgentFieldPlan) -> None:
    referee = _StubRefereeGateway(
        RefereeDecision(
            final_text="should-not-be-used",
            confidence=0.0,
            rationale="unused",
            selected_candidate_id=None,
            selected_provider_name=None,
            disagreeing_providers=[],
        )
    )
    service = FieldDecisionService(referee_gateway=referee)

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：600mL"),
                    _provider("vllm_b", "净含量：600mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert referee.calls == []
    assert outcome.recognized_text == "净含量：600mL"
    assert outcome.decision_reason == "provider_consensus_selected:2:0.95"


async def test_field_decision_does_not_grant_special_weight_to_legacy_corrected_event(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    ProviderRegionOcrResult(
                        provider_name="vllm_a",
                        text="COOL",
                        confidence=0.95,
                        rationale="ocr",
                        normalized_text="cool",
                        raw_text="C00L",
                        audit_flags=[{"charIndex": 1, "group": "0O"}],
                        pixel_refine_events=[{"action": "corrected"}],
                    ),
                    ProviderRegionOcrResult(
                        provider_name="vllm_b",
                        text="COOL",
                        confidence=0.93,
                        rationale="ocr",
                        normalized_text="cool",
                        raw_text="COOL",
                    ),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.recognized_text == "COOL"
    assert outcome.raw_recognized_text == "C00L"
    assert outcome.audit_applied is True
    assert outcome.decision_reason == "provider_consensus_selected:2:0.95"


async def test_field_decision_marks_pixel_audit_unresolved_when_audit_did_not_resolve(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    ProviderRegionOcrResult(
                        provider_name="vllm_a",
                        text="C00L",
                        confidence=0.95,
                        rationale="ocr",
                        normalized_text="c00l",
                        raw_text="C00L",
                        audit_flags=[{"charIndex": 1, "group": "0O"}],
                        pixel_refine_events=[{"action": "unresolved"}],
                        unresolved_ambiguities=["0O@1"],
                    ),
                    ProviderRegionOcrResult(
                        provider_name="vllm_b",
                        text="C00L",
                        confidence=0.93,
                        rationale="ocr",
                        normalized_text="c00l",
                        raw_text="C00L",
                    ),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.recognized_text == "C00L"
    assert outcome.decision_reason == "provider_consensus_selected:1:0.93"


async def test_field_decision_keeps_best_raw_text_when_all_candidates_unresolved(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()
    unresolved = ProviderRegionOcrResult(
        provider_name="vllm_a",
        text="C00L",
        confidence=0.95,
        rationale="ocr",
        normalized_text="c00l",
        raw_text="C00L",
        unresolved_ambiguities=["0O@1"],
    )

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[_matrix(provider_results=[unresolved])],
        trace_id="trace-test",
    )

    assert outcome.recognized_text == "C00L"
    assert outcome.decision_reason == "all_provider_candidates_unresolved"


async def test_field_decision_falls_back_when_referee_raises(field_plan: AgentFieldPlan) -> None:
    referee = _FailingRefereeGateway()
    service = FieldDecisionService(referee_gateway=referee)

    outcome = await service.decide(
        field_plan=field_plan,
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：500mL"),
                    _provider("vllm_b", "净含量：600mL", confidence=0.99),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert len(referee.calls) == 1
    assert outcome.recognized_text == "净含量：600mL"
    assert outcome.decision_reason.startswith("referee_fallback:")
    assert outcome.selected_provider_name == "vllm_b"

from __future__ import annotations

from dataclasses import dataclass

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    FieldDecisionOutcome,
    LosslessCropResult,
    RegionCandidate,
)
from backlabel_verify_service.application.field_ambiguity_audit_service import FieldAmbiguityAuditService
from backlabel_verify_service.data.openai_agents_runtime import (
    OpenAiAgentsFieldWorkflowRuntime,
    _AgentModelConfig,
    _ManagerAgentOutput,
)
from backlabel_verify_service.data.glyph_window_localizer import ProjectionGlyphWindowLocalizer
from backlabel_verify_service.domain.models import BoundingBox


class StubPromptRegistry:
    def render(self, prompt_name: str) -> str:
        return prompt_name


class StubRegionDetector:
    provider_name = "stub-region-detector"

    async def detect(
        self,
        *,
        field_plan,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
        attempt_index: int,
    ):
        del image_bytes, image_mime_type, max_candidates, attempt_index
        return [
            RegionCandidate(
                candidate_id=f"{field_plan.field_key}-candidate",
                bounding_box=BoundingBox(left=10, top=20, width=120, height=40),
                score=0.98,
                rationale="字段正文区域",
            )
        ]


class StubLosslessRegionCropper:
    provider_name = "stub-lossless-cropper"

    async def crop(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        candidate,
    ) -> LosslessCropResult:
        del image_bytes, image_mime_type
        return LosslessCropResult(
            candidate_id=candidate.candidate_id,
            image_bytes=b"crop-image",
            image_mime_type="image/png",
            width=120,
            height=40,
            bounding_box=candidate.bounding_box,
        )


@dataclass(slots=True)
class _StubProviderResponse:
    provider_name: str
    output_text: str | None
    error_message: str | None = None


@dataclass(slots=True)
class _StubStageMetric:
    stage_name: str
    provider_name: str
    status: str
    duration_ms: float
    block_id: str | None = None
    round_index: int | None = None


class StubProviderFanoutService:
    async def execute(
        self,
        *,
        providers,
        request,
        stage_name: str,
        block_id: str,
    ):
        del providers
        assert request.user_prompt.startswith("字段名：ingredients")
        return (
            [
                _StubProviderResponse(
                    provider_name="kimi",
                    output_text='{"text":"配料：饮用水，白砂糖","confidence":0.97,"rationale":"字符清晰"}',
                )
            ],
            [
                _StubStageMetric(
                    stage_name=stage_name,
                    provider_name="kimi",
                    status="succeeded",
                    duration_ms=5.0,
                    block_id=block_id,
                )
            ],
        )


class StubFieldDecisionService:
    async def decide(self, *, field_plan, candidate_matrices, trace_id: str) -> FieldDecisionOutcome:
        del trace_id
        matrix = candidate_matrices[0]
        return FieldDecisionOutcome(
            field_key=field_plan.field_key,
            recognized_text=matrix.provider_results[0].text,
            confidence=0.97,
            decision_reason="provider_consensus_selected:1:0.97",
            selected_candidate_id=matrix.candidate.candidate_id,
            selected_provider_name=matrix.provider_results[0].provider_name,
            bounding_box=matrix.candidate.bounding_box,
            disagreeing_providers=[],
            provider_results=matrix.provider_results,
        )


class FakeFunctionTool:
    def __init__(self, func):
        self._func = func
        self.__name__ = func.__name__

    async def invoke(self, *args, **kwargs):
        return await self._func(*args, **kwargs)


async def test_field_runtime_keeps_local_fallbacks_working_when_function_tool_is_not_callable() -> None:
    runtime = OpenAiAgentsFieldWorkflowRuntime(
        prompt_registry=StubPromptRegistry(),
        model_config=_AgentModelConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            model="test-model",
            api_mode="responses",
            timeout_seconds=30.0,
        ),
        region_detector=StubRegionDetector(),
        lossless_region_cropper=StubLosslessRegionCropper(),
        providers=[],
        provider_fanout_service=StubProviderFanoutService(),
        field_decision_service=StubFieldDecisionService(),
        field_ambiguity_audit_service=FieldAmbiguityAuditService(
            glyph_window_localizer=ProjectionGlyphWindowLocalizer(),
            enabled=False,
        ),
        glyph_pixel_refiners={},
    )
    tool_names: list[str] = []

    class FakeAgent:
        def __init__(self, *, tools, output_type, **kwargs) -> None:
            del kwargs, output_type
            tool_names.extend(tool.__name__ for tool in tools)
            self.tools = list(tools)

    class FakeRunner:
        @staticmethod
        async def run(agent, input_text: str, max_turns: int):
            del input_text, max_turns
            await agent.tools[1].invoke([])
            await agent.tools[2].invoke([])
            return type(
                "FakeResult",
                (),
                {
                    "final_output": _ManagerAgentOutput.model_validate(
                        {"fieldKey": "ingredients", "managerNotes": "field-finished"}
                    )
                },
            )()

    class FakeModelSettings:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    runtime._import_agents = lambda: (  # type: ignore[method-assign]
        FakeAgent,
        FakeRunner,
        FakeModelSettings,
        lambda func: FakeFunctionTool(func),
    )

    execution = await runtime.run_field(
        field_plan=AgentFieldPlan(field_key="ingredients"),
        image_bytes=b"page-image",
        image_mime_type="image/png",
        trace_id="trace_1",
        debug=True,
    )

    assert tool_names == ["locate_field_region", "parallel_region_ocr", "referee_field"]
    assert execution.decision.recognized_text == "配料：饮用水，白砂糖"
    assert [result.provider_name for result in execution.decision.provider_results] == ["kimi"]

from __future__ import annotations

from dataclasses import dataclass

from backlabel_verify_service.application.chunk_decision_service import (
    ChunkDecisionService,
)
from backlabel_verify_service.application.models import SplitChunkArtifact
from backlabel_verify_service.data.artifact_store import InMemoryArtifactContentStore
from backlabel_verify_service.data.openai_block_agents_runtime import (
    OpenAiAgentsBlockWorkflowRuntime,
    _AgentModelConfig,
    _BlockManagerAgentOutput,
    _PlannedChunkPayload,
)
from backlabel_verify_service.domain.models import BoundingBox


class StubPromptRegistry:
    def render(self, prompt_name: str) -> str:
        return prompt_name


class StubBlockSplitExecutor:
    provider_name = "stub-block-splitter"

    def __init__(self) -> None:
        self.calls = 0

    async def split(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        block_plan,
        task_id: str,
        trace_id: str,
    ) -> list[SplitChunkArtifact]:
        del image_bytes, image_mime_type, task_id, trace_id
        self.calls += 1
        chunk = block_plan.chunks[0]
        return [
            SplitChunkArtifact(
                chunk_id=chunk.chunk_id,
                chunk_type=chunk.chunk_type,
                image_bytes=b"chunk-image",
                image_mime_type="image/png",
                width=120,
                height=40,
                bounding_box=BoundingBox(left=10, top=20, width=120, height=40),
                reading_order=chunk.reading_order,
                duplicate_group=chunk.duplicate_group,
                ignore=chunk.ignore,
                rationale=chunk.rationale,
            )
        ]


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
        execution_mode: str = "cascade",
    ):
        del providers, execution_mode
        assert request.user_prompt.startswith("块 id：ingredients")
        return (
            [
                _StubProviderResponse(
                    provider_name="vllm_a",
                    output_text='{"text":"配料：饮用水，白砂糖","confidence":0.96,"rationale":"字符清晰"}',
                )
            ],
            [
                _StubStageMetric(
                    stage_name=stage_name,
                    provider_name="vllm_a",
                    status="succeeded",
                    duration_ms=4.0,
                    block_id=block_id,
                )
            ],
        )


class RecordingTaskLogManager:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def record(
        self,
        *,
        stage_name: str,
        event_name: str,
        status: str,
        payload: dict[str, object] | None = None,
        chunk_id: str | None = None,
        provider_name: str | None = None,
    ) -> None:
        self.records.append(
            {
                "stage_name": stage_name,
                "event_name": event_name,
                "status": status,
                "payload": dict(payload or {}),
                "chunk_id": chunk_id,
                "provider_name": provider_name,
            }
        )

    def build_artifact(self) -> bytes:
        return b""


async def test_block_runtime_only_exposes_split_tool_and_still_runs_deterministic_ocr_and_referee() -> None:
    block_split_executor = StubBlockSplitExecutor()
    runtime = OpenAiAgentsBlockWorkflowRuntime(
        prompt_registry=StubPromptRegistry(),
        model_config=_AgentModelConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            model="test-model",
            api_mode="responses",
            timeout_seconds=30.0,
        ),
        block_split_executor=block_split_executor,
        artifact_content_store=InMemoryArtifactContentStore(),
        providers=[],
        provider_fanout_service=StubProviderFanoutService(),
        chunk_decision_service=ChunkDecisionService(),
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
            await agent.tools[0](
                [
                    _PlannedChunkPayload.model_validate(
                        {
                            "chunkId": "ingredients",
                            "chunkType": "ingredients",
                            "left": 0.1,
                            "top": 0.2,
                            "width": 0.4,
                            "height": 0.2,
                            "readingOrder": 1,
                            "duplicateGroup": None,
                            "ignore": False,
                            "rationale": "配料区",
                        }
                    )
                ]
            )
            return type("FakeResult", (), {"final_output": _BlockManagerAgentOutput(managerNotes="plan-finished")})()

    class FakeModelSettings:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    def fake_function_tool(func):
        return func

    runtime._import_agents = lambda: (FakeAgent, FakeRunner, FakeModelSettings, fake_function_tool)  # type: ignore[method-assign]
    task_log_manager = RecordingTaskLogManager()

    execution = await runtime.run_document(
        image_bytes=b"page-image",
        image_mime_type="image/png",
        task_id="task_1",
        trace_id="trace_1",
        debug=True,
        task_log_manager=task_log_manager,
    )

    assert tool_names == ["split_blocks"]
    assert block_split_executor.calls == 1
    assert [decision.recognized_text for decision in execution.decisions] == ["配料：饮用水，白砂糖"]
    ocr_event = next(item for item in task_log_manager.records if item["event_name"] == "chunk_ocr_finished")
    assert ocr_event["payload"]["providers"] == [
        {
            "providerName": "vllm_a",
            "confidence": 0.96,
            "textLength": 10,
            "errorMessage": None,
            "tier": "unknown",
            "circuitState": "unavailable",
            "inflight": 0,
            "waitTimeoutCount": 0,
            "waitMs": 0.0,
        }
    ]

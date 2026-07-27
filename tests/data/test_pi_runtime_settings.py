from __future__ import annotations

from dataclasses import dataclass

import pytest

from backlabel_verify_service.application.models import (
    AgentRuntimeEngine,
    BlockAgentExecution,
    BlockPlan,
)
from backlabel_verify_service.data.agent_block_runtime_router import (
    AgentBlockRuntimeRouter,
)
from backlabel_verify_service.data.pi_runtime_settings import (
    PiRuntimeSettings,
    StableAgentRuntimeSelector,
    load_pi_runtime_settings,
)


@dataclass
class StubRuntime:
    name: str
    calls: int = 0

    async def run_document(self, **_kwargs) -> BlockAgentExecution:
        self.calls += 1
        return BlockAgentExecution(
            block_plan=BlockPlan(chunks=[]),
            split_chunks=[],
            chunk_matrices=[],
            decisions=[],
            manager_notes=self.name,
        )


def test_pi_runtime_settings_default_to_openai_agents(monkeypatch) -> None:
    monkeypatch.delenv("BACKLABEL_AGENT_RUNTIME_ENGINE", raising=False)
    monkeypatch.delenv("BACKLABEL_PI_CANARY_PERCENT", raising=False)

    settings = load_pi_runtime_settings()

    assert settings.engine_mode == "openai_agents"
    assert settings.canary_percent == 0
    assert settings.max_turns == 8
    assert settings.max_tool_calls == 20
    assert settings.max_provider_tool_calls == 8


def test_pi_runtime_settings_reject_invalid_canary(monkeypatch) -> None:
    monkeypatch.setenv("BACKLABEL_AGENT_RUNTIME_ENGINE", "canary")
    monkeypatch.setenv("BACKLABEL_PI_CANARY_PERCENT", "101")

    with pytest.raises(RuntimeError, match="0..100"):
        load_pi_runtime_settings()


def test_canary_selection_is_stable_for_same_task() -> None:
    selector = StableAgentRuntimeSelector(
        PiRuntimeSettings(engine_mode="canary", canary_percent=37)
    )

    selected = selector.select("task-stable")

    assert selector.select("task-stable") is selected
    assert StableAgentRuntimeSelector(
        PiRuntimeSettings(engine_mode="canary", canary_percent=0)
    ).select("task-stable") is AgentRuntimeEngine.OPENAI_AGENTS
    assert StableAgentRuntimeSelector(
        PiRuntimeSettings(engine_mode="canary", canary_percent=100)
    ).select("task-stable") is AgentRuntimeEngine.PI_AGENT


@pytest.mark.asyncio
async def test_runtime_router_uses_persisted_engine_and_old_task_defaults_openai() -> None:
    openai_runtime = StubRuntime("openai")
    pi_runtime = StubRuntime("pi")
    router = AgentBlockRuntimeRouter(
        openai_runtime=openai_runtime,
        pi_runtime=pi_runtime,
    )

    pi_result = await router.run_document(
        image_bytes=b"image",
        image_mime_type="image/png",
        task_id="task-1",
        trace_id="trace-1",
        debug=False,
        task_log_manager=object(),
        agent_runtime_engine=AgentRuntimeEngine.PI_AGENT,
    )
    old_result = await router.run_document(
        image_bytes=b"image",
        image_mime_type="image/png",
        task_id="task-old",
        trace_id="trace-old",
        debug=False,
        task_log_manager=object(),
        agent_runtime_engine=None,
    )

    assert pi_result.manager_notes == "pi"
    assert old_result.manager_notes == "openai"
    assert pi_runtime.calls == 1
    assert openai_runtime.calls == 1

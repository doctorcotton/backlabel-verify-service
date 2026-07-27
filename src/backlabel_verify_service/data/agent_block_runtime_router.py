from __future__ import annotations

from backlabel_verify_service.application.models import (
    AgentRuntimeEngine,
    BlockAgentExecution,
)
from backlabel_verify_service.application.ports import (
    BlockWorkflowRuntime,
    TaskLogManager,
)


class AgentBlockRuntimeRouter:
    def __init__(
        self,
        *,
        openai_runtime: BlockWorkflowRuntime,
        pi_runtime: BlockWorkflowRuntime,
    ) -> None:
        self._runtimes = {
            AgentRuntimeEngine.OPENAI_AGENTS: openai_runtime,
            AgentRuntimeEngine.PI_AGENT: pi_runtime,
        }

    async def run_document(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        task_id: str,
        trace_id: str,
        debug: bool,
        task_log_manager: TaskLogManager,
        agent_runtime_engine: AgentRuntimeEngine | None = None,
        field_keys: list[str] | None = None,
    ) -> BlockAgentExecution:
        # 旧任务没有持久化字段时固定走旧 Runtime，不能按当前 canary 重算。
        engine = agent_runtime_engine or AgentRuntimeEngine.OPENAI_AGENTS
        runtime = self._runtimes[engine]
        return await runtime.run_document(
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            task_id=task_id,
            trace_id=trace_id,
            debug=debug,
            task_log_manager=task_log_manager,
            agent_runtime_engine=engine,
            field_keys=field_keys,
        )

from __future__ import annotations

from backlabel_verify_service.application.ports import DocumentRegionPlanner
from backlabel_verify_service.data.agent_runtime_settings import AgentModelSettings
from backlabel_verify_service.data.openai_agent_tools import OpenAiDocumentRegionPlanner


def build_document_region_planner(
    *,
    system_prompt: str,
    model_config: AgentModelSettings | None = None,
) -> DocumentRegionPlanner:
    return OpenAiDocumentRegionPlanner(
        system_prompt=system_prompt,
        model_config=model_config,
    )

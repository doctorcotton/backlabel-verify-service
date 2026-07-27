from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from hashlib import sha256

from backlabel_verify_service.application.models import AgentRuntimeEngine


@dataclass(slots=True, frozen=True)
class PiRuntimeSettings:
    engine_mode: str = "openai_agents"
    canary_percent: int = 0
    socket_path: str = "/var/run/backlabel-pi/agent.sock"
    max_turns: int = 8
    max_tool_calls: int = 20
    max_provider_tool_calls: int = 8
    run_timeout_seconds: int = 180
    max_concurrent_runs: int = 2

    @property
    def may_select_pi(self) -> bool:
        return self.engine_mode == "pi_agent" or (
            self.engine_mode == "canary" and self.canary_percent > 0
        )


class StableAgentRuntimeSelector:
    def __init__(self, settings: PiRuntimeSettings) -> None:
        self._settings = settings

    def select(self, task_id: str) -> AgentRuntimeEngine:
        if self._settings.engine_mode == "openai_agents":
            return AgentRuntimeEngine.OPENAI_AGENTS
        if self._settings.engine_mode == "pi_agent":
            return AgentRuntimeEngine.PI_AGENT
        bucket = int.from_bytes(
            sha256(task_id.encode("utf-8")).digest()[:8],
            byteorder="big",
        ) % 100
        return (
            AgentRuntimeEngine.PI_AGENT
            if bucket < self._settings.canary_percent
            else AgentRuntimeEngine.OPENAI_AGENTS
        )


def load_pi_runtime_settings() -> PiRuntimeSettings:
    engine_mode = _read("BACKLABEL_AGENT_RUNTIME_ENGINE") or "openai_agents"
    if engine_mode not in {"openai_agents", "pi_agent", "canary"}:
        raise RuntimeError(
            "BACKLABEL_AGENT_RUNTIME_ENGINE 必须是 openai_agents、pi_agent 或 canary"
        )
    canary_percent = _bounded_int("BACKLABEL_PI_CANARY_PERCENT", 0, 0, 100)
    return PiRuntimeSettings(
        engine_mode=engine_mode,
        canary_percent=canary_percent,
        socket_path=_read("BACKLABEL_PI_SOCKET_PATH")
        or "/var/run/backlabel-pi/agent.sock",
        max_turns=_positive_int("BACKLABEL_PI_MAX_TURNS", 8),
        max_tool_calls=_positive_int("BACKLABEL_PI_MAX_TOOL_CALLS", 20),
        max_provider_tool_calls=_positive_int(
            "BACKLABEL_PI_MAX_PROVIDER_TOOL_CALLS", 8
        ),
        run_timeout_seconds=_positive_int(
            "BACKLABEL_PI_RUN_TIMEOUT_SECONDS", 180
        ),
        max_concurrent_runs=_positive_int(
            "BACKLABEL_PI_MAX_CONCURRENT_RUNS", 2
        ),
    )


async def ping_pi_socket(settings: PiRuntimeSettings) -> None:
    reader, writer = await asyncio.wait_for(
        asyncio.open_unix_connection(settings.socket_path),
        timeout=1.0,
    )
    del reader
    writer.close()
    await writer.wait_closed()


def _read(name: str) -> str:
    return os.getenv(name, "").strip()


def _positive_int(name: str, default: int) -> int:
    value = int(_read(name) or default)
    if value <= 0:
        raise RuntimeError(f"{name} 必须为正整数")
    return value


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(_read(name) or default)
    if value < minimum or value > maximum:
        raise RuntimeError(f"{name} 必须在 {minimum}..{maximum} 范围内")
    return value

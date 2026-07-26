from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.data.agent_env_config import agent_ocr_cache_dir
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentRuntimeSettings,
    load_agent_runtime_settings,
)
from backlabel_verify_service.data.cached_vision_model_client import (
    CachedVisionModelClient,
)
from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)
from backlabel_verify_service.data.protected_vision_model_client import (
    ProtectedVisionModelClient,
)


@dataclass(slots=True, frozen=True)
class AgentProviderSpec:
    name: str
    base_url: str
    api_key: str | None
    model: str
    api_mode: str = "chat_completions"
    image_input_mode: str = "data_url"
    tier: str = "secondary"
    priority: int = 100
    max_concurrency: int = 1
    max_image_side: int = 2048
    supports_image_detail: bool = False
    structured_output_mode: str = "json_schema"
    circuit_failure_threshold: int = 5
    circuit_cooldown_seconds: float = 30.0


class AgentOcrProviderRegistry:
    def __init__(
        self,
        clients: list[VisionModelClient] | None = None,
        *,
        settings: AgentRuntimeSettings | None = None,
    ) -> None:
        self._settings = settings or load_agent_runtime_settings()
        self._clients = list(clients or self._build_default_clients())

    def list_clients(self) -> list[VisionModelClient]:
        return list(self._clients)

    def _build_default_clients(self) -> list[VisionModelClient]:
        cache_dir = agent_ocr_cache_dir()
        clients: list[VisionModelClient] = []
        for spec in self._load_specs():
            client: VisionModelClient = OpenAiCompatibleVisionModelClient(
                provider_name=spec.name,
                api_key=spec.api_key,
                base_url=spec.base_url,
                model=spec.model,
                api_mode=spec.api_mode,
                image_input_mode=spec.image_input_mode,
                max_image_side=spec.max_image_side,
                supports_image_detail=spec.supports_image_detail,
                structured_output_mode=spec.structured_output_mode,
            )
            if cache_dir:
                client = CachedVisionModelClient(
                    inner=client,
                    cache_dir=Path(cache_dir),
                    model=spec.model,
                )
            clients.append(
                ProtectedVisionModelClient(
                    inner=client,
                    tier=spec.tier,
                    priority=spec.priority,
                    max_concurrency=spec.max_concurrency,
                    acquire_timeout_seconds=2.0,
                    circuit_failure_threshold=spec.circuit_failure_threshold,
                    circuit_cooldown_seconds=spec.circuit_cooldown_seconds,
                    max_image_side=spec.max_image_side,
                    supports_image_detail=spec.supports_image_detail,
                    structured_output_mode=spec.structured_output_mode,
                )
            )
        return clients

    def _load_specs(self) -> list[AgentProviderSpec]:
        specs = [
            AgentProviderSpec(
                name=item.name,
                base_url=item.base_url,
                api_key=item.api_key,
                model=item.model,
                api_mode=item.api_mode,
                image_input_mode=item.image_input_mode,
                tier=item.tier,
                priority=item.priority,
                max_concurrency=item.max_concurrency,
                max_image_side=item.max_image_side,
                supports_image_detail=item.supports_image_detail,
                structured_output_mode=item.structured_output_mode,
                circuit_failure_threshold=item.circuit_failure_threshold,
                circuit_cooldown_seconds=item.circuit_cooldown_seconds,
            )
            for item in self._settings.ocr_providers
        ]
        self._validate_specs(specs)
        return specs

    def _validate_specs(self, specs: list[AgentProviderSpec]) -> None:
        for spec in specs:
            if spec.tier not in {"primary", "secondary"}:
                raise RuntimeError(f"provider {spec.name} tier 必须是 primary 或 secondary")
            if spec.max_concurrency <= 0 or spec.max_image_side <= 0:
                raise RuntimeError(f"provider {spec.name} 并发和图片尺寸必须为正数")
            if spec.circuit_failure_threshold <= 0 or spec.circuit_cooldown_seconds <= 0:
                raise RuntimeError(f"provider {spec.name} 熔断配置必须为正数")
            if spec.structured_output_mode not in {"json_schema", "json_object", "prompt_only"}:
                raise RuntimeError(f"provider {spec.name} structuredOutputMode 非法")
        if not any(spec.tier == "primary" for spec in specs):
            raise RuntimeError("至少需要一个 primary provider")

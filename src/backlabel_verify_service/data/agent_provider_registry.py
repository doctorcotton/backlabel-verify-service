from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.data.agent_env_config import agent_ocr_cache_dir
from backlabel_verify_service.data.cached_vision_model_client import CachedVisionModelClient
from backlabel_verify_service.data.consensus_provider_registry import (
    DEFAULT_KIMI_BASE_URL,
    DEFAULT_KIMI_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_QWEN_BASE_URL,
    DEFAULT_QWEN_MODEL,
)
from backlabel_verify_service.data.openai_compatible_vision_client import OpenAiCompatibleVisionModelClient
from backlabel_verify_service.data.protected_vision_model_client import ProtectedVisionModelClient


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
    def __init__(self, clients: list[VisionModelClient] | None = None) -> None:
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
        raw_specs = os.getenv("AGENT_OCR_PROVIDER_SPECS", "").strip()
        if raw_specs:
            payload = json.loads(raw_specs)
            if not isinstance(payload, list) or not payload:
                raise RuntimeError("AGENT_OCR_PROVIDER_SPECS 必须是非空数组")
            specs = [
                AgentProviderSpec(
                    name=str(item["name"]),
                    base_url=str(item["baseUrl"]),
                    api_key=None if "apiKey" not in item else str(item["apiKey"]),
                    model=str(item["model"]),
                    api_mode=str(item.get("apiMode", "chat_completions")),
                    image_input_mode=str(item.get("imageInputMode", "data_url")),
                    tier=str(item.get("tier", "primary" if index == 0 else "secondary")),
                    priority=int(item.get("priority", index)),
                    max_concurrency=int(item.get("maxConcurrency", 1)),
                    max_image_side=int(item.get("maxImageSide", 2048)),
                    supports_image_detail=bool(item.get("supportsImageDetail", False)),
                    structured_output_mode=str(item.get("structuredOutputMode", "json_schema")),
                    circuit_failure_threshold=int(item.get("circuitFailureThreshold", 5)),
                    circuit_cooldown_seconds=float(item.get("circuitCooldownSeconds", 30)),
                )
                for index, item in enumerate(payload)
            ]
            self._validate_specs(specs)
            return specs

        openai_base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        openai_api_key = os.getenv("OPENAI_API_KEY", "")
        openai_model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        specs = [
            AgentProviderSpec(
                name="vllm_a",
                base_url=os.getenv("AGENT_OCR_PRIMARY_BASE_URL", openai_base_url),
                api_key=os.getenv("AGENT_OCR_PRIMARY_API_KEY", openai_api_key),
                model=os.getenv("AGENT_OCR_PRIMARY_MODEL", openai_model),
                api_mode=os.getenv("AGENT_OCR_PRIMARY_API_MODE", "chat_completions"),
                tier="primary",
                priority=0,
            ),
            AgentProviderSpec(
                name="vllm_b",
                base_url=os.getenv("AGENT_OCR_SECONDARY_BASE_URL", os.getenv("OPENAI_SECONDARY_BASE_URL", openai_base_url)),
                api_key=os.getenv("AGENT_OCR_SECONDARY_API_KEY", os.getenv("OPENAI_SECONDARY_API_KEY", openai_api_key)),
                model=os.getenv("AGENT_OCR_SECONDARY_MODEL", os.getenv("OPENAI_SECONDARY_MODEL", openai_model)),
                api_mode=os.getenv("AGENT_OCR_SECONDARY_API_MODE", "chat_completions"),
                tier="secondary",
                priority=1,
            ),
        ]

        kimi_api_key = os.getenv("KIMI_API_KEY", "").strip()
        if kimi_api_key:
            specs.append(
                AgentProviderSpec(
                    name="kimi",
                    base_url=os.getenv("KIMI_BASE_URL", DEFAULT_KIMI_BASE_URL),
                    api_key=kimi_api_key,
                    model=os.getenv("KIMI_MODEL", DEFAULT_KIMI_MODEL),
                    api_mode=os.getenv("KIMI_API_MODE", "chat_completions"),
                    tier="secondary",
                    priority=10,
                    supports_image_detail=True,
                )
            )

        qwen_api_key = os.getenv("QWEN_API_KEY", "").strip()
        if qwen_api_key:
            specs.append(
                AgentProviderSpec(
                    name="qwen",
                    base_url=os.getenv("QWEN_BASE_URL", DEFAULT_QWEN_BASE_URL),
                    api_key=qwen_api_key,
                    model=os.getenv("QWEN_MODEL", DEFAULT_QWEN_MODEL),
                    api_mode=os.getenv("QWEN_API_MODE", "chat_completions"),
                    tier="secondary",
                    priority=20,
                )
            )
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

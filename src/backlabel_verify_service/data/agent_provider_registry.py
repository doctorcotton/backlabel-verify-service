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


@dataclass(slots=True, frozen=True)
class AgentProviderSpec:
    name: str
    base_url: str
    api_key: str | None
    model: str
    api_mode: str = "chat_completions"
    image_input_mode: str = "data_url"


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
            )
            if cache_dir:
                client = CachedVisionModelClient(
                    inner=client,
                    cache_dir=Path(cache_dir),
                    model=spec.model,
                )
            clients.append(client)
        return clients

    def _load_specs(self) -> list[AgentProviderSpec]:
        raw_specs = os.getenv("AGENT_OCR_PROVIDER_SPECS", "").strip()
        if raw_specs:
            payload = json.loads(raw_specs)
            return [
                AgentProviderSpec(
                    name=str(item["name"]),
                    base_url=str(item["baseUrl"]),
                    api_key=None if "apiKey" not in item else str(item["apiKey"]),
                    model=str(item["model"]),
                    api_mode=str(item.get("apiMode", "chat_completions")),
                    image_input_mode=str(item.get("imageInputMode", "data_url")),
                )
                for item in payload
            ]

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
            ),
            AgentProviderSpec(
                name="vllm_b",
                base_url=os.getenv("AGENT_OCR_SECONDARY_BASE_URL", os.getenv("OPENAI_SECONDARY_BASE_URL", openai_base_url)),
                api_key=os.getenv("AGENT_OCR_SECONDARY_API_KEY", os.getenv("OPENAI_SECONDARY_API_KEY", openai_api_key)),
                model=os.getenv("AGENT_OCR_SECONDARY_MODEL", os.getenv("OPENAI_SECONDARY_MODEL", openai_model)),
                api_mode=os.getenv("AGENT_OCR_SECONDARY_API_MODE", "chat_completions"),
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
                )
            )
        return specs

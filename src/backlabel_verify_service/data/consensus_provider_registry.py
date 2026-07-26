from __future__ import annotations

import json
import os
from dataclasses import dataclass

from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8787/v1"
DEFAULT_OPENAI_MODEL = "gpt-5.5"
DEFAULT_KIMI_BASE_URL = "https://api.moonshot.cn/v1"
DEFAULT_KIMI_MODEL = "kimi-k2.6"
DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen3.7-plus"


@dataclass(slots=True, frozen=True)
class ConsensusProviderSpec:
    name: str
    base_url: str
    api_key: str | None
    model: str
    api_mode: str = "chat_completions"


class ConsensusVisionProviderRegistry:
    def __init__(self, clients: list[VisionModelClient] | None = None) -> None:
        self._clients = list(clients or self._build_default_clients())

    def list_clients(self) -> list[VisionModelClient]:
        return list(self._clients)

    def _build_default_clients(self) -> list[VisionModelClient]:
        return [
            OpenAiCompatibleVisionModelClient(
                provider_name=spec.name,
                api_key=spec.api_key,
                base_url=spec.base_url,
                model=spec.model,
                api_mode=spec.api_mode,
            )
            for spec in self._load_specs()
        ]

    def _load_specs(self) -> list[ConsensusProviderSpec]:
        raw_specs = os.getenv("CONSENSUS_PROVIDER_SPECS", "").strip()
        if raw_specs:
            payload = json.loads(raw_specs)
            return [
                ConsensusProviderSpec(
                    name=str(item["name"]),
                    base_url=str(item["baseUrl"]),
                    api_key=None if "apiKey" not in item else str(item["apiKey"]),
                    model=str(item["model"]),
                    api_mode=str(item.get("apiMode", "chat_completions")),
                )
                for item in payload
            ]
        # 默认 provider 契约按 OpenAI / Kimi / Qwen 三组环境变量拆开，避免 Qwen 误继承通用代理配置。
        openai_base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        openai_api_key = os.getenv("OPENAI_API_KEY", "")
        openai_model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        specs = [
            ConsensusProviderSpec(
                name="vllm_a",
                base_url=openai_base_url,
                api_key=openai_api_key,
                model=openai_model,
            ),
            ConsensusProviderSpec(
                name="vllm_b",
                base_url=os.getenv("OPENAI_SECONDARY_BASE_URL", openai_base_url),
                api_key=os.getenv("OPENAI_SECONDARY_API_KEY", openai_api_key),
                model=os.getenv("OPENAI_SECONDARY_MODEL", openai_model),
            ),
        ]
        kimi_api_key = os.getenv("KIMI_API_KEY", "").strip()
        if kimi_api_key:
            specs.append(
                ConsensusProviderSpec(
                    name="kimi",
                    base_url=os.getenv("KIMI_BASE_URL", DEFAULT_KIMI_BASE_URL),
                    api_key=kimi_api_key,
                    model=os.getenv("KIMI_MODEL", DEFAULT_KIMI_MODEL),
                )
            )
        qwen_api_key = os.getenv("QWEN_API_KEY", "").strip()
        if qwen_api_key:
            specs.append(
                ConsensusProviderSpec(
                    name="qwen",
                    base_url=os.getenv("QWEN_BASE_URL", DEFAULT_QWEN_BASE_URL),
                    api_key=qwen_api_key,
                    model=os.getenv("QWEN_MODEL", DEFAULT_QWEN_MODEL),
                )
            )
        return specs

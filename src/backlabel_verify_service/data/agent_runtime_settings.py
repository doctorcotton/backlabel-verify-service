from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

from backlabel_verify_service.data.openai_json_compat import is_dashscope_base_url

logger = logging.getLogger(__name__)
_legacy_warning_emitted = False


@dataclass(slots=True, frozen=True)
class AgentModelSettings:
    api_key: str
    base_url: str
    model: str
    api_mode: str
    timeout_seconds: float


@dataclass(slots=True, frozen=True)
class AgentOcrProviderSettings:
    name: str
    base_url: str
    api_key: str
    model: str
    api_mode: str
    image_input_mode: str = "data_url"
    tier: str = "primary"
    priority: int = 0
    max_concurrency: int = 1
    max_image_side: int = 2048
    supports_image_detail: bool = True
    structured_output_mode: str = "json_schema"
    circuit_failure_threshold: int = 5
    circuit_cooldown_seconds: float = 30.0


@dataclass(slots=True, frozen=True)
class AgentRuntimeSettings:
    active_profile: str
    manager: AgentModelSettings
    locator: AgentModelSettings
    referee: AgentModelSettings
    ocr_providers: tuple[AgentOcrProviderSettings, ...]
    legacy_fallback: bool = False

    def validate_for_live_run(self) -> None:
        for role, settings in (
            ("manager", self.manager),
            ("locator", self.locator),
            ("referee", self.referee),
        ):
            if not settings.api_key or not settings.base_url or not settings.model:
                raise RuntimeError(f"Agent Profile {self.active_profile} 的 {role} 配置不完整")
        if not self.ocr_providers:
            raise RuntimeError(f"Agent Profile {self.active_profile} 未配置 OCR provider")
        for provider in self.ocr_providers:
            if not provider.api_key or not provider.base_url or not provider.model:
                raise RuntimeError(f"OCR provider {provider.name} 配置不完整")


def load_agent_runtime_settings(profile: str | None = None) -> AgentRuntimeSettings:
    active_profile = (profile or os.getenv("AGENT_ACTIVE_PROFILE", "")).strip().lower()
    if active_profile == "legacy":
        return _load_legacy_settings(legacy_fallback=False)
    if active_profile:
        return _load_named_profile(active_profile)
    global _legacy_warning_emitted
    if not _legacy_warning_emitted:
        logger.warning(
            "未配置 AGENT_ACTIVE_PROFILE，正在兼容旧 AGENT_MANAGER_* 配置；请迁移到命名 Profile"
        )
        _legacy_warning_emitted = True
    return _load_legacy_settings(legacy_fallback=True)


def _load_named_profile(profile: str) -> AgentRuntimeSettings:
    prefix = f"AGENT_PROFILE_{profile.upper()}"
    shared_base_url = _required_env(f"{prefix}_BASE_URL")
    shared_api_key = _required_env(f"{prefix}_API_KEY")
    shared_api_mode = _read_env(f"{prefix}_API_MODE") or "responses"
    shared_timeout = _positive_float(f"{prefix}_TIMEOUT_SECONDS", 120.0)
    default_model = _read_env(f"{prefix}_MODEL") or "gpt-5.6-terra"

    def role_settings(role: str) -> AgentModelSettings:
        role_prefix = f"{prefix}_{role}"
        base_url = _read_env(f"{role_prefix}_BASE_URL") or shared_base_url
        api_mode = _read_env(f"{role_prefix}_API_MODE") or shared_api_mode
        if is_dashscope_base_url(base_url) and api_mode == "responses":
            api_mode = "chat_completions"
        return AgentModelSettings(
            api_key=_read_env(f"{role_prefix}_API_KEY") or shared_api_key,
            base_url=base_url,
            model=_read_env(f"{role_prefix}_MODEL") or default_model,
            api_mode=api_mode,
            timeout_seconds=_positive_float(f"{role_prefix}_TIMEOUT_SECONDS", shared_timeout),
        )

    ocr_settings = AgentOcrProviderSettings(
        name=_read_env(f"{prefix}_OCR_NAME") or f"{profile}-ocr",
        base_url=_read_env(f"{prefix}_OCR_BASE_URL") or shared_base_url,
        api_key=_read_env(f"{prefix}_OCR_API_KEY") or shared_api_key,
        model=_read_env(f"{prefix}_OCR_MODEL") or default_model,
        api_mode=_read_env(f"{prefix}_OCR_API_MODE") or shared_api_mode,
        max_concurrency=_positive_int(f"{prefix}_OCR_MAX_CONCURRENCY", 3),
        max_image_side=_positive_int(f"{prefix}_OCR_MAX_IMAGE_SIDE", 2048),
        supports_image_detail=_boolean(f"{prefix}_OCR_SUPPORTS_IMAGE_DETAIL", True),
    )
    settings = AgentRuntimeSettings(
        active_profile=profile,
        manager=role_settings("MANAGER"),
        locator=role_settings("LOCATOR"),
        referee=role_settings("REFEREE"),
        ocr_providers=(ocr_settings,),
    )
    settings.validate_for_live_run()
    return settings


def _load_legacy_settings(*, legacy_fallback: bool) -> AgentRuntimeSettings:
    manager = _legacy_role_settings("AGENT_MANAGER")
    locator = _legacy_role_settings("AGENT_LOCATOR", fallback=manager)
    referee = _legacy_role_settings("AGENT_REFEREE", fallback=manager)
    return AgentRuntimeSettings(
        active_profile="legacy",
        manager=manager,
        locator=locator,
        referee=referee,
        ocr_providers=tuple(_legacy_ocr_providers(manager)),
        legacy_fallback=legacy_fallback,
    )


def _legacy_role_settings(prefix: str, fallback: AgentModelSettings | None = None) -> AgentModelSettings:
    openai_base_url = _read_env("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    base_url = _read_env(f"{prefix}_BASE_URL") or (fallback.base_url if fallback else openai_base_url)
    api_mode = _read_env(f"{prefix}_API_MODE") or (fallback.api_mode if fallback else _read_env("OPENAI_API_MODE") or "responses")
    if is_dashscope_base_url(base_url) and api_mode == "responses":
        api_mode = "chat_completions"
    return AgentModelSettings(
        api_key=_read_env(f"{prefix}_API_KEY") or (fallback.api_key if fallback else _read_env("OPENAI_API_KEY")),
        base_url=base_url,
        model=_read_env(f"{prefix}_MODEL") or (fallback.model if fallback else _read_env("OPENAI_MODEL") or "gpt-5.5"),
        api_mode=api_mode,
        timeout_seconds=_positive_float(
            f"{prefix}_TIMEOUT_SECONDS",
            fallback.timeout_seconds if fallback else _positive_float("OPENAI_TIMEOUT_SECONDS", 60.0),
        ),
    )


def _legacy_ocr_providers(manager: AgentModelSettings) -> list[AgentOcrProviderSettings]:
    raw_specs = _read_env("AGENT_OCR_PROVIDER_SPECS")
    if raw_specs:
        payload = json.loads(raw_specs)
        if not isinstance(payload, list) or not payload:
            raise RuntimeError("AGENT_OCR_PROVIDER_SPECS 必须是非空数组")
        return [
            AgentOcrProviderSettings(
                name=str(item["name"]),
                base_url=str(item["baseUrl"]),
                api_key=str(item.get("apiKey") or manager.api_key),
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
    providers = [
        AgentOcrProviderSettings(
            name="vllm_a",
            base_url=_read_env("AGENT_OCR_PRIMARY_BASE_URL") or manager.base_url,
            api_key=_read_env("AGENT_OCR_PRIMARY_API_KEY") or manager.api_key,
            model=_read_env("AGENT_OCR_PRIMARY_MODEL") or manager.model,
            api_mode=_read_env("AGENT_OCR_PRIMARY_API_MODE") or manager.api_mode,
        ),
        AgentOcrProviderSettings(
            name="vllm_b",
            base_url=_read_env("AGENT_OCR_SECONDARY_BASE_URL") or manager.base_url,
            api_key=_read_env("AGENT_OCR_SECONDARY_API_KEY") or manager.api_key,
            model=_read_env("AGENT_OCR_SECONDARY_MODEL") or manager.model,
            api_mode=_read_env("AGENT_OCR_SECONDARY_API_MODE") or manager.api_mode,
            tier="secondary",
            priority=1,
        ),
    ]
    for name, default_base_url, default_model, priority in (
        ("KIMI", "https://api.moonshot.cn/v1", "kimi-k2.6", 10),
        ("QWEN", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3.7-plus", 20),
    ):
        api_key = _read_env(f"{name}_API_KEY")
        if not api_key:
            continue
        providers.append(
            AgentOcrProviderSettings(
                name=name.lower(),
                base_url=_read_env(f"{name}_BASE_URL") or default_base_url,
                api_key=api_key,
                model=_read_env(f"{name}_MODEL") or default_model,
                api_mode=_read_env(f"{name}_API_MODE") or "chat_completions",
                tier="secondary",
                priority=priority,
                supports_image_detail=name == "KIMI",
            )
        )
    return providers


def _read_env(name: str) -> str:
    return os.getenv(name, "").strip()


def _required_env(name: str) -> str:
    value = _read_env(name)
    if not value:
        raise RuntimeError(f"缺少必需配置 {name}")
    return value


def _positive_float(name: str, default: float) -> float:
    raw = _read_env(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise RuntimeError(f"{name} 必须是正数") from error
    if value <= 0:
        raise RuntimeError(f"{name} 必须是正数")
    return value


def _positive_int(name: str, default: int) -> int:
    return int(_positive_float(name, float(default)))


def _boolean(name: str, default: bool) -> bool:
    raw = _read_env(name).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} 必须是布尔值")

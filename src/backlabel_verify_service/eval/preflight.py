from __future__ import annotations

import asyncio
import io
import json
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable

from PIL import Image, ImageDraw

from backlabel_verify_service.application.models import VisionModelRequest
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
    AgentRuntimeSettings,
)
from backlabel_verify_service.data.document_field_capture_runtime import (
    OpenAiDocumentFieldCaptureRuntime,
)
from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)
from backlabel_verify_service.data.openai_json_compat import strip_json_markdown_fences


@dataclass(slots=True, frozen=True)
class PreflightCheck:
    name: str
    status: str
    detail: str
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


Probe = Callable[[str, AgentModelSettings], Awaitable[None]]


async def run_eval_preflight(
    settings: AgentRuntimeSettings,
    *,
    probe: Probe | None = None,
) -> list[PreflightCheck]:
    checks: list[PreflightCheck] = []
    try:
        settings.validate_for_live_run()
        checks.append(PreflightCheck("configuration", "passed", f"Profile {settings.active_profile} 配置完整"))
    except Exception as error:
        return [PreflightCheck("configuration", "failed", str(error))]

    try:
        await _run_concrete_runtime_smoke()
        checks.append(PreflightCheck("concrete_runtime", "passed", "字段采集 concrete runtime 可执行"))
    except Exception as error:
        checks.append(PreflightCheck("concrete_runtime", "failed", str(error)))
        return checks

    resolved_probe = probe or _probe_structured_vision
    endpoints = _unique_model_endpoints(settings)
    outcomes = await asyncio.gather(
        *(resolved_probe(provider, model_settings) for provider, model_settings in endpoints),
        return_exceptions=True,
    )
    for (provider, model_settings), outcome in zip(endpoints, outcomes, strict=True):
        checks.append(
            PreflightCheck(
                name="structured_vision",
                status="failed" if isinstance(outcome, BaseException) else "passed",
                detail=str(outcome) if isinstance(outcome, BaseException) else "结构化视觉探针通过",
                provider=provider,
                model=model_settings.model,
                base_url=model_settings.base_url,
            )
        )
    return checks


def preflight_passed(checks: list[PreflightCheck]) -> bool:
    return bool(checks) and all(check.status == "passed" for check in checks)


def _unique_model_endpoints(
    settings: AgentRuntimeSettings,
) -> list[tuple[str, AgentModelSettings]]:
    candidates: list[tuple[str, AgentModelSettings]] = [
        ("manager", settings.manager),
        ("locator", settings.locator),
        ("referee", settings.referee),
    ]
    candidates.extend(
        (
            provider.name,
            AgentModelSettings(
                api_key=provider.api_key,
                base_url=provider.base_url,
                model=provider.model,
                api_mode=provider.api_mode,
                timeout_seconds=settings.manager.timeout_seconds,
            ),
        )
        for provider in settings.ocr_providers
    )
    unique: dict[tuple[str, str, str], tuple[str, AgentModelSettings]] = {}
    for provider, model_settings in candidates:
        key = (model_settings.base_url.rstrip("/"), model_settings.model, model_settings.api_mode)
        unique.setdefault(key, (provider, model_settings))
    return list(unique.values())


async def _run_concrete_runtime_smoke() -> None:
    runtime = OpenAiDocumentFieldCaptureRuntime(
        prompt_registry=object(),  # 空字段 smoke 不访问这些依赖。
        document_region_planner=object(),
        lossless_region_cropper=object(),
    )
    bundle = await runtime.prepare_document(
        field_plans=[],
        image_bytes=_build_probe_png(),
        image_mime_type="image/png",
        trace_id="preflight",
        debug=False,
    )
    if bundle.prepared_fields or bundle.plan.fields:
        raise RuntimeError("字段采集 smoke 返回了非空结果")


async def _probe_structured_vision(provider: str, settings: AgentModelSettings) -> None:
    client = OpenAiCompatibleVisionModelClient(
        provider_name=f"preflight-{provider}",
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.model,
        api_mode=settings.api_mode,
        timeout_seconds=settings.timeout_seconds,
        max_output_tokens=64,
        structured_output_mode="json_schema",
    )
    response = await client.generate_json(
        VisionModelRequest(
            system_prompt="只按 JSON schema 返回，不要补充说明。",
            user_prompt="识别图片中的单个字符，并把 ok 设为 true。",
            image_bytes=_build_probe_png(),
            image_mime_type="image/png",
            json_schema_name="backlabel_preflight",
            json_schema={
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                    "text": {"type": "string"},
                },
                "required": ["ok", "text"],
                "additionalProperties": False,
            },
            stage_name="eval_preflight",
        )
    )
    payload = json.loads(strip_json_markdown_fences(response.output_text))
    if payload.get("ok") is not True or not isinstance(payload.get("text"), str):
        raise RuntimeError("端点未返回符合 schema 的视觉结果")


def _build_probe_png() -> bytes:
    image = Image.new("RGB", (64, 64), "white")
    ImageDraw.Draw(image).text((24, 20), "A", fill="black")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()

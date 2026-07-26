from __future__ import annotations

import base64
import hashlib
import json
import os
from collections import OrderedDict
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    DocumentCapturePlan,
    DocumentCapturePlanField,
    RegionCandidate,
)
from backlabel_verify_service.data.agent_env_config import agent_detect_max_side, agent_locator_image_detail
from backlabel_verify_service.data.openai_json_compat import ensure_json_prompt_for_dashscope, is_dashscope_base_url
from backlabel_verify_service.data.vision_image_utils import build_preview_image
from backlabel_verify_service.observability.langsmith_tracing import bind_run_metadata, traceable_stage
from backlabel_verify_service.observability.token_usage_collector import record_token_usage
from backlabel_verify_service.domain.models import BoundingBox


class _DetectorPayload(BaseModel):
    candidates: list[dict[str, Any]]


class _DocumentPlannerFieldPayload(BaseModel):
    field_key: str = Field(alias="fieldKey")
    candidates: list[dict[str, Any]]


class _DocumentPlannerPayload(BaseModel):
    fields: list[_DocumentPlannerFieldPayload]

class _OpenAiResponsesVisionRuntime:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        api_mode: str | None = None,
    ) -> None:
        self._api_key = os.getenv("OPENAI_API_KEY", "") if api_key is None else api_key
        self._base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._model = model or os.getenv("OPENAI_MODEL") or "gpt-5.5"
        self._timeout_seconds = timeout_seconds or float(os.getenv("OPENAI_TIMEOUT_SECONDS") or "60")
        self._api_mode = api_mode or os.getenv("AGENT_OPENAI_API_MODE") or os.getenv("OPENAI_API_MODE") or "responses"
        self._disable_thinking = self._resolve_disable_thinking()

    @traceable_stage("field_vision_json", run_type="llm")
    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        image_mime_type: str,
        json_schema_name: str,
        json_schema: dict[str, object],
        image_detail: str = "original",
    ) -> str:
        bind_run_metadata(model=self._model, json_schema_name=json_schema_name, stage_name="field_vision_json")
        # 统一把视觉模型调用收口到这里，便于后续切 base_url / mode / timeout。
        if not self._api_key:
            raise RuntimeError("缺少 AGENT_MANAGER_API_KEY / OPENAI_API_KEY，无法启用字段定位")
        try:
            from openai import APITimeoutError, AsyncOpenAI
        except ImportError as error:
            raise RuntimeError("缺少 openai 依赖，无法启用 agent_vlm_only") from error

        client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout_seconds,
        )
        encoded = base64.b64encode(image_bytes).decode("ascii")
        image_url = f"data:{image_mime_type};base64,{encoded}"
        system_prompt, user_prompt = ensure_json_prompt_for_dashscope(
            base_url=self._base_url,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        try:
            # 兼容两种 OpenAI 接口形态，但对上层保持同一个“返回 JSON 文本”的契约。
            if self._api_mode == "chat_completions":
                request_kwargs: dict[str, object] = {
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": image_url, "detail": image_detail},
                                },
                            ],
                        },
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": json_schema_name,
                            "schema": json_schema,
                            "strict": True,
                        },
                    },
                }
                if self._disable_thinking:
                    request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                completion = await client.chat.completions.create(**request_kwargs)
                self._record_usage(stage_name=json_schema_name, usage=getattr(completion, "usage", None))
                return completion.choices[0].message.content or ""
            response = await client.responses.create(
                model=self._model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": user_prompt},
                            {"type": "input_image", "image_url": image_url, "detail": image_detail},
                        ],
                    },
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": json_schema_name,
                        "schema": json_schema,
                        "strict": True,
                    }
                },
            )
            self._record_usage(stage_name=json_schema_name, usage=getattr(response, "usage", None))
            return response.output_text
        except APITimeoutError as error:
            raise TimeoutError(f"agent_vlm_only 模型请求超时，已等待 {self._timeout_seconds} 秒") from error

    def _record_usage(
        self,
        *,
        stage_name: str,
        usage: object,
        provider_name: str = "field-locator-tool",
    ) -> None:
        if usage is None:
            return
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        if prompt_tokens is None and completion_tokens is None and isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
        bind_run_metadata(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self._model,
        )
        record_token_usage(
            stage_name=stage_name,
            provider_name=provider_name,
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
            model=self._model,
        )

    @traceable_stage("field_vision_json", run_type="llm")
    async def generate_json_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema_name: str,
        json_schema: dict[str, object],
    ) -> str:
        bind_run_metadata(model=self._model, json_schema_name=json_schema_name, stage_name="field_vision_json_text")
        if not self._api_key:
            raise RuntimeError("缺少 AGENT_MANAGER_API_KEY / OPENAI_API_KEY，无法启用字段裁判")
        try:
            from openai import APITimeoutError, AsyncOpenAI
        except ImportError as error:
            raise RuntimeError("缺少 openai 依赖，无法启用 agent_vlm_only") from error

        client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout_seconds,
        )
        system_prompt, user_prompt = ensure_json_prompt_for_dashscope(
            base_url=self._base_url,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        try:
            if self._api_mode == "chat_completions":
                request_kwargs: dict[str, object] = {
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": json_schema_name,
                            "schema": json_schema,
                            "strict": True,
                        },
                    },
                }
                if self._disable_thinking:
                    request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                completion = await client.chat.completions.create(**request_kwargs)
                self._record_usage(
                    stage_name=json_schema_name,
                    usage=getattr(completion, "usage", None),
                    provider_name="field-referee",
                )
                return completion.choices[0].message.content or ""
            response = await client.responses.create(
                model=self._model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "input_text", "text": user_prompt}]},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": json_schema_name,
                        "schema": json_schema,
                        "strict": True,
                    }
                },
            )
            self._record_usage(
                stage_name=json_schema_name,
                usage=getattr(response, "usage", None),
                provider_name="field-referee",
            )
            return response.output_text
        except APITimeoutError as error:
            raise TimeoutError(f"agent_vlm_only 模型请求超时，已等待 {self._timeout_seconds} 秒") from error

    def _resolve_disable_thinking(self) -> bool:
        configured = (os.getenv("AGENT_DISABLE_THINKING") or "").strip().lower()
        if configured in {"1", "true", "yes", "on"}:
            return True
        if configured in {"0", "false", "no", "off"}:
            return False
        return "moonshot.cn" in self._base_url or is_dashscope_base_url(self._base_url)


def _resolve_vision_api_mode(*, base_url: str, configured_mode: str) -> str:
    if is_dashscope_base_url(base_url) and configured_mode == "responses":
        return "chat_completions"
    return configured_mode


def _read_agent_env(prefix: str, suffix: str) -> str:
    value = os.getenv(f"{prefix}_{suffix}", "").strip()
    if value:
        return value
    if prefix == "AGENT_LOCATOR":
        fallback = os.getenv(f"AGENT_MANAGER_{suffix}", "").strip()
        if fallback:
            return fallback
    if prefix == "AGENT_REFEREE":
        fallback = os.getenv(f"AGENT_MANAGER_{suffix}", "").strip()
        if fallback:
            return fallback
    return os.getenv(f"OPENAI_{suffix}", "").strip()


def build_locator_vision_runtime() -> _OpenAiResponsesVisionRuntime:
    base_url = _read_agent_env("AGENT_LOCATOR", "BASE_URL") or "https://api.openai.com/v1"
    api_mode = (
        _read_agent_env("AGENT_LOCATOR", "API_MODE")
        or os.getenv("AGENT_OPENAI_API_MODE")
        or os.getenv("OPENAI_API_MODE")
        or "responses"
    )
    raw_timeout = _read_agent_env("AGENT_LOCATOR", "TIMEOUT_SECONDS")
    timeout_seconds = float(raw_timeout) if raw_timeout else None
    return _OpenAiResponsesVisionRuntime(
        api_key=_read_agent_env("AGENT_LOCATOR", "API_KEY") or None,
        base_url=base_url,
        model=_read_agent_env("AGENT_LOCATOR", "MODEL") or None,
        timeout_seconds=timeout_seconds,
        api_mode=_resolve_vision_api_mode(base_url=base_url, configured_mode=api_mode),
    )


def build_manager_vision_runtime() -> _OpenAiResponsesVisionRuntime:
    # 字段定位与 manager agent 共用 AGENT_MANAGER_*，再回退 OPENAI_*。
    base_url = _read_agent_env("AGENT_MANAGER", "BASE_URL") or "https://api.openai.com/v1"
    api_mode = _read_agent_env("AGENT_MANAGER", "API_MODE") or os.getenv("AGENT_OPENAI_API_MODE") or os.getenv("OPENAI_API_MODE") or "responses"
    raw_timeout = _read_agent_env("AGENT_MANAGER", "TIMEOUT_SECONDS")
    timeout_seconds = float(raw_timeout) if raw_timeout else None
    return _OpenAiResponsesVisionRuntime(
        api_key=_read_agent_env("AGENT_MANAGER", "API_KEY") or None,
        base_url=base_url,
        model=_read_agent_env("AGENT_MANAGER", "MODEL") or None,
        timeout_seconds=timeout_seconds,
        api_mode=_resolve_vision_api_mode(base_url=base_url, configured_mode=api_mode),
    )


def build_referee_vision_runtime() -> _OpenAiResponsesVisionRuntime:
    base_url = _read_agent_env("AGENT_REFEREE", "BASE_URL") or "https://api.openai.com/v1"
    api_mode = _read_agent_env("AGENT_REFEREE", "API_MODE") or os.getenv("AGENT_OPENAI_API_MODE") or os.getenv("OPENAI_API_MODE") or "responses"
    raw_timeout = _read_agent_env("AGENT_REFEREE", "TIMEOUT_SECONDS")
    timeout_seconds = float(raw_timeout) if raw_timeout else None
    return _OpenAiResponsesVisionRuntime(
        api_key=_read_agent_env("AGENT_REFEREE", "API_KEY") or None,
        base_url=base_url,
        model=_read_agent_env("AGENT_REFEREE", "MODEL") or None,
        timeout_seconds=timeout_seconds,
        api_mode=_resolve_vision_api_mode(base_url=base_url, configured_mode=api_mode),
    )


_FIELD_KEY_LOCATION_HINTS: dict[str, str] = {
    "product_type": "定位中文品名/产品类型行，不要框选英文 slogan 或装饰 logo。",
    "nutrition_nrv": "定位营养成分表 NRV 数值列，不要只框列标题 NRV%。",
    "nutrition_value_column": "定位营养成分表数值列，不要框列标题。",
    "nutrition_label_column": "定位营养成分表项目名称列。",
    "nutrition_main_table": "定位完整营养成分表主体区域。",
    "ingredients": "定位完整配料段落，包含配料前缀和致敏原信息。",
    "promo_copy": "定位完整促销/活动文案段落，不要只框标题行。",
    "standard_and_storage": "定位产品标准号、委托方、地址、贮存条件等完整说明块。",
    "shelf_life": "定位保质期与生产日期说明区域。",
    "health_warning": "定位健康警示/饮酒提示文案区域。",
}

_LONG_TEXT_FIELD_KEYS = frozenset({"ingredients", "promo_copy", "standard_and_storage"})


def build_field_location_user_prompt(
    *,
    field_key: str,
    max_candidates: int,
    attempt_index: int,
) -> str:
    lines = [
        f"字段名：{field_key}",
        f"最多返回 {max_candidates} 个候选框。",
        f"当前是第 {attempt_index} 次定位。",
        "所有坐标请返回相对于整张图的 0 到 1 归一化数值。",
    ]
    hint = _FIELD_KEY_LOCATION_HINTS.get(field_key)
    if hint:
        lines.append(hint)
    if field_key in _LONG_TEXT_FIELD_KEYS:
        lines.append("这是长文本字段，候选框必须覆盖完整可见段落。")
    lines.append("rationale 请控制在 20 字以内。")
    return "\n".join(lines)


def build_document_capture_user_prompt(
    *,
    field_plans: list[AgentFieldPlan],
    max_candidates: int,
) -> str:
    lines = [
        "请基于整张包装背标图，一次性返回所有字段的候选区域。",
        f"每个字段最多返回 {max_candidates} 个候选框。",
        "所有坐标请返回相对于整张图的 0 到 1 归一化数值。",
        "只返回候选区域，不返回字段值，不转写文字。",
        "如果某个字段看不清或不存在，也要保留该字段并返回空 candidates。",
        "fields 必须覆盖我给出的全部字段，不要遗漏。",
        "每个字段的 rationale 请控制在 20 字以内。",
        "字段列表与定位提示：",
    ]
    for plan in field_plans:
        hint = _FIELD_KEY_LOCATION_HINTS.get(plan.field_key, "定位最可能包含该字段文本的完整区域。")
        if plan.field_key in _LONG_TEXT_FIELD_KEYS:
            hint = f"{hint} 这是长文本字段，候选框必须覆盖完整可见段落。"
        lines.append(f"- {plan.field_key}: {hint}")
    return "\n".join(lines)


class OpenAiRegionDetector:
    provider_name = "field-locator-tool"
    _PREVIEW_CACHE_MAX_ENTRIES = 8
    _preview_cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()

    def __init__(
        self,
        runtime: _OpenAiResponsesVisionRuntime | None = None,
        *,
        system_prompt: str | None = None,
        detect_max_side: float | None = None,
        image_detail: str | None = None,
    ) -> None:
        self._runtime = runtime or build_locator_vision_runtime()
        self._system_prompt = system_prompt or (
            "你是包装背标区域定位助手。只返回候选框，不返回字段值。请找出最可能包含该字段文本的区域。"
        )
        self._detect_max_side = detect_max_side if detect_max_side is not None else agent_detect_max_side()
        self._image_detail = image_detail if image_detail is not None else agent_locator_image_detail()
        self._prompt_digest = hashlib.sha256(self._system_prompt.encode("utf-8")).hexdigest()

    @property
    def detect_max_side(self) -> float:
        return self._detect_max_side

    @property
    def prompt_digest(self) -> str:
        return self._prompt_digest


class OpenAiDocumentRegionPlanner:
    provider_name = "document-field-capture-planner"
    _PREVIEW_CACHE_MAX_ENTRIES = 8
    _preview_cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()

    def __init__(
        self,
        runtime: _OpenAiResponsesVisionRuntime | None = None,
        *,
        system_prompt: str | None = None,
        detect_max_side: float | None = None,
        image_detail: str | None = None,
    ) -> None:
        self._runtime = runtime or build_locator_vision_runtime()
        self._system_prompt = system_prompt or (
            "你是包装背标整页字段截图规划助手。只返回全部字段的候选框，不返回字段值。"
        )
        self._detect_max_side = detect_max_side if detect_max_side is not None else agent_detect_max_side()
        self._image_detail = image_detail if image_detail is not None else agent_locator_image_detail()
        self._prompt_digest = hashlib.sha256(self._system_prompt.encode("utf-8")).hexdigest()

    @property
    def detect_max_side(self) -> float:
        return self._detect_max_side

    @property
    def prompt_digest(self) -> str:
        return self._prompt_digest

    @traceable_stage("document_field_capture_plan", run_type="tool")
    async def plan(
        self,
        *,
        field_plans: list[AgentFieldPlan],
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
    ) -> DocumentCapturePlan:
        bind_run_metadata(
            field_keys=[plan.field_key for plan in field_plans],
            max_candidates=max_candidates,
        )
        detection_image_bytes, detection_image_mime_type = self._build_detection_preview(
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
        )
        payload_text = await self._runtime.generate_json(
            system_prompt=self._system_prompt,
            user_prompt=build_document_capture_user_prompt(
                field_plans=field_plans,
                max_candidates=max_candidates,
            ),
            image_bytes=detection_image_bytes,
            image_mime_type=detection_image_mime_type,
            json_schema_name="document_field_capture",
            json_schema={
                "type": "object",
                "properties": {
                    "fields": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "fieldKey": {"type": "string"},
                                "candidates": {
                                    "type": "array",
                                    "maxItems": max_candidates,
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "candidateId": {"type": "string"},
                                            "left": {"type": "number"},
                                            "top": {"type": "number"},
                                            "width": {"type": "number"},
                                            "height": {"type": "number"},
                                            "score": {"type": "number"},
                                            "rationale": {"type": "string"},
                                        },
                                        "required": [
                                            "candidateId",
                                            "left",
                                            "top",
                                            "width",
                                            "height",
                                            "score",
                                            "rationale",
                                        ],
                                        "additionalProperties": False,
                                    },
                                },
                            },
                            "required": ["fieldKey", "candidates"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["fields"],
                "additionalProperties": False,
            },
            image_detail=self._image_detail,
        )
        try:
            payload = _DocumentPlannerPayload.model_validate(json.loads(payload_text))
        except (json.JSONDecodeError, ValidationError) as error:
            raise RuntimeError(f"整页字段截图规划结果不合法: {error}") from error

        fields_by_key: dict[str, list[RegionCandidate]] = {plan.field_key: [] for plan in field_plans}
        for field_payload in payload.fields:
            if field_payload.field_key not in fields_by_key:
                continue
            fields_by_key[field_payload.field_key] = [
                RegionCandidate(
                    candidate_id=str(item["candidateId"]),
                    bounding_box=BoundingBox(
                        left=float(item["left"]),
                        top=float(item["top"]),
                        width=float(item["width"]),
                        height=float(item["height"]),
                    ),
                    score=float(item["score"]),
                    rationale=str(item["rationale"]),
                )
                for item in field_payload.candidates[:max_candidates]
            ]
        return DocumentCapturePlan(
            fields=[
                DocumentCapturePlanField(field_key=plan.field_key, candidates=fields_by_key[plan.field_key])
                for plan in field_plans
            ]
        )

    def _build_detection_preview(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
    ) -> tuple[bytes, str]:
        cache_key = f"{hashlib.sha256(image_bytes).hexdigest()}:{self._detect_max_side}"
        cached = self._preview_cache.get(cache_key)
        if cached is not None:
            self._preview_cache.move_to_end(cache_key)
            return cached
        preview = build_preview_image(
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            max_side=self._detect_max_side,
        )
        self._preview_cache[cache_key] = preview
        if len(self._preview_cache) > self._PREVIEW_CACHE_MAX_ENTRIES:
            self._preview_cache.popitem(last=False)
        return preview

    @traceable_stage("field_region_detect", run_type="tool")
    async def detect(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
        attempt_index: int,
    ) -> list[RegionCandidate]:
        bind_run_metadata(
            field_key=field_plan.field_key,
            max_candidates=max_candidates,
            attempt_index=attempt_index,
        )
        # 区域检测阶段严格只产出候选框，不允许在这里泄漏字段最终值。
        detection_image_bytes, detection_image_mime_type = self._build_detection_preview(
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
        )
        payload_text = await self._runtime.generate_json(
            system_prompt=self._system_prompt,
            user_prompt=build_field_location_user_prompt(
                field_key=field_plan.field_key,
                max_candidates=max_candidates,
                attempt_index=attempt_index,
            ),
            image_bytes=detection_image_bytes,
            image_mime_type=detection_image_mime_type,
            json_schema_name="region_detection",
            json_schema={
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "maxItems": max_candidates,
                        "items": {
                            "type": "object",
                            "properties": {
                                "candidateId": {"type": "string"},
                                "left": {"type": "number"},
                                "top": {"type": "number"},
                                "width": {"type": "number"},
                                "height": {"type": "number"},
                                "score": {"type": "number"},
                                "rationale": {"type": "string"},
                            },
                            "required": ["candidateId", "left", "top", "width", "height", "score", "rationale"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["candidates"],
                "additionalProperties": False,
            },
            image_detail=self._image_detail,
        )
        try:
            payload = _DetectorPayload.model_validate(json.loads(payload_text))
        except (json.JSONDecodeError, ValidationError) as error:
            raise RuntimeError(f"区域定位结果不合法: {error}") from error
        return [
            RegionCandidate(
                candidate_id=str(item["candidateId"]),
                bounding_box=BoundingBox(
                    left=float(item["left"]),
                    top=float(item["top"]),
                    width=float(item["width"]),
                    height=float(item["height"]),
                ),
                score=float(item["score"]),
                rationale=str(item["rationale"]),
            )
            for item in payload.candidates
        ]

    def _build_detection_preview(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
    ) -> tuple[bytes, str]:
        cache_key = f"{hashlib.sha256(image_bytes).hexdigest()}:{self._detect_max_side}"
        cached = self._preview_cache.get(cache_key)
        if cached is not None:
            self._preview_cache.move_to_end(cache_key)
            return cached
        preview = build_preview_image(
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            max_side=self._detect_max_side,
        )
        self._preview_cache[cache_key] = preview
        if len(self._preview_cache) > self._PREVIEW_CACHE_MAX_ENTRIES:
            self._preview_cache.popitem(last=False)
        return preview

    @property
    def prompt_digest(self) -> str:
        return self._prompt_digest

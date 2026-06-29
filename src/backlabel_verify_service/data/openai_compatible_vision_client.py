from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import httpx

from backlabel_verify_service.application.models import VisionModelRequest, VisionModelResponse
from backlabel_verify_service.data.agent_env_config import agent_ocr_crop_max_side, agent_ocr_max_output_tokens, resolve_ocr_image_detail
from backlabel_verify_service.data.openai_json_compat import ensure_json_prompt_for_dashscope
from backlabel_verify_service.data.vision_image_utils import build_preview_image
from backlabel_verify_service.observability.langsmith_tracing import bind_run_metadata, traceable_stage
from backlabel_verify_service.observability.token_usage_collector import record_token_usage

logger = logging.getLogger(__name__)


class OpenAiCompatibleVisionModelClient:
    # 统一承接 OpenAI 兼容协议模型，后续切 Kimi、Moonshot 或本地代理时只改这里。
    provider_name = "openai-compatible-vision-client"

    def __init__(
        self,
        *,
        provider_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_output_tokens: int | None = None,
        api_mode: str | None = None,
        image_input_mode: str | None = None,
        image_url_base: str | None = None,
        image_url_directory: str | None = None,
    ) -> None:
        self.provider_name = provider_name or self.provider_name
        # 显式传入空串时，说明上层要阻断对 OPENAI_* 环境变量的回退。
        self._api_key = os.getenv("OPENAI_API_KEY", "") if api_key is None else api_key
        self._base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._model = model or os.getenv("OPENAI_DEFAULT_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-5.5"
        self._timeout_seconds = self._resolve_timeout_seconds(timeout_seconds)
        self._max_output_tokens = (
            max_output_tokens if max_output_tokens is not None else agent_ocr_max_output_tokens()
        )
        self._ocr_crop_max_side = agent_ocr_crop_max_side()
        self._api_mode = api_mode or os.getenv("OPENAI_API_MODE") or "responses"
        self._image_input_mode = image_input_mode or os.getenv("OPENAI_IMAGE_INPUT_MODE") or "data_url"
        self._image_url_base = (image_url_base or os.getenv("OPENAI_IMAGE_URL_BASE") or "").rstrip("/")
        self._image_url_directory = image_url_directory or os.getenv("OPENAI_IMAGE_URL_DIRECTORY") or ""

    @traceable_stage("provider_ocr", run_type="llm")
    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        bind_run_metadata(provider_name=self.provider_name, model=self._model, stage_name="provider_ocr")
        if not self._api_key:
            raise RuntimeError("缺少 OPENAI_API_KEY，无法启用视觉模型")
        ocr_image_bytes, ocr_image_mime_type = build_preview_image(
            image_bytes=request.image_bytes,
            image_mime_type=request.image_mime_type,
            max_side=self._ocr_crop_max_side,
        )
        image_detail = resolve_ocr_image_detail(request.field_key)
        image_input = self._build_image_input(
            image_bytes=ocr_image_bytes,
            image_mime_type=ocr_image_mime_type,
            detail=image_detail,
        )
        if self._api_mode == "chat_completions":
            payload = self._build_chat_completions_payload(request=request, image_input=image_input)
            endpoint = "/chat/completions"
            extractor = self._extract_chat_completion_text
        elif self._api_mode == "responses":
            payload = self._build_responses_payload(request=request, image_input=image_input)
            endpoint = "/responses"
            extractor = self._extract_output_text
        else:
            raise RuntimeError(f"不支持的 OpenAI 接口模式: {self._api_mode}")

        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.post(
                    f"{self._base_url}{endpoint}",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.TimeoutException as error:
            raise TimeoutError(f"视觉模型请求超时，已等待 {self._timeout_seconds} 秒") from error
        response.raise_for_status()
        response_payload = response.json()
        output_text = extractor(response_payload)
        prompt_tokens, completion_tokens = self._extract_usage_tokens(response_payload)
        bind_run_metadata(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self._model,
            provider_name=self.provider_name,
        )
        record_token_usage(
            stage_name="provider_ocr",
            provider_name=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self._model,
        )
        self._log_provider_output(
            endpoint=endpoint,
            status_code=response.status_code,
            request_id=response.headers.get("x-request-id"),
            output_text=output_text,
        )
        return VisionModelResponse(
            output_text=output_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _resolve_timeout_seconds(self, configured_timeout: float | None) -> float:
        if configured_timeout is not None:
            return configured_timeout
        raw_timeout = os.getenv("OPENAI_TIMEOUT_SECONDS")
        if not raw_timeout:
            return 60.0
        try:
            return float(raw_timeout)
        except ValueError:
            return 60.0

    def _build_responses_payload(
        self,
        *,
        request: VisionModelRequest,
        image_input: dict[str, str],
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self._model,
            "input": [
                {
                    "role": "system",
                    "content": request.system_prompt,
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": request.user_prompt,
                        },
                        {
                            "type": "input_image",
                            **image_input,
                        },
                    ],
                },
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": request.json_schema_name,
                    "schema": request.json_schema,
                    "strict": True,
                }
            },
        }
        if self._max_output_tokens is not None:
            payload["max_output_tokens"] = self._max_output_tokens
        return payload

    def _build_chat_completions_payload(
        self,
        *,
        request: VisionModelRequest,
        image_input: dict[str, str],
    ) -> dict[str, object]:
        system_prompt, user_prompt = ensure_json_prompt_for_dashscope(
            base_url=self._base_url,
            system_prompt=request.system_prompt,
            user_prompt=request.user_prompt,
        )
        image_payload: dict[str, str] = {"url": image_input["image_url"]}
        if image_input.get("detail"):
            image_payload["detail"] = image_input["detail"]
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": image_payload,
                        },
                    ],
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": request.json_schema_name,
                    "schema": request.json_schema,
                    "strict": True,
                },
            },
        }
        if self._max_output_tokens is not None:
            payload["max_tokens"] = self._max_output_tokens
        return payload

    def _build_image_input(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        detail: str = "original",
    ) -> dict[str, str]:
        if self._image_input_mode == "url":
            return {
                "image_url": self._persist_image_and_build_url(image_bytes),
                "detail": detail,
            }
        if self._image_input_mode != "data_url":
            raise RuntimeError(f"不支持的图片输入模式: {self._image_input_mode}")
        encoded = base64.b64encode(image_bytes).decode("ascii")
        return {
            "image_url": f"data:{image_mime_type};base64,{encoded}",
            "detail": detail,
        }

    def _persist_image_and_build_url(self, image_bytes: bytes) -> str:
        if not self._image_url_base:
            raise RuntimeError("图片 URL 模式缺少 OPENAI_IMAGE_URL_BASE")
        if not self._image_url_directory:
            raise RuntimeError("图片 URL 模式缺少 OPENAI_IMAGE_URL_DIRECTORY")
        target_directory = Path(self._image_url_directory)
        target_directory.mkdir(parents=True, exist_ok=True)
        filename = f"openai-vision-{uuid4().hex}.png"
        target_path = target_directory / filename
        target_path.write_bytes(image_bytes)
        return f"{self._image_url_base}/{filename}"

    def _extract_output_text(self, payload: dict[str, object]) -> str:
        for item in payload.get("output", []):
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []):
                if not isinstance(content, dict):
                    continue
                if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                    return content["text"]
        raise RuntimeError("OpenAI 响应里没有 output_text")

    def _extract_chat_completion_text(self, payload: dict[str, object]) -> str:
        for item in payload.get("choices", []):
            if not isinstance(item, dict):
                continue
            message = item.get("message")
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                return content
        raise RuntimeError("OpenAI chat.completions 响应里没有 message.content")

    def _extract_usage_tokens(self, payload: dict[str, object]) -> tuple[int | None, int | None]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None, None
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        return (
            int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            int(completion_tokens) if isinstance(completion_tokens, int) else None,
        )

    def _log_provider_output(
        self,
        *,
        endpoint: str,
        status_code: int,
        request_id: str | None,
        output_text: str,
    ) -> None:
        if not self.provider_name.startswith("vllm"):
            return
        logger.info(
            "vllm_output provider=%s model=%s endpoint=%s status_code=%s request_id=%s output_text=%s",
            self.provider_name,
            self._model,
            endpoint,
            status_code,
            request_id or "",
            output_text,
        )

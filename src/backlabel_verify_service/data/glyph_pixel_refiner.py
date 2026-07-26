from __future__ import annotations

from backlabel_verify_service.application.models import (
    GlyphRefineResult,
    GlyphWindow,
    VisionModelRequest,
)
from backlabel_verify_service.application.ports import (
    GlyphPixelRefiner,
    VisionModelClient,
)
from backlabel_verify_service.data.cached_vision_model_client import (
    CachedVisionModelClient,
)
from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)


class OpenAiCompatibleGlyphPixelRefiner:
    def __init__(
        self,
        *,
        provider_name: str,
        api_key: str,
        base_url: str,
        model: str,
        api_mode: str,
        timeout_seconds: float,
        system_prompt: str,
    ) -> None:
        self.provider_name = provider_name
        self._system_prompt = system_prompt
        self._client = OpenAiCompatibleVisionModelClient(
            provider_name=provider_name,
            api_key=api_key,
            base_url=base_url,
            model=model,
            api_mode=api_mode,
            timeout_seconds=timeout_seconds,
        )

    async def refine(
        self,
        *,
        field_key: str,
        glyph_window: GlyphWindow,
        candidate_chars: list[str],
        trace_id: str,
        provider_name: str,
    ) -> GlyphRefineResult:
        del trace_id, provider_name
        response = await self._client.generate_json(
            VisionModelRequest(
                system_prompt=self._system_prompt,
                user_prompt=(
                    f"字段名：{field_key}\n"
                    f"当前字符：{glyph_window.character}\n"
                    f"候选字符：{', '.join(candidate_chars)}\n"
                    "只根据像素形状判断，不要根据单词或常识脑补。"
                ),
                image_bytes=glyph_window.image_bytes,
                image_mime_type=glyph_window.image_mime_type,
                json_schema_name="field_pixel_refine_decision",
                json_schema={
                    "type": "object",
                    "properties": {
                        "resolvedChar": {"type": "string"},
                        "confidence": {"type": "number"},
                        "rationale": {"type": "string"},
                    },
                    "required": ["resolvedChar", "confidence", "rationale"],
                    "additionalProperties": False,
                },
                field_key=field_key,
                stage_name="field_pixel_refine_decision",
            )
        )
        payload = self._parse_response(response.output_text)
        return GlyphRefineResult(
            resolved_char=payload["resolvedChar"][:1] or None,
            confidence=float(payload["confidence"]),
            rationale=str(payload["rationale"]),
            candidate_chars=candidate_chars,
        )

    def _parse_response(self, payload_text: str) -> dict[str, object]:
        import json

        payload = json.loads(payload_text)
        return {
            "resolvedChar": str(payload.get("resolvedChar") or ""),
            "confidence": float(payload.get("confidence") or 0.0),
            "rationale": str(payload.get("rationale") or ""),
        }


def build_glyph_pixel_refiner_for_client(
    *,
    client: VisionModelClient,
    system_prompt: str,
) -> GlyphPixelRefiner | None:
    resolved_client = client
    if isinstance(client, CachedVisionModelClient):
        resolved_client = client.inner
    if not isinstance(resolved_client, OpenAiCompatibleVisionModelClient):
        return None
    if resolved_client.api_mode != "chat_completions":
        return None
    return OpenAiCompatibleGlyphPixelRefiner(
        provider_name=client.provider_name,
        api_key=resolved_client.api_key,
        base_url=resolved_client.base_url,
        model=resolved_client.model,
        api_mode=resolved_client.api_mode,
        timeout_seconds=resolved_client.timeout_seconds,
        system_prompt=system_prompt,
    )

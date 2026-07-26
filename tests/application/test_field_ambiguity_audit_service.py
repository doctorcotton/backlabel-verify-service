from __future__ import annotations

import io

from PIL import Image

from backlabel_verify_service.application.field_ambiguity_audit_service import (
    FieldAmbiguityAuditService,
)
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    GlyphRefineResult,
    GlyphWindow,
    TokenLogprob,
    TokenLogprobCandidate,
)


class _StubGlyphWindowLocalizer:
    provider_name = "stub-glyph-window-localizer"

    async def localize(
        self,
        *,
        text: str,
        image_bytes: bytes,
        image_mime_type: str,
        target_indexes: list[int],
        padding_px: int,
    ) -> list[GlyphWindow]:
        del text, image_bytes, image_mime_type, padding_px
        return [
            GlyphWindow(
                char_index=index,
                character="0",
                image_bytes=_build_png_bytes(),
                image_mime_type="image/png",
                left_px=10,
                top_px=5,
                width_px=20,
                height_px=20,
                segmentation_mode="projection",
            )
            for index in target_indexes
        ]


class _StubGlyphPixelRefiner:
    provider_name = "stub-glyph-pixel-refiner"

    def __init__(self, resolved_char: str, confidence: float) -> None:
        self._resolved_char = resolved_char
        self._confidence = confidence

    async def refine(
        self,
        *,
        field_key: str,
        glyph_window: GlyphWindow,
        candidate_chars: list[str],
        trace_id: str,
        provider_name: str,
    ) -> GlyphRefineResult:
        del field_key, glyph_window, candidate_chars, trace_id, provider_name
        return GlyphRefineResult(
            resolved_char=self._resolved_char,
            confidence=self._confidence,
            rationale="像素更像字母 O",
        )


async def test_field_ambiguity_audit_service_only_refines_configured_confusion_pairs() -> None:
    service = FieldAmbiguityAuditService(
        glyph_window_localizer=_StubGlyphWindowLocalizer(),
        confusion_sets=["0O", "1Il"],
        margin_threshold=0.2,
        max_calls_per_field=3,
        enabled=True,
    )

    result, metrics = await service.audit_provider_result(
        field_plan=AgentFieldPlan(field_key="serial_code"),
        provider_name="vllm_a",
        text="A0B1",
        confidence=0.88,
        rationale="原始识别",
        normalized_text="A0B1",
        token_logprobs=[
            TokenLogprob(
                token="0",
                logprob=-0.69,
                top_candidates=[
                    TokenLogprobCandidate(token="O", logprob=-0.71),
                    TokenLogprobCandidate(token="0", logprob=-0.69),
                ],
            ),
            TokenLogprob(
                token="1",
                logprob=-0.01,
                top_candidates=[
                    TokenLogprobCandidate(token="1", logprob=-0.01),
                    TokenLogprobCandidate(token="I", logprob=-8.0),
                ],
            ),
        ],
        supports_logprobs=True,
        image_bytes=_build_png_bytes(),
        image_mime_type="image/png",
        trace_id="trace-audit-1",
        refiner=_StubGlyphPixelRefiner(resolved_char="O", confidence=0.91),
    )

    assert result.raw_text == "A0B1"
    assert result.text == "A0B1"
    assert len(result.audit_flags) == 1
    assert result.audit_flags[0]["charIndex"] == 1
    assert result.pixel_refine_events[0]["action"] == "suggested"
    assert result.pixel_refine_events[0]["suggestedChar"] == "O"
    assert result.pixel_refine_events[0]["localizationReliability"] == "HEURISTIC"
    assert result.unresolved_ambiguities == ["0O@1"]
    assert {metric.stage_name for metric in metrics} == {
        "field_provider_uncertainty_scan",
        "field_pixel_refine_crop",
        "field_pixel_refine_decision",
    }


async def test_field_ambiguity_audit_service_skips_high_margin_characters() -> None:
    service = FieldAmbiguityAuditService(
        glyph_window_localizer=_StubGlyphWindowLocalizer(),
        confusion_sets=["0O"],
        margin_threshold=0.2,
        enabled=True,
    )

    result, metrics = await service.audit_provider_result(
        field_plan=AgentFieldPlan(field_key="serial_code"),
        provider_name="vllm_a",
        text="A0B1",
        confidence=0.88,
        rationale="原始识别",
        normalized_text="A0B1",
        token_logprobs=[
            TokenLogprob(
                token="0",
                logprob=-0.01,
                top_candidates=[
                    TokenLogprobCandidate(token="0", logprob=-0.01),
                    TokenLogprobCandidate(token="O", logprob=-5.0),
                ],
            )
        ],
        supports_logprobs=True,
        image_bytes=_build_png_bytes(),
        image_mime_type="image/png",
        trace_id="trace-audit-2",
        refiner=_StubGlyphPixelRefiner(resolved_char="O", confidence=0.91),
    )

    assert result.text == "A0B1"
    assert result.audit_flags == []
    assert len(metrics) == 1
    assert metrics[0].stage_name == "field_provider_uncertainty_scan"


def _build_png_bytes() -> bytes:
    image = Image.new("L", (48, 24), color=255)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()

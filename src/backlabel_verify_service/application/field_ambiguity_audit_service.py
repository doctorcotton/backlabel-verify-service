from __future__ import annotations

import math
from time import perf_counter

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    GlyphWindowReliability,
    ProviderRegionOcrResult,
    TokenLogprob,
)
from backlabel_verify_service.application.ports import GlyphPixelRefiner, GlyphWindowLocalizer


class FieldAmbiguityAuditService:
    def __init__(
        self,
        *,
        glyph_window_localizer: GlyphWindowLocalizer,
        margin_threshold: float | None = None,
        confusion_sets: list[str] | None = None,
        padding_px: int | None = None,
        max_calls_per_field: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self._glyph_window_localizer = glyph_window_localizer
        self._margin_threshold = margin_threshold if margin_threshold is not None else 0.2
        self._confusion_sets = confusion_sets or [
            "0O", "o0", "1Il", "5S", "2Z", "8B", "己已巳", "未末", "口囗", "，,", "：:", "；;", "（）()",
        ]
        self._padding_px = padding_px if padding_px is not None else 16
        self._max_calls_per_field = max_calls_per_field if max_calls_per_field is not None else 6
        self._enabled = True if enabled is None else enabled

    async def audit_provider_result(
        self,
        *,
        field_plan: AgentFieldPlan,
        provider_name: str,
        text: str,
        confidence: float,
        rationale: str,
        normalized_text: str,
        token_logprobs: list[TokenLogprob],
        supports_logprobs: bool,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        refiner: GlyphPixelRefiner | None,
        provider_tier: str = "unknown",
        circuit_state: str = "unavailable",
        provider_inflight: int = 0,
        provider_wait_timeout_count: int = 0,
        provider_wait_ms: float = 0.0,
    ) -> tuple[ProviderRegionOcrResult, list[dict[str, object]]]:
        metric_payloads: list[dict[str, object]] = []
        scan_started_at = perf_counter()
        flags = self._collect_flags(text=text, token_logprobs=token_logprobs) if self._enabled and supports_logprobs else []
        scan_status = "succeeded"
        if not self._enabled:
            scan_status = "skipped"
        elif not supports_logprobs:
            scan_status = "skipped"
        metric_payloads.append(
            self._metric_payload(
                stage_name="field_provider_uncertainty_scan",
                provider_name=provider_name,
                status=scan_status,
                duration_ms=(perf_counter() - scan_started_at) * 1000,
                block_id=field_plan.field_key,
            )
        )
        base_result = ProviderRegionOcrResult(
            provider_name=provider_name,
            text=text,
            confidence=confidence,
            rationale=rationale,
            normalized_text=normalized_text,
            raw_text=text,
            audit_flags=flags,
            provider_tier=provider_tier,
            circuit_state=circuit_state,
            provider_inflight=provider_inflight,
            provider_wait_timeout_count=provider_wait_timeout_count,
            provider_wait_ms=provider_wait_ms,
        )
        if not flags or refiner is None:
            if flags and refiner is None:
                unresolved = [self._format_unresolved_item(flag) for flag in flags]
                return self._replace_result(base_result, unresolved_ambiguities=unresolved), metric_payloads
            return base_result, metric_payloads

        target_indexes = [int(flag["charIndex"]) for flag in flags[: self._max_calls_per_field]]
        crop_started_at = perf_counter()
        glyph_windows = await self._glyph_window_localizer.localize(
            text=text,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            target_indexes=target_indexes,
            padding_px=self._padding_px,
        )
        metric_payloads.append(
            self._metric_payload(
                stage_name="field_pixel_refine_crop",
                provider_name=self._glyph_window_localizer.provider_name,
                status="succeeded",
                duration_ms=(perf_counter() - crop_started_at) * 1000,
                block_id=field_plan.field_key,
            )
        )
        windows_by_index = {window.char_index: window for window in glyph_windows}
        pixel_refine_events: list[dict[str, object]] = []
        unresolved_ambiguities: list[str] = []
        for round_index, flag in enumerate(flags, start=1):
            char_index = int(flag["charIndex"])
            original_char = text[char_index]
            if round_index > self._max_calls_per_field:
                pixel_refine_events.append(
                    self._build_event(
                        flag=flag,
                        original_char=original_char,
                        resolved_char=original_char,
                        confidence=None,
                        rationale="budget_exhausted",
                        action="skipped_budget",
                        segmentation_mode="budget_skip",
                        reliability=GlyphWindowReliability.UNRESOLVED,
                    )
                )
                unresolved_ambiguities.append(self._format_unresolved_item(flag))
                continue
            glyph_window = windows_by_index.get(char_index)
            if glyph_window is None:
                pixel_refine_events.append(
                    self._build_event(
                        flag=flag,
                        original_char=original_char,
                        resolved_char=original_char,
                        confidence=None,
                        rationale="glyph_window_missing",
                        action="localize_miss",
                        segmentation_mode="localize_miss",
                        reliability=GlyphWindowReliability.UNRESOLVED,
                    )
                )
                unresolved_ambiguities.append(self._format_unresolved_item(flag))
                continue
            refine_started_at = perf_counter()
            refine_result = await refiner.refine(
                field_key=field_plan.field_key,
                glyph_window=glyph_window,
                candidate_chars=list(flag["candidateChars"]),
                trace_id=trace_id,
                provider_name=provider_name,
            )
            metric_payloads.append(
                self._metric_payload(
                    stage_name="field_pixel_refine_decision",
                    provider_name=refiner.provider_name,
                    status="succeeded",
                    duration_ms=(perf_counter() - refine_started_at) * 1000,
                    block_id=field_plan.field_key,
                    round_index=round_index,
                )
            )
            event_action = "unresolved"
            resolved_char = original_char
            if (
                refine_result.resolved_char is not None
                and refine_result.resolved_char in flag["candidateChars"]
                and refine_result.confidence > float(flag["margin"])
            ):
                resolved_char = refine_result.resolved_char
                # 单次模型判断只能给建议，不能覆盖最终识别文本。
                event_action = "suggested"
            unresolved_ambiguities.append(self._format_unresolved_item(flag))
            pixel_refine_events.append(
                self._build_event(
                    flag=flag,
                    original_char=original_char,
                    resolved_char=resolved_char,
                    confidence=refine_result.confidence,
                    rationale=refine_result.rationale,
                    action=event_action,
                    segmentation_mode=glyph_window.segmentation_mode,
                    reliability=glyph_window.reliability,
                )
            )
        return self._replace_result(
            base_result,
            pixel_refine_events=pixel_refine_events,
            unresolved_ambiguities=unresolved_ambiguities,
        ), metric_payloads

    def _collect_flags(self, *, text: str, token_logprobs: list[TokenLogprob]) -> list[dict[str, object]]:
        if not text.strip() or not token_logprobs:
            return []
        flags_by_index: dict[int, dict[str, object]] = {}
        for group in self._confusion_sets:
            direct_candidates = self._collect_direct_candidates(token_logprobs=token_logprobs, group=group)
            self._assign_direct_candidates(text=text, group=group, candidates=direct_candidates, flags_by_index=flags_by_index)
            if (
                not direct_candidates
                and group.isascii()
                and self._is_ascii_dominant(text)
                and self._should_mark_ascii_run(token_logprobs=token_logprobs, group=group)
            ):
                self._mark_ascii_run(text=text, group=group, flags_by_index=flags_by_index)
        return [flags_by_index[index] for index in sorted(flags_by_index)]

    def _collect_direct_candidates(
        self,
        *,
        token_logprobs: list[TokenLogprob],
        group: str,
    ) -> list[dict[str, object]]:
        candidates: list[dict[str, object]] = []
        for item in token_logprobs:
            ranking = self._top_candidates(item)
            if len(ranking) < 2:
                continue
            top_one = ranking[0]
            top_two = ranking[1]
            if len(top_one["token"]) != 1 or len(top_two["token"]) != 1:
                continue
            if top_one["token"] not in group or top_two["token"] not in group:
                continue
            margin = self._probability_margin(top_one["logprob"], top_two["logprob"])
            if margin >= self._margin_threshold:
                continue
            candidates.append(
                {
                    "observedChar": top_one["token"],
                    "candidateChars": self._ordered_unique_chars([top_one["token"], top_two["token"], *list(group)]),
                    "margin": margin,
                    "group": group,
                    "topCandidates": [
                        {
                            "token": top_one["token"],
                            "probability": self._probability(top_one["logprob"]),
                        },
                        {
                            "token": top_two["token"],
                            "probability": self._probability(top_two["logprob"]),
                        },
                    ],
                }
            )
        return candidates

    def _assign_direct_candidates(
        self,
        *,
        text: str,
        group: str,
        candidates: list[dict[str, object]],
        flags_by_index: dict[int, dict[str, object]],
    ) -> None:
        used_indexes: set[int] = set(flags_by_index)
        eligible_indexes = [index for index, char in enumerate(text) if char in group]
        for candidate in candidates:
            observed_char = str(candidate["observedChar"])
            selected_index = next(
                (
                    index
                    for index in eligible_indexes
                    if index not in used_indexes and text[index] == observed_char
                ),
                None,
            )
            if selected_index is None:
                selected_index = next((index for index in eligible_indexes if index not in used_indexes), None)
            if selected_index is None:
                continue
            used_indexes.add(selected_index)
            flags_by_index[selected_index] = {
                **candidate,
                "charIndex": selected_index,
                "observedChar": text[selected_index],
                "flagType": "direct_margin",
            }

    def _mark_ascii_run(
        self,
        *,
        text: str,
        group: str,
        flags_by_index: dict[int, dict[str, object]],
    ) -> None:
        for index, char in enumerate(text):
            if char not in group or index in flags_by_index:
                continue
            flags_by_index[index] = {
                "charIndex": index,
                "observedChar": char,
                "candidateChars": self._ordered_unique_chars(list(group)),
                "margin": self._margin_threshold,
                "group": group,
                "flagType": "ascii_run",
                "topCandidates": [],
            }

    def _should_mark_ascii_run(self, *, token_logprobs: list[TokenLogprob], group: str) -> bool:
        for item in token_logprobs:
            ranking = self._top_candidates(item)
            if len(ranking) < 2:
                continue
            top_one = ranking[0]
            top_two = ranking[1]
            margin = self._probability_margin(top_one["logprob"], top_two["logprob"])
            if margin >= self._margin_threshold:
                continue
            token_values = [str(top_one["token"]), str(top_two["token"]), item.token]
            if not any(any(character in group for character in value) for value in token_values):
                continue
            if any(len(value) > 1 for value in token_values):
                return True
        return False

    def _top_candidates(self, item: TokenLogprob) -> list[dict[str, object]]:
        ranking = [{"token": item.token, "logprob": item.logprob}]
        ranking.extend({"token": candidate.token, "logprob": candidate.logprob} for candidate in item.top_candidates)
        unique: list[dict[str, object]] = []
        seen: set[str] = set()
        for candidate in ranking:
            token = str(candidate["token"])
            if token in seen:
                continue
            seen.add(token)
            unique.append(candidate)
        return unique

    def _probability_margin(self, first: float | None, second: float | None) -> float:
        first_probability = self._probability(first)
        second_probability = self._probability(second)
        if first_probability is None or second_probability is None:
            return 1.0
        return abs(first_probability - second_probability)

    def _probability(self, logprob: float | None) -> float | None:
        if logprob is None:
            return None
        try:
            return math.exp(logprob)
        except OverflowError:
            return None

    def _is_ascii_dominant(self, text: str) -> bool:
        visible = [character for character in text if not character.isspace()]
        if not visible:
            return False
        ascii_count = sum(1 for character in visible if character.isascii())
        return ascii_count / len(visible) >= 0.8 and "\n" not in text

    def _ordered_unique_chars(self, values: list[str]) -> list[str]:
        items: list[str] = []
        seen: set[str] = set()
        for value in values:
            if len(value) != 1 or value in seen:
                continue
            seen.add(value)
            items.append(value)
        return items

    def _build_event(
        self,
        *,
        flag: dict[str, object],
        original_char: str,
        resolved_char: str,
        confidence: float | None,
        rationale: str,
        action: str,
        segmentation_mode: str,
        reliability: GlyphWindowReliability,
    ) -> dict[str, object]:
        return {
            "charIndex": int(flag["charIndex"]),
            "group": flag["group"],
            "originalChar": original_char,
            "resolvedChar": resolved_char,
            "candidateChars": list(flag["candidateChars"]),
            "margin": float(flag["margin"]),
            "confidence": confidence,
            "rationale": rationale,
            "action": action,
            "flagType": flag["flagType"],
            "topCandidates": list(flag.get("topCandidates") or []),
            "segmentationMode": segmentation_mode,
            "localizationReliability": reliability.value,
            "suggestedChar": resolved_char if action == "suggested" else None,
        }

    def _format_unresolved_item(self, flag: dict[str, object]) -> str:
        return f"{flag['group']}@{flag['charIndex']}"

    def _replace_result(
        self,
        result: ProviderRegionOcrResult,
        *,
        text: str | None = None,
        normalized_text: str | None = None,
        pixel_refine_events: list[dict[str, object]] | None = None,
        unresolved_ambiguities: list[str] | None = None,
    ) -> ProviderRegionOcrResult:
        return ProviderRegionOcrResult(
            provider_name=result.provider_name,
            text=result.text if text is None else text,
            confidence=result.confidence,
            rationale=result.rationale,
            normalized_text=result.normalized_text if normalized_text is None else normalized_text,
            error_message=result.error_message,
            raw_text=result.raw_text,
            audit_flags=result.audit_flags,
            pixel_refine_events=result.pixel_refine_events if pixel_refine_events is None else pixel_refine_events,
            unresolved_ambiguities=result.unresolved_ambiguities
            if unresolved_ambiguities is None
            else unresolved_ambiguities,
            provider_tier=result.provider_tier,
            circuit_state=result.circuit_state,
            provider_inflight=result.provider_inflight,
            provider_wait_timeout_count=result.provider_wait_timeout_count,
            provider_wait_ms=result.provider_wait_ms,
        )

    def _metric_payload(
        self,
        *,
        stage_name: str,
        provider_name: str,
        status: str,
        duration_ms: float,
        block_id: str | None = None,
        round_index: int | None = None,
    ) -> dict[str, object]:
        return {
            "stage_name": stage_name,
            "provider_name": provider_name,
            "status": status,
            "duration_ms": duration_ms,
            "block_id": block_id,
            "round_index": round_index,
            "prompt_tokens": None,
            "completion_tokens": None,
        }

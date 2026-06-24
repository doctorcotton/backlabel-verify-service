from __future__ import annotations

from backlabel_verify_service.domain.models import (
    CanonicalExtractionItem,
    ExpectedField,
    ExpectedFieldInput,
    PipelineProfile,
    TranscriptionResult,
)


class BlockVerificationInputAssembler:
    # 块级主链只做显式映射：字段键必须和 block_id / block_type 明确对齐，禁止再做模糊猜测。
    def resolve_expected_fields(self, expected_fields: list[ExpectedFieldInput]) -> list[ExpectedField]:
        return [
            ExpectedField(
                field_key=item.field_key,
                expected_text=item.expected_text,
                comparison_rule=item.comparison_rule,
                review_confidence_threshold=item.review_confidence_threshold,
            )
            for item in expected_fields
            if item.required
        ]

    def assemble(
        self,
        *,
        transcription_result: TranscriptionResult,
        expected_fields: list[ExpectedField],
        pipeline_profile: PipelineProfile,
    ) -> list[CanonicalExtractionItem]:
        extraction_items: list[CanonicalExtractionItem] = []
        for expected_field in expected_fields:
            matched_block = self._match_block(
                field_key=expected_field.field_key,
                transcription_result=transcription_result,
            )
            if matched_block is None:
                continue
            extraction_items.append(
                CanonicalExtractionItem(
                    field_key=expected_field.field_key,
                    text=matched_block.text,
                    confidence=matched_block.confidence,
                    provider_name=matched_block.provider_name,
                    pipeline_profile=pipeline_profile,
                    evidence_bbox=matched_block.bounding_box,
                    source_stage=matched_block.source_stage,
                    ocr_raw_text=matched_block.text,
                )
            )
        return extraction_items

    def _match_block(
        self,
        *,
        field_key: str,
        transcription_result: TranscriptionResult,
    ):
        exact_id_matches = [block for block in transcription_result.blocks if block.block_id == field_key]
        if len(exact_id_matches) == 1:
            return exact_id_matches[0]
        if len(exact_id_matches) > 1:
            return None

        exact_type_matches = [block for block in transcription_result.blocks if block.block_type == field_key]
        if len(exact_type_matches) == 1:
            return exact_type_matches[0]
        return None

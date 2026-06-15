from __future__ import annotations

from backlabel_verify_service.domain.models import ComparisonRule, ExpectedField


class MockExpectedFieldProvider:
    def __init__(self) -> None:
        self._mapping = {
            "doc-pass": [
                ExpectedField(
                    field_key="ingredients",
                    expected_text="饮用水，白砂糖",
                    comparison_rule=ComparisonRule.EXACT_MATCH,
                    review_confidence_threshold=0.6,
                )
            ],
            "doc-low-confidence": [
                ExpectedField(
                    field_key="ingredients",
                    expected_text="饮用水，白砂糖",
                    comparison_rule=ComparisonRule.EXACT_MATCH,
                    review_confidence_threshold=0.6,
                )
            ],
        }

    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        fields = self._mapping.get(document_id)
        if fields is None:
            raise LookupError(document_id)
        return fields

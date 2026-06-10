from __future__ import annotations

from backlabel_verify_service.domain.models import ExpectedField


class MockExpectedFieldProvider:
    def __init__(self) -> None:
        self._mapping = {
            "doc-pass": [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
            "doc-low-confidence": [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
        }

    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        return self._mapping[document_id]

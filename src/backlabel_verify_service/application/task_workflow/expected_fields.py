from __future__ import annotations

from backlabel_verify_service.application.ports import ExpectedFieldProvider

from .errors import ExpectedFieldsNotFoundError


class ExpectedFieldResolver:
    def __init__(self, expected_field_provider: ExpectedFieldProvider) -> None:
        self._expected_field_provider = expected_field_provider

    async def fetch_for_task(self, *, document_id: str | None, template_id: str | None) -> list[object]:
        try:
            fields = await self.resolve(document_id=document_id, template_id=template_id)
        except LookupError as error:
            raise ExpectedFieldsNotFoundError(document_id) from error
        return fields

    async def resolve(self, *, document_id: str | None, template_id: str | None) -> list[object]:
        try:
            fields = await self._expected_field_provider.fetch(document_id, template_id)
        except LookupError as error:
            raise ExpectedFieldsNotFoundError(document_id) from error
        if not fields:
            raise ExpectedFieldsNotFoundError(document_id)
        return fields

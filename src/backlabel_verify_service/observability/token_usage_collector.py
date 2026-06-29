from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field


@dataclass(slots=True)
class TokenUsageRecord:
    stage_name: str
    provider_name: str
    prompt_tokens: int | None
    completion_tokens: int | None
    model: str | None = None


@dataclass(slots=True)
class TokenUsageCollector:
    records: list[TokenUsageRecord] = field(default_factory=list)

    def append(
        self,
        *,
        stage_name: str,
        provider_name: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        model: str | None = None,
    ) -> None:
        if prompt_tokens is None and completion_tokens is None:
            return
        self.records.append(
            TokenUsageRecord(
                stage_name=stage_name,
                provider_name=provider_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=model,
            )
        )

    def drain(self) -> list[TokenUsageRecord]:
        records = list(self.records)
        self.records.clear()
        return records


_collector_ctx: ContextVar[TokenUsageCollector | None] = ContextVar("token_usage_collector", default=None)


def activate_token_usage_collector() -> Token:
    return _collector_ctx.set(TokenUsageCollector())


def reset_token_usage_collector(token: Token) -> None:
    _collector_ctx.reset(token)


def get_token_usage_collector() -> TokenUsageCollector | None:
    return _collector_ctx.get()


def record_token_usage(
    *,
    stage_name: str,
    provider_name: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    model: str | None = None,
) -> None:
    collector = get_token_usage_collector()
    if collector is None:
        return
    collector.append(
        stage_name=stage_name,
        provider_name=provider_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model=model,
    )

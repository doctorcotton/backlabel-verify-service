from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from hashlib import sha256
from typing import TypeAlias

JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
ReviewToolHandler: TypeAlias = Callable[
    [dict[str, JsonValue]], Awaitable["EvidenceEnvelope"]
]


class ReviewToolCapability(StrEnum):
    PLAN_AND_SPLIT = "blocks.plan_and_split"
    INSPECT = "blocks.inspect"
    RECOGNIZE = "blocks.recognize"
    REFEREE = "blocks.referee"
    SUBMIT = "review.submit"


@dataclass(slots=True, frozen=True)
class ReviewToolDescriptor:
    capability: ReviewToolCapability
    implementation_id: str
    implementation_version: str
    certified: bool
    agent_selectable: bool
    provider_backed: bool = False
    description: str = ""
    input_schema: Mapping[str, JsonValue] = field(default_factory=dict)

    @property
    def tool_name(self) -> str:
        return f"{self.capability.value}@{self.implementation_id}"


@dataclass(slots=True, frozen=True)
class EvidenceEnvelope:
    artifact_id: str
    capability: ReviewToolCapability
    implementation_id: str
    implementation_version: str
    input_digest: str
    output_digest: str
    confidence: float | None
    provider_request_id: str | None
    diagnostics: dict[str, JsonValue]
    token_usage: dict[str, int]
    output: dict[str, JsonValue]


@dataclass(slots=True, frozen=True)
class FrozenReviewToolManifest:
    descriptors: tuple[ReviewToolDescriptor, ...]
    digest: str

    def as_dict(self) -> dict[str, JsonValue]:
        return {
            "version": "review-tools/v1",
            "digest": self.digest,
            "tools": [
                {
                    "capability": item.capability.value,
                    "implementationId": item.implementation_id,
                    "implementationVersion": item.implementation_version,
                    "agentSelectable": item.agent_selectable,
                    "providerBacked": item.provider_backed,
                    "description": item.description,
                    "inputSchema": dict(item.input_schema),
                }
                for item in self.descriptors
            ],
        }


class ReviewToolRegistryError(RuntimeError):
    pass


class ReviewToolRegistry:
    """生产工具注册表；只向 Agent 暴露已认证且显式可选的实现。"""

    def __init__(self) -> None:
        self._handlers: dict[tuple[ReviewToolCapability, str], ReviewToolHandler] = {}
        self._descriptors: dict[
            tuple[ReviewToolCapability, str], ReviewToolDescriptor
        ] = {}
        self._defaults: dict[ReviewToolCapability, str] = {}
        self._cache: dict[str, EvidenceEnvelope] = {}

    def register(
        self,
        descriptor: ReviewToolDescriptor,
        handler: ReviewToolHandler,
        *,
        default: bool = False,
    ) -> None:
        key = (descriptor.capability, descriptor.implementation_id)
        if key in self._handlers:
            raise ReviewToolRegistryError(f"工具实现重复注册: {descriptor.tool_name}")
        self._descriptors[key] = descriptor
        self._handlers[key] = handler
        if default or descriptor.capability not in self._defaults:
            self._defaults[descriptor.capability] = descriptor.implementation_id

    def freeze(self) -> FrozenReviewToolManifest:
        descriptors = tuple(
            sorted(
                (
                    item
                    for item in self._descriptors.values()
                    if item.certified and item.agent_selectable
                ),
                key=lambda item: (
                    item.capability.value,
                    item.implementation_id,
                    item.implementation_version,
                ),
            )
        )
        raw = [
            {
                **asdict(item),
                "capability": item.capability.value,
                "input_schema": dict(item.input_schema),
            }
            for item in descriptors
        ]
        digest = _digest(raw)
        return FrozenReviewToolManifest(descriptors=descriptors, digest=digest)

    def descriptor(
        self,
        capability: ReviewToolCapability,
        implementation_id: str | None = None,
    ) -> ReviewToolDescriptor:
        resolved_id = implementation_id or self._defaults.get(capability)
        if resolved_id is None:
            raise ReviewToolRegistryError(f"能力未配置默认实现: {capability.value}")
        descriptor = self._descriptors.get((capability, resolved_id))
        if descriptor is None or not descriptor.certified or not descriptor.agent_selectable:
            raise ReviewToolRegistryError(
                f"工具实现未认证或不可由 Agent 调用: {capability.value}@{resolved_id}"
            )
        return descriptor

    async def execute(
        self,
        *,
        capability: ReviewToolCapability,
        arguments: dict[str, JsonValue],
        implementation_id: str | None = None,
    ) -> tuple[EvidenceEnvelope, bool]:
        descriptor = self.descriptor(capability, implementation_id)
        input_digest = _digest(arguments)
        cache_key = ":".join(
            (
                capability.value,
                descriptor.implementation_version,
                input_digest,
            )
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached, True
        result = await self._handlers[
            (descriptor.capability, descriptor.implementation_id)
        ](arguments)
        if (
            result.capability != descriptor.capability
            or result.implementation_id != descriptor.implementation_id
            or result.implementation_version != descriptor.implementation_version
            or result.input_digest != input_digest
        ):
            raise ReviewToolRegistryError(
                f"工具结果合同不匹配: {descriptor.tool_name}"
            )
        self._cache[cache_key] = result
        return result, False


def build_evidence_envelope(
    *,
    descriptor: ReviewToolDescriptor,
    arguments: dict[str, JsonValue],
    output: dict[str, JsonValue],
    confidence: float | None = None,
    provider_request_id: str | None = None,
    diagnostics: dict[str, JsonValue] | None = None,
    token_usage: dict[str, int] | None = None,
    artifact_id: str | None = None,
) -> EvidenceEnvelope:
    input_digest = _digest(arguments)
    output_digest = _digest(output)
    return EvidenceEnvelope(
        artifact_id=artifact_id or f"evidence_{output_digest[:24]}",
        capability=descriptor.capability,
        implementation_id=descriptor.implementation_id,
        implementation_version=descriptor.implementation_version,
        input_digest=input_digest,
        output_digest=output_digest,
        confidence=confidence,
        provider_request_id=provider_request_id,
        diagnostics=diagnostics or {},
        token_usage=token_usage or {},
        output=output,
    )


def _digest(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()

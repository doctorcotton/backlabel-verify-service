from __future__ import annotations

import pytest

from backlabel_verify_service.application.review_tool_registry import (
    ReviewToolCapability,
    ReviewToolDescriptor,
    ReviewToolRegistry,
    ReviewToolRegistryError,
    build_evidence_envelope,
)


@pytest.mark.asyncio
async def test_registry_freezes_only_certified_agent_selectable_tools_and_caches() -> None:
    registry = ReviewToolRegistry()
    calls = 0
    descriptor = ReviewToolDescriptor(
        capability=ReviewToolCapability.INSPECT,
        implementation_id="python-pillow",
        implementation_version="1.0.0",
        certified=True,
        agent_selectable=True,
    )

    async def handler(arguments):
        nonlocal calls
        calls += 1
        return build_evidence_envelope(
            descriptor=descriptor,
            arguments=arguments,
            output={"width": 100, "height": 60},
        )

    registry.register(descriptor, handler, default=True)
    registry.register(
        ReviewToolDescriptor(
            capability=ReviewToolCapability.INSPECT,
            implementation_id="experimental",
            implementation_version="0.1.0",
            certified=False,
            agent_selectable=True,
        ),
        handler,
    )

    manifest = registry.freeze()
    first, first_cached = await registry.execute(
        capability=ReviewToolCapability.INSPECT,
        arguments={"chunkId": "chunk-1"},
    )
    second, second_cached = await registry.execute(
        capability=ReviewToolCapability.INSPECT,
        arguments={"chunkId": "chunk-1"},
    )

    assert [item.implementation_id for item in manifest.descriptors] == [
        "python-pillow"
    ]
    assert len(manifest.digest) == 64
    assert first == second
    assert first_cached is False
    assert second_cached is True
    assert calls == 1


def test_registry_rejects_uncertified_explicit_implementation() -> None:
    registry = ReviewToolRegistry()
    descriptor = ReviewToolDescriptor(
        capability=ReviewToolCapability.RECOGNIZE,
        implementation_id="uncertified",
        implementation_version="0.1.0",
        certified=False,
        agent_selectable=True,
    )

    async def handler(_arguments):
        raise AssertionError("不应执行")

    registry.register(descriptor, handler)

    with pytest.raises(ReviewToolRegistryError, match="未认证"):
        registry.descriptor(
            ReviewToolCapability.RECOGNIZE,
            implementation_id="uncertified",
        )

from backlabel_verify_service.data.prompt_registry import (
    FilePromptRegistry,
    build_manifest_digest,
)


def test_prompt_registry_builds_stable_manifest_and_expected_visibility_rules() -> None:
    registry = FilePromptRegistry()

    manifest = registry.build_manifest(
        ["agent_manager", "field_locator", "field_referee", "provider_region_ocr"]
    )
    locator_prompt = registry.render("field_locator")
    referee_prompt = registry.render("field_referee")
    ocr_prompt = registry.render("provider_region_ocr")
    manager_prompt = registry.render("agent_manager")

    assert [item.name for item in manifest] == [
        "agent_manager",
        "field_locator",
        "field_referee",
        "provider_region_ocr",
    ]
    assert all(item.version for item in manifest)
    assert all(len(item.sha256) == 64 for item in manifest)
    assert registry.get("field_locator").sha256 == manifest[1].sha256
    assert registry.build_manifest(["field_locator"])[0].sha256 == manifest[1].sha256
    assert "expected text" not in locator_prompt.lower()
    assert "不要请求或猜测 expected text" in manager_prompt.lower()
    assert "expected text" not in referee_prompt.lower()
    assert "不能纠正文字" in referee_prompt
    assert "不要根据常识补全文字" in ocr_prompt
    assert "字段名称或前缀" in ocr_prompt


def test_build_manifest_digest_is_stable_for_same_prompts() -> None:
    registry = FilePromptRegistry()
    manifest = registry.build_manifest(
        ["agent_manager", "field_locator", "field_referee", "provider_region_ocr"]
    )

    assert build_manifest_digest(manifest) == build_manifest_digest(manifest)
    assert len(build_manifest_digest(manifest)) == 64


def test_build_manifest_digest_changes_when_prompt_set_changes() -> None:
    registry = FilePromptRegistry()
    full_manifest = registry.build_manifest(
        ["agent_manager", "field_locator", "field_referee", "provider_region_ocr"]
    )
    partial_manifest = registry.build_manifest(["field_locator"])

    assert build_manifest_digest(full_manifest) != build_manifest_digest(partial_manifest)


def test_block_prompt_registry_builds_expected_prompts() -> None:
    registry = FilePromptRegistry()

    manifest = registry.build_manifest(
        ["block_agent_manager", "block_referee", "block_region_ocr"]
    )

    assert [item.name for item in manifest] == [
        "block_agent_manager",
        "block_referee",
        "block_region_ocr",
    ]
    assert "切块" in registry.render("block_agent_manager")
    assert "跨块补全文字" in registry.render("block_referee")
    assert "原样输出" in registry.render("block_region_ocr")

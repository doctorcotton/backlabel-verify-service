from backlabel_verify_service.data.prompt_registry import FilePromptRegistry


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
    assert "expected text" in referee_prompt.lower()
    assert "不要根据常识补全文字" in ocr_prompt

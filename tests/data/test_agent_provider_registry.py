from backlabel_verify_service.data.agent_provider_registry import AgentOcrProviderRegistry


def test_agent_provider_registry_prefers_agent_ocr_provider_specs(monkeypatch) -> None:
    monkeypatch.setenv(
        "AGENT_OCR_PROVIDER_SPECS",
        (
            '[{"name":"kimi","baseUrl":"https://api.moonshot.cn/v1",'
            '"apiKey":"kimi-key","model":"kimi-k2.6","apiMode":"chat_completions"}]'
        ),
    )

    registry = AgentOcrProviderRegistry()
    clients = registry.list_clients()

    assert len(clients) == 1
    assert clients[0].provider_name == "kimi"
    assert clients[0]._base_url == "https://api.moonshot.cn/v1"
    assert clients[0]._api_key == "kimi-key"

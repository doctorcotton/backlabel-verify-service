from backlabel_verify_service.data.agent_provider_registry import (
    AgentOcrProviderRegistry,
)


def test_agent_provider_registry_prefers_agent_ocr_provider_specs(monkeypatch) -> None:
    monkeypatch.setenv(
        "AGENT_OCR_PROVIDER_SPECS",
        (
            '[{"name":"kimi","baseUrl":"https://api.moonshot.cn/v1",'
            '"apiKey":"kimi-key","model":"kimi-k2.6","apiMode":"chat_completions",'
            '"tier":"primary","maxConcurrency":2,"maxImageSide":3072,"supportsImageDetail":true}]'
        ),
    )

    registry = AgentOcrProviderRegistry()
    clients = registry.list_clients()

    assert len(clients) == 1
    assert clients[0].provider_name == "kimi"
    assert clients[0].tier == "primary"
    assert clients[0].max_concurrency == 2
    assert clients[0].max_image_side == 3072
    assert clients[0].inner._base_url == "https://api.moonshot.cn/v1"
    assert clients[0].inner._api_key == "kimi-key"

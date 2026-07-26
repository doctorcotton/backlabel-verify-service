from __future__ import annotations

from backlabel_verify_service.data.consensus_provider_registry import (
    ConsensusVisionProviderRegistry,
)


def test_consensus_provider_registry_uses_qwen_specific_defaults(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "proxy-model")
    monkeypatch.setenv("OPENAI_SECONDARY_BASE_URL", "https://proxy-b.example.test/v1")
    monkeypatch.setenv("OPENAI_SECONDARY_API_KEY", "openai-secondary-key")
    monkeypatch.setenv("OPENAI_SECONDARY_MODEL", "proxy-b-model")
    monkeypatch.setenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    monkeypatch.setenv("KIMI_MODEL", "kimi-k2.6")
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_MODEL", raising=False)
    monkeypatch.delenv("CONSENSUS_PROVIDER_SPECS", raising=False)

    registry = ConsensusVisionProviderRegistry()
    clients = registry.list_clients()

    providers = {client.provider_name: client for client in clients}

    assert set(providers) == {"vllm_a", "vllm_b"}
    assert providers["vllm_a"]._base_url == "https://proxy.example.test/v1"
    assert providers["vllm_b"]._base_url == "https://proxy-b.example.test/v1"


def test_consensus_provider_registry_prefers_qwen_env_over_openai_fallback(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "proxy-model")
    monkeypatch.setenv("QWEN_BASE_URL", "https://dashscope.custom.test/compatible-mode/v1")
    monkeypatch.setenv("QWEN_API_KEY", "qwen-key")
    monkeypatch.setenv("QWEN_MODEL", "qwen-custom-model")
    monkeypatch.delenv("CONSENSUS_PROVIDER_SPECS", raising=False)

    registry = ConsensusVisionProviderRegistry()
    clients = registry.list_clients()

    providers = {client.provider_name: client for client in clients}

    assert providers["qwen"]._base_url == "https://dashscope.custom.test/compatible-mode/v1"
    assert providers["qwen"]._api_key == "qwen-key"
    assert providers["qwen"]._model == "qwen-custom-model"
    assert providers["vllm_a"]._base_url == "https://proxy.example.test/v1"


def test_consensus_provider_registry_keeps_shared_openai_key_for_specs_without_api_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "shared-openai-key")
    monkeypatch.setenv(
        "CONSENSUS_PROVIDER_SPECS",
        (
            '[{"name":"qwen","baseUrl":"https://dashscope.aliyuncs.com/compatible-mode/v1",'
            '"model":"qwen3.7-plus","apiMode":"chat_completions"}]'
        ),
    )

    registry = ConsensusVisionProviderRegistry()
    clients = registry.list_clients()

    assert len(clients) == 1
    assert clients[0].provider_name == "qwen"
    assert clients[0]._api_key == "shared-openai-key"

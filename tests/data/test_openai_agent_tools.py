import os

from backlabel_verify_service.data.openai_agent_tools import build_manager_vision_runtime

def test_build_manager_vision_runtime_prefers_agent_manager_env(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_MANAGER_API_KEY", "agent-key")
    monkeypatch.setenv("AGENT_MANAGER_BASE_URL", "https://agent.example/v1")
    monkeypatch.setenv("AGENT_MANAGER_MODEL", "agent-model")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example/v1")
    monkeypatch.setenv("OPENAI_MODEL", "openai-model")

    runtime = build_manager_vision_runtime()

    assert runtime._api_key == "agent-key"
    assert runtime._base_url == "https://agent.example/v1"
    assert runtime._model == "agent-model"


def test_build_manager_vision_runtime_falls_back_to_openai_env(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_MANAGER_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_MANAGER_BASE_URL", raising=False)
    monkeypatch.delenv("AGENT_MANAGER_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example/v1")
    monkeypatch.setenv("OPENAI_MODEL", "openai-model")

    runtime = build_manager_vision_runtime()

    assert runtime._api_key == "openai-key"
    assert runtime._base_url == "https://openai.example/v1"
    assert runtime._model == "openai-model"

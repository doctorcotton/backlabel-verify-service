import os

from backlabel_verify_service.data.agent_env_loader import AgentEnvLoader


def test_agent_env_loader_loads_local_env_without_overriding_existing_env(monkeypatch, tmp_path) -> None:
    env_file = tmp_path / ".env.agents.local"
    env_file.write_text("AGENT_MANAGER_MODEL=file-manager\nAGENT_REFEREE_MODEL=file-referee\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_MANAGER_MODEL", "runtime-manager")
    monkeypatch.delenv("AGENT_REFEREE_MODEL", raising=False)

    loaded = AgentEnvLoader(repo_root=tmp_path).load()

    assert loaded is True
    assert os.getenv("AGENT_MANAGER_MODEL") == "runtime-manager"
    assert os.getenv("AGENT_REFEREE_MODEL") == "file-referee"

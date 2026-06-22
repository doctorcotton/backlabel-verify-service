from __future__ import annotations

from pathlib import Path


class AgentEnvLoader:
    def __init__(self, repo_root: Path | None = None) -> None:
        self._repo_root = repo_root or Path.cwd()

    def load(self) -> bool:
        env_path = self._repo_root / ".env.agents.local"
        if not env_path.exists():
            return False
        try:
            from dotenv import load_dotenv
        except ImportError as error:
            raise RuntimeError("缺少 python-dotenv，无法加载 .env.agents.local") from error
        return bool(load_dotenv(env_path, override=False))

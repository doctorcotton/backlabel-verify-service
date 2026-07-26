from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hashlib import sha256

from backlabel_verify_service.application.models import PromptManifestEntry
from backlabel_verify_service.application.models import build_prompt_manifest_digest


def build_manifest_digest(manifest: list[PromptManifestEntry]) -> str:
    """保留旧导入入口，真实摘要算法统一由应用模型提供。"""
    return build_prompt_manifest_digest(manifest)


@dataclass(slots=True, frozen=True)
class _PromptDocument:
    manifest: PromptManifestEntry
    content: str


class FilePromptRegistry:
    # prompt 按文件托管，版本直接由内容哈希驱动，便于 git 审计。
    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir or Path(__file__).resolve().parent / "prompts"
        self._cache: dict[str, _PromptDocument] = {}

    def get(self, prompt_name: str) -> PromptManifestEntry:
        return self._load(prompt_name).manifest

    def render(self, prompt_name: str) -> str:
        return self._load(prompt_name).content

    def build_manifest(self, prompt_names: list[str]) -> list[PromptManifestEntry]:
        return [self.get(name) for name in prompt_names]

    def _load(self, prompt_name: str) -> _PromptDocument:
        cached = self._cache.get(prompt_name)
        if cached is not None:
            return cached
        path = self._base_dir / f"{prompt_name}.md"
        content = path.read_text(encoding="utf-8").strip()
        digest = sha256(content.encode("utf-8")).hexdigest()
        document = _PromptDocument(
            manifest=PromptManifestEntry(
                name=prompt_name,
                path=str(path),
                version=digest[:12],
                sha256=digest,
            ),
            content=content,
        )
        self._cache[prompt_name] = document
        return document

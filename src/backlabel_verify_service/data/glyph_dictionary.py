from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


GLYPH_DICTIONARY_SCHEMA = "glyph-dictionary/v1"


@dataclass(slots=True, frozen=True)
class GlyphDictionaryEntry:
    visual_profile_version: str
    fingerprint: str
    candidates: tuple[str, ...]
    approval_status: str
    source: str

    @property
    def approved_singleton(self) -> str | None:
        if self.approval_status != "APPROVED" or len(self.candidates) != 1:
            return None
        candidate = self.candidates[0]
        return candidate if len(candidate) == 1 else None


class GlyphDictionary:
    """只读字形字典；线上流程不提供任何写入口。"""

    def __init__(
        self,
        *,
        version: str,
        digest: str,
        entries: dict[tuple[str, str], GlyphDictionaryEntry],
    ) -> None:
        self.version = version
        self.digest = digest
        self._entries = entries

    @classmethod
    def empty(cls) -> GlyphDictionary:
        return cls(version="empty", digest=hashlib.sha256(b"{}").hexdigest(), entries={})

    @classmethod
    def from_path(cls, path: Path) -> GlyphDictionary:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"无法读取字形字典: {path}") from exc
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"字形字典不是合法 JSON: {path}") from exc
        return cls.from_payload(payload, digest=hashlib.sha256(raw).hexdigest())

    @classmethod
    def from_payload(cls, payload: Any, *, digest: str | None = None) -> GlyphDictionary:
        if not isinstance(payload, dict) or payload.get("schemaVersion") != GLYPH_DICTIONARY_SCHEMA:
            raise RuntimeError("字形字典 schemaVersion 必须是 glyph-dictionary/v1")
        version = payload.get("dictionaryVersion")
        entries_payload = payload.get("entries")
        if not isinstance(version, str) or not version.strip():
            raise RuntimeError("字形字典缺少 dictionaryVersion")
        if not isinstance(entries_payload, list):
            raise RuntimeError("字形字典 entries 必须是数组")

        entries: dict[tuple[str, str], GlyphDictionaryEntry] = {}
        for index, item in enumerate(entries_payload):
            entry = cls._parse_entry(item, index=index)
            key = (entry.visual_profile_version, entry.fingerprint)
            if key in entries:
                raise RuntimeError(f"字形字典存在重复索引: {key[0]}:{key[1]}")
            entries[key] = entry
        stable_digest = digest or hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return cls(version=version.strip(), digest=stable_digest, entries=entries)

    @staticmethod
    def _parse_entry(payload: Any, *, index: int) -> GlyphDictionaryEntry:
        if not isinstance(payload, dict):
            raise RuntimeError(f"字形字典 entries[{index}] 必须是对象")
        profile = payload.get("visualProfileVersion")
        fingerprint = payload.get("fingerprint")
        candidates = payload.get("candidates")
        approval_status = payload.get("approvalStatus")
        source = payload.get("source", "")
        if not isinstance(profile, str) or not profile.strip():
            raise RuntimeError(f"字形字典 entries[{index}] 缺少 visualProfileVersion")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise RuntimeError(f"字形字典 entries[{index}] fingerprint 必须是 64 位 SHA-256")
        try:
            int(fingerprint, 16)
        except ValueError as exc:
            raise RuntimeError(f"字形字典 entries[{index}] fingerprint 不是十六进制") from exc
        if not isinstance(candidates, list) or not candidates or any(
            not isinstance(candidate, str) or not candidate for candidate in candidates
        ):
            raise RuntimeError(f"字形字典 entries[{index}] candidates 非法")
        if approval_status not in {"APPROVED", "PENDING", "REJECTED"}:
            raise RuntimeError(f"字形字典 entries[{index}] approvalStatus 非法")
        if not isinstance(source, str):
            raise RuntimeError(f"字形字典 entries[{index}] source 非法")
        return GlyphDictionaryEntry(
            visual_profile_version=profile.strip(),
            fingerprint=fingerprint.lower(),
            candidates=tuple(dict.fromkeys(candidates)),
            approval_status=approval_status,
            source=source,
        )

    def lookup(self, *, visual_profile_version: str, fingerprint: str) -> GlyphDictionaryEntry | None:
        return self._entries.get((visual_profile_version, fingerprint.lower()))


def load_glyph_dictionary_from_env() -> GlyphDictionary:
    configured_path = os.getenv("BACKLABEL_GLYPH_DICTIONARY_PATH", "").strip()
    if not configured_path:
        return GlyphDictionary.empty()
    return GlyphDictionary.from_path(Path(configured_path))

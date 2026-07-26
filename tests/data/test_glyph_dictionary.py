from __future__ import annotations

import pytest

from backlabel_verify_service.data.glyph_dictionary import (
    GlyphDictionary,
    load_glyph_dictionary_from_env,
)


def test_missing_dictionary_configuration_uses_empty_dictionary(monkeypatch) -> None:
    monkeypatch.delenv("BACKLABEL_GLYPH_DICTIONARY_PATH", raising=False)

    dictionary = load_glyph_dictionary_from_env()

    assert dictionary.version == "empty"
    assert dictionary.lookup(visual_profile_version="illustrator-outline/v1", fingerprint="a" * 64) is None


def test_configured_missing_dictionary_fails_startup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("BACKLABEL_GLYPH_DICTIONARY_PATH", str(tmp_path / "missing.json"))

    with pytest.raises(RuntimeError, match="无法读取字形字典"):
        load_glyph_dictionary_from_env()


def test_only_approved_single_unicode_candidate_is_automatic() -> None:
    dictionary = GlyphDictionary.from_payload(
        {
            "schemaVersion": "glyph-dictionary/v1",
            "dictionaryVersion": "v1",
            "entries": [
                {
                    "visualProfileVersion": "illustrator-outline/v1",
                    "fingerprint": "a" * 64,
                    "candidates": ["己", "已"],
                    "approvalStatus": "APPROVED",
                    "source": "manual",
                }
            ],
        }
    )

    entry = dictionary.lookup(visual_profile_version="illustrator-outline/v1", fingerprint="a" * 64)
    assert entry is not None
    assert entry.approved_singleton is None

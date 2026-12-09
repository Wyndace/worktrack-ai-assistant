"""Boundaries for the read-only backend tools (no real LLM calls)."""

import json
from pathlib import Path

from ai.config import AISettings
from ai.tools.code_tools import read_file, run_linter, search_codebase


def settings(root: Path) -> AISettings:
    return AISettings(ai_repo_root=root, _env_file=None)


def test_read_limits_binary_and_denied_paths(tmp_path):
    s = settings(tmp_path)
    (tmp_path / "sample.py").write_text("hello\n" + "x" * 600, encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"abc\x00def")
    (tmp_path / ".env").write_text("not a real credential", encoding="utf-8")
    result = json.loads(read_file("sample.py", s))
    assert result["status"] == "ok" and result["truncated"]
    assert json.loads(read_file("binary.py", s))["status"] == "error"
    assert json.loads(read_file(".env", s))["status"] == "error"
    assert json.loads(read_file("../outside", s))["status"] == "error"


def test_search_symbol_and_match_context(tmp_path):
    s = settings(tmp_path)
    (tmp_path / "sample.py").write_text(
        "def health_check():\n    return '" + "x" * 200 + "needle'\n",
        encoding="utf-8",
    )
    symbol = json.loads(search_codebase("health_check", s, kind="symbol"))
    assert symbol["matches"][0]["line"] == 1
    text = json.loads(search_codebase("needle", s))
    assert "needle" in text["matches"][0]["text"]


def test_missing_ruff_is_not_a_clean_result(tmp_path, monkeypatch):
    (tmp_path / "sample.py").write_text("pass\n", encoding="utf-8")
    monkeypatch.setattr("ai.tools.code_tools._ruff_bin", lambda: None)
    result = json.loads(run_linter("sample.py", settings(tmp_path)))
    assert result["status"] == "error"
    assert "не установлен" in result["message"]

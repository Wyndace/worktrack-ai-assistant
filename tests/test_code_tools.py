"""Unit tests for the read-only code tools (no LLM, no network)."""

import json
from pathlib import Path

import pytest

from ai.config import AISettings
from ai.tools.code_tools import (
    is_denied,
    read_file,
    run_linter,
    search_codebase,
)


@pytest.fixture
def repo(tmp_path: Path) -> AISettings:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def create_app():\n    return 'worktrack'\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text("SECRET_KEY=leaked-value\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# WorkTrack backend\n", encoding="utf-8")
    return AISettings(_env_file=None, ai_repo_root=tmp_path)


def test_read_file_returns_content_and_line_count(repo: AISettings) -> None:
    payload = json.loads(read_file("src/app.py", repo))

    assert payload["status"] == "ok"
    assert payload["lines"] == 2
    assert "create_app" in payload["content"]


def test_read_file_rejects_denied_paths(repo: AISettings) -> None:
    payload = json.loads(read_file(".env", repo))

    assert payload["status"] == "error"
    assert payload["code"] == "denied_path"


def test_read_file_rejects_path_traversal(repo: AISettings) -> None:
    payload = json.loads(read_file("../../etc/passwd", repo))

    assert payload["status"] == "error"
    assert payload["code"] in {"outside_repo", "not_found"}


def test_read_file_reports_missing_file(repo: AISettings) -> None:
    payload = json.loads(read_file("src/missing.py", repo))

    assert payload["status"] == "error"
    assert payload["code"] == "not_found"


def test_search_codebase_skips_denied_files(repo: AISettings) -> None:
    payload = json.loads(search_codebase("leaked-value", repo))

    assert payload["status"] == "ok"
    assert payload["matches"] == []


def test_search_codebase_finds_lines(repo: AISettings) -> None:
    payload = json.loads(search_codebase("worktrack", repo))

    assert payload["status"] == "ok"
    assert {match["path"] for match in payload["matches"]} == {
        "README.md",
        "src/app.py",
    }


def test_search_codebase_reports_empty_query(repo: AISettings) -> None:
    payload = json.loads(search_codebase("   ", repo))

    assert payload["code"] == "empty_query"


@pytest.mark.parametrize("code, expected", [(0, "ok"), (1, "ok"), (2, "error")])
def test_linter_distinguishes_findings_from_failure(
    repo: AISettings, monkeypatch: pytest.MonkeyPatch, code: int, expected: str
) -> None:
    import subprocess

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert "--no-cache" in command
        assert "--no-fix" in command
        assert "--" in command
        return subprocess.CompletedProcess(
            command, code, stdout="diagnostics", stderr=""
        )

    monkeypatch.setattr("ai.tools.code_tools.subprocess.run", fake_run)
    payload = json.loads(run_linter(repo))
    assert payload["status"] == expected


def test_run_linter_reports_missing_repository(tmp_path: Path) -> None:
    settings = AISettings(_env_file=None, ai_repo_root=tmp_path / "absent")

    payload = json.loads(run_linter(settings))

    assert payload["status"] == "error"
    assert payload["code"] == "repo_unavailable"


def test_tools_skip_environment_directories_and_symlink_targets(
    repo: AISettings, tmp_path: Path
) -> None:
    root = repo.ai_repo_root
    (root / ".venv").mkdir()
    (root / ".venv" / "hidden.py").write_text("private-test-marker", encoding="utf-8")
    (root / "src" / "alias.py").symlink_to(root / ".env")
    (root / "src" / "outside.py").symlink_to(tmp_path.parent / "outside.py")

    assert json.loads(read_file("src/alias.py", repo))["status"] == "error"
    assert json.loads(search_codebase("private-test-marker", repo))["matches"] == []
    assert json.loads(run_linter(repo, paths="../"))["status"] == "error"


def test_deny_list_covers_env_and_keys() -> None:
    assert is_denied(".env")
    assert is_denied("deploy/.env.production")
    assert is_denied("certs/server.pem")
    assert not is_denied("src/worktrack/config.py")

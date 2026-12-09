from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from ai.config import AISettings


def test_settings_read_gigachat_configuration_without_exposing_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "gigachat")
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "secret-value")
    monkeypatch.setenv("UNRELATED_VARIABLE", "ignored")

    settings = AISettings(_env_file=None)

    assert settings.llm_provider == "gigachat"
    assert isinstance(settings.gigachat_credentials, SecretStr)
    assert settings.gigachat_credentials.get_secret_value() == "secret-value"
    assert "secret-value" not in repr(settings)


def test_documented_ai_settings_are_read_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = {
        "AI_LLM_MAX_RETRIES": "3",
        "AI_LLM_TIMEOUT_SECONDS": "17",
        "AI_CREW_TIMEOUT_SECONDS": "42",
        "AI_AGENT_MAX_ITER": "4",
        "AI_TOOL_MAX_FILE_BYTES": "10000",
        "AI_LINTER_TIMEOUT_SECONDS": "20",
        "AI_RAG_TOP_K": "9",
        "AI_RAG_INDEX_PATH": "local-test-index",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    settings = AISettings(_env_file=None)
    assert settings.llm_max_retries == 3
    assert settings.llm_timeout_seconds == 17
    assert settings.crew_timeout_seconds == 42
    assert settings.agent_max_iter == 4
    assert settings.tool_max_file_bytes == 10000
    assert settings.linter_timeout_seconds == 20
    assert settings.rag_top_k == 9
    assert settings.rag_index_path == Path("local-test-index")


def test_legacy_unprefixed_setting_remains_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_LLM_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "21")
    assert AISettings(_env_file=None).llm_timeout_seconds == 21


def test_settings_reject_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    with pytest.raises(ValidationError):
        AISettings(_env_file=None)

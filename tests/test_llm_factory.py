import pytest

from ai.config import AISettings
from ai.llm_factory import get_llm


def test_gigachat_requires_credentials() -> None:
    settings = AISettings(llm_provider="gigachat", gigachat_credentials=None)

    with pytest.raises(ValueError, match="GIGACHAT_CREDENTIALS"):
        get_llm(settings)


def test_gigachat_default_model_is_passed_without_network(monkeypatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GIGACHAT_MODEL", raising=False)
    seen = {}

    def fake_client(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr("ai.llm_factory.GigaChatCrewLLM", fake_client)
    settings = AISettings(_env_file=None, gigachat_credentials="synthetic-test-only")
    get_llm(settings)
    assert settings.llm_provider == "gigachat"
    assert seen["model"] == "GigaChat-2-Pro"


def test_ollama_selection_is_passed_without_network(monkeypatch) -> None:
    seen = {}

    def fake_client(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr("ai.llm_factory.LLM", fake_client)
    settings = AISettings(
        _env_file=None,
        llm_provider="ollama",
        ollama_model="synthetic-tool-model",
        ollama_base_url="http://127.0.0.1:11434",
    )
    get_llm(settings)
    assert seen["model"] == "ollama/synthetic-tool-model"
    assert seen["base_url"] == "http://127.0.0.1:11434"

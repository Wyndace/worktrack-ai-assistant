"""Single construction point for every supported LLM provider."""

from typing import Any

from crewai import LLM
from crewai.llms.base_llm import BaseLLM

from ai.config import AISettings
from ai.gigachat_llm import GigaChatCrewLLM


def get_llm(settings: AISettings | None = None) -> BaseLLM:
    """Build the provider selected in ``.env`` without changing application code.

    Every model call is bounded by ``AI_LLM_TIMEOUT_SECONDS`` and retried at least
    once by the provider client (``AI_LLM_MAX_RETRIES``). A failing provider surfaces
    a readable error instead of a stack trace (see docs/reliability.md).
    """

    settings = settings or AISettings()
    if settings.llm_provider == "gigachat":
        if settings.gigachat_credentials is None:
            raise ValueError(
                "GIGACHAT_CREDENTIALS не задан. Скопируйте .env.example в .env "
                "и добавьте персональный ключ GigaChat API."
            )
        return GigaChatCrewLLM(
            credentials=settings.gigachat_credentials.get_secret_value(),
            model=settings.gigachat_model,
            scope=settings.gigachat_scope,
            verify_ssl_certs=settings.gigachat_verify_ssl_certs,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    options: dict[str, Any] = {
        "model": f"ollama/{settings.ollama_model}",
        "base_url": settings.ollama_base_url,
        "temperature": 0.1,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
    }
    return LLM(**options)

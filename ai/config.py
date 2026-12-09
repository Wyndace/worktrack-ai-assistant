"""Typed configuration for the assistant's LLM providers and tools."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AISettings(BaseSettings):
    """Load AI settings from environment variables and a local ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: Literal["gigachat", "ollama"] = "gigachat"

    gigachat_credentials: SecretStr | None = None
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat-2-Pro"
    gigachat_verify_ssl_certs: bool = True

    ollama_model: str = "qwen2.5-coder:7b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"

    app_host: str = "127.0.0.1"
    app_port: int = 8000

    # Reliability: every model call is bounded and retried at least once.
    llm_max_retries: int = Field(default=2, ge=2, le=5)
    llm_timeout_seconds: int = Field(default=60, ge=5, le=300)
    crew_timeout_seconds: int = Field(default=180, ge=10, le=900)
    agent_max_iter: int = Field(default=5, ge=1, le=15)

    # Tools that read the backend repository (never write to it).
    ai_repo_root: Path = Path("../worktrack")
    ai_backend_url: str = "http://127.0.0.1:8000"
    tool_max_file_bytes: int = Field(default=200_000, ge=1_000)
    tool_max_results: int = Field(default=20, ge=1, le=100)
    linter_timeout_seconds: int = Field(default=60, ge=5, le=300)

    # RAG over the backend documentation and code.
    rag_index_path: Path = Path("ai/rag-index")
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_chunk_chars: int = Field(default=900, ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=120, ge=0, le=1000)

    @property
    def active_model(self) -> str:
        """Return the model name selected by the current provider."""

        if self.llm_provider == "gigachat":
            return self.gigachat_model
        return self.ollama_model

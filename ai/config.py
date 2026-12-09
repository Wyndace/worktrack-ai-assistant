"""Typed configuration for the assistant's LLM providers and tools."""

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AISettings(BaseSettings):
    """Load AI settings from environment variables and a local ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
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
    llm_max_retries: int = Field(
        default=2,
        ge=2,
        le=5,
        validation_alias=AliasChoices("AI_LLM_MAX_RETRIES", "LLM_MAX_RETRIES"),
    )
    llm_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=300,
        validation_alias=AliasChoices("AI_LLM_TIMEOUT_SECONDS", "LLM_TIMEOUT_SECONDS"),
    )
    crew_timeout_seconds: int = Field(
        default=180,
        ge=10,
        le=900,
        validation_alias=AliasChoices(
            "AI_CREW_TIMEOUT_SECONDS", "CREW_TIMEOUT_SECONDS"
        ),
    )
    agent_max_iter: int = Field(
        default=5,
        ge=1,
        le=15,
        validation_alias=AliasChoices("AI_AGENT_MAX_ITER", "AGENT_MAX_ITER"),
    )

    # Tools that read the backend repository (never write to it).
    ai_repo_root: Path = Path("../worktrack")
    ai_assistant_root: Path = Path(__file__).resolve().parents[1]
    ai_backend_url: str = "http://127.0.0.1:8000/schema"
    tool_max_file_bytes: int = Field(
        default=200_000,
        ge=1_000,
        validation_alias=AliasChoices("AI_TOOL_MAX_FILE_BYTES", "TOOL_MAX_FILE_BYTES"),
    )
    tool_max_results: int = Field(
        default=20,
        ge=1,
        le=100,
        validation_alias=AliasChoices("AI_TOOL_MAX_RESULTS", "TOOL_MAX_RESULTS"),
    )
    linter_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=300,
        validation_alias=AliasChoices(
            "AI_LINTER_TIMEOUT_SECONDS", "LINTER_TIMEOUT_SECONDS"
        ),
    )

    # RAG over the backend documentation and code.
    rag_index_path: Path = Field(
        default=Path("ai/rag-index"),
        validation_alias=AliasChoices("AI_RAG_INDEX_PATH", "RAG_INDEX_PATH"),
    )
    rag_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        validation_alias=AliasChoices("AI_RAG_TOP_K", "RAG_TOP_K"),
    )
    rag_chunk_chars: int = Field(
        default=900,
        ge=200,
        le=4000,
        validation_alias=AliasChoices("AI_RAG_CHUNK_CHARS", "RAG_CHUNK_CHARS"),
    )
    rag_chunk_overlap: int = Field(
        default=120,
        ge=0,
        le=1000,
        validation_alias=AliasChoices("AI_RAG_CHUNK_OVERLAP", "RAG_CHUNK_OVERLAP"),
    )

    @property
    def active_model(self) -> str:
        """Return the model name selected by the current provider."""

        if self.llm_provider == "gigachat":
            return self.gigachat_model
        return self.ollama_model

"""Typed configuration for the assistant's LLM providers."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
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

    ai_repo_root: Path = Path("../worktrack")
    ai_deny_globs: str = (
        ".env*,.git,.venv,venv,*.pem,*.key,*.p12,*.pfx,id_rsa*,id_ed25519*,secrets"
    )
    ai_exclude_dirs: str = "__pycache__,.pytest_cache,.ruff_cache,node_modules"
    ai_tool_timeout_s: int = 30

    app_host: str = "127.0.0.1"
    app_port: int = 8000

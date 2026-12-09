"""Ollama embeddings adapter; the caller owns data selection and disclosure."""

import math
from typing import Any

import httpx


class EmbeddingUnavailableError(RuntimeError):
    """The embedding provider did not return a usable vector."""


class OllamaEmbedder:
    """Use Ollama's single-prompt embeddings endpoint, without a proxy by default."""

    def __init__(
        self,
        model: str,
        *,
        dimensions: int,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 30,
        attempts: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        if (
            not model.strip()
            or timeout <= 0
            or not 1 <= attempts <= 3
            or isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions < 1
        ):
            raise ValueError("invalid embedding settings")
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.attempts = attempts
        self.client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not 1 <= len(texts) <= 64 or any(not t or len(t) > 8192 for t in texts):
            raise ValueError("embedding batch must contain 1..64 bounded texts")
        if self.client is not None:
            vectors = [self._embed_one(self.client, text) for text in texts]
        else:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                vectors = [self._embed_one(client, text) for text in texts]
        if any(len(v) != self.dimensions for v in vectors):
            raise EmbeddingUnavailableError("inconsistent embedding dimensions")
        return vectors

    def _embed_one(self, client: httpx.Client, text: str) -> list[float]:
        for attempt in range(self.attempts):
            try:
                response = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=self.timeout,
                )
                if response.status_code >= 500:
                    if attempt + 1 < self.attempts:
                        continue
                    raise EmbeddingUnavailableError("embedding provider unavailable")
                response.raise_for_status()
                return self._parse(response.json())
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt + 1 == self.attempts:
                    raise EmbeddingUnavailableError(
                        "embedding provider unavailable"
                    ) from None
            except (httpx.HTTPStatusError, ValueError, TypeError):
                raise EmbeddingUnavailableError("invalid embedding response") from None
        raise EmbeddingUnavailableError("embedding provider unavailable")

    @staticmethod
    def _parse(body: Any) -> list[float]:
        vector = body.get("embedding") if isinstance(body, dict) else None
        if not isinstance(vector, list) or not vector:
            raise ValueError("missing embedding")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vector):
            raise ValueError("invalid embedding value")
        result = [float(v) for v in vector]
        if not all(math.isfinite(v) for v in result) or not any(result):
            raise ValueError("invalid embedding vector")
        return result

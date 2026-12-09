"""Ollama transport is replaced; no real embedding service or LLM is used."""

import json

import httpx
import pytest

from ai.ollama_embeddings import EmbeddingUnavailableError, OllamaEmbedder

pytestmark = pytest.mark.disable_socket


def test_ollama_adapter_uses_mock_http_and_retries_transient_status():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"embedding": [1.0, 0.5]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = OllamaEmbedder("nomic-embed-text", dimensions=2, client=client)
        assert embedder.embed(["allowed text"]) == [[1.0, 0.5]]
    assert len(seen) == 2
    assert seen[-1] == {"model": "nomic-embed-text", "prompt": "allowed text"}


def test_no_retry_for_bad_request_or_invalid_vector():
    calls = []

    def bad_status(request):
        calls.append(request)
        return httpx.Response(400, json={"detail": "do not expose"})

    with (
        httpx.Client(transport=httpx.MockTransport(bad_status)) as client,
        pytest.raises(EmbeddingUnavailableError, match="invalid embedding response"),
    ):
        OllamaEmbedder("model", dimensions=2, client=client).embed(["text"])
    assert len(calls) == 1
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"embedding": []})
            )
        ) as client,
        pytest.raises(EmbeddingUnavailableError),
    ):
        OllamaEmbedder("model", dimensions=2, client=client).embed(["text"])


def test_timeout_stops_after_configured_attempts():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(EmbeddingUnavailableError, match="unavailable"),
    ):
        OllamaEmbedder("model", dimensions=2, attempts=2, client=client).embed(["text"])
    assert len(calls) == 2


def test_rejects_mismatched_dimensions_and_oversized_input():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"embedding": [1.0] * (len(calls) + 1)})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = OllamaEmbedder("model", dimensions=2, client=client)
        with pytest.raises(EmbeddingUnavailableError, match="dimensions"):
            embedder.embed(["one", "two"])
        with pytest.raises(ValueError):
            embedder.embed(["x" * 8193])
    assert len(calls) == 2

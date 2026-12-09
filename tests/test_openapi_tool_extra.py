"""Additional tests for WorkTrack's OpenAPI Tool, without network or LLM."""

import json
from unittest import mock

import httpx
import pytest

from ai.config import AISettings
from ai.tools import openapi_client as tool


def test_worktrack_schema_url_default_and_no_agent_url_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_BACKEND_URL", raising=False)
    settings = AISettings(_env_file=None)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"paths": {}})

    result = json.loads(
        tool.get_openapi_schema(settings, transport=httpx.MockTransport(handler))
    )
    assert result["status"] == "ok"
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert str(seen[0].url) == "http://127.0.0.1:8000/schema/openapi.json"


def test_large_stream_is_rejected_before_full_read() -> None:
    class LargeStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.chunks_read = 0

        def __iter__(self):
            for _ in range(40):
                self.chunks_read += 1
                yield b"x" * 65536

    stream = LargeStream()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))
    result = json.loads(
        tool.get_openapi_schema(AISettings(_env_file=None), transport=transport)
    )
    assert result["status"] == "error"
    assert "размер" in result["message"]
    assert stream.chunks_read < 40


def test_encoded_response_is_rejected() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"Content-Encoding": "gzip"}, content=b"x"
        )
    )
    result = json.loads(
        tool.get_openapi_schema(AISettings(_env_file=None), transport=transport)
    )
    assert result["status"] == "error"
    assert "сжатый" in result["message"]


def test_schema_base_is_configurable_through_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_BACKEND_URL", "http://localhost:9001/api/schema/")
    settings = AISettings(_env_file=None)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"paths": {}})

    assert (
        json.loads(
            tool.get_openapi_schema(settings, transport=httpx.MockTransport(handler))
        )["status"]
        == "ok"
    )
    assert str(seen[0].url) == "http://localhost:9001/api/schema/openapi.json"


def test_non_openapi_path_value_is_reported() -> None:
    settings = AISettings(_env_file=None)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"paths": []})
    )
    result = json.loads(tool.get_openapi_schema(settings, transport=transport))
    assert result["status"] == "error"
    assert result["message"]


def test_invalid_url_returns_error_without_retries() -> None:
    settings = AISettings(_env_file=None, ai_backend_url="not a valid URL")
    with mock.patch.object(tool.time, "sleep") as sleep:
        result = json.loads(tool.get_openapi_schema(settings))
    assert result["status"] == "error"
    sleep.assert_not_called()


def test_does_not_follow_redirects_or_retry_4xx() -> None:
    settings = AISettings(_env_file=None)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(302, headers={"Location": "http://example.org/other"})

    result = json.loads(
        tool.get_openapi_schema(settings, transport=httpx.MockTransport(handler))
    )
    assert result["status"] == "error"
    assert len(seen) == 1

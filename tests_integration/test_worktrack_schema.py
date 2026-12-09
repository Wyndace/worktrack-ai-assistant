"""Opt-in integration test against a separately started WorkTrack instance.

Set WORKTRACK_SCHEMA_BASE=http://127.0.0.1:8000/schema when the backend is up.
Normal CI intentionally does not start a backend or access a real network.
"""

import json
import os

import pytest

from ai.config import AISettings
from ai.tools.openapi_client import get_openapi_schema


def test_live_worktrack_schema() -> None:
    base = os.environ.get("WORKTRACK_SCHEMA_BASE")
    if not base:
        pytest.skip("Start the WorkTrack backend and set WORKTRACK_SCHEMA_BASE")
    answer = json.loads(
        get_openapi_schema(AISettings(_env_file=None, ai_backend_url=base))
    )
    assert answer["status"] == "ok", answer
    operations = {(item["method"], item["path"]) for item in answer["operations"]}
    assert ("GET", "/") in operations
    assert ("GET", "/health") in operations

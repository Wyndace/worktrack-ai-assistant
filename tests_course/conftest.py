"""Fixtures shared by the fast, network-free tests."""

import pytest

from ai.config import AISettings


@pytest.fixture
def s() -> AISettings:
    # The course fixture exposes /openapi.json at the origin root.
    return AISettings(_env_file=None, ai_backend_url="http://127.0.0.1:8000")

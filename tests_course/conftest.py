"""Fixtures shared by the fast, network-free tests."""

import pytest

from ai.config import AISettings


@pytest.fixture
def s() -> AISettings:
    return AISettings(_env_file=None)

"""The CI command must activate the Python socket guard."""

import socket
import sys

import pytest
from pytest_socket import SocketBlockedError


def test_outbound_socket_creation_is_blocked():
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_fast_suite_does_not_import_crewai():
    assert "crewai" not in sys.modules

"""The CI command must activate the Python socket guard."""

import os
import socket
import subprocess
import sys

import pytest
from pytest_socket import SocketBlockedError


def test_outbound_socket_creation_is_blocked():
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_fast_suite_does_not_import_crewai():
    assert "crewai" not in sys.modules


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CI network namespace")
def test_subprocess_uses_separate_network_namespace():
    child_namespace = subprocess.check_output(
        [sys.executable, "-c", "import os; print(os.readlink('/proc/self/ns/net'))"],
        text=True,
    ).strip()
    assert child_namespace == os.readlink("/proc/self/ns/net")
    assert child_namespace != os.readlink("/proc/1/ns/net")

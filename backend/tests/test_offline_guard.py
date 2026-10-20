"""The network guard behind tools/offline_proof.py: connections that leave the laptop are blocked and recorded,
loopback connections are not (backlog item 55). The full proof needs the real models and is run by hand."""
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import offline_proof  # noqa: E402


@pytest.fixture
def guard():
    offline_proof.BLOCKED.clear()
    offline_proof.install_guard()
    yield offline_proof.BLOCKED
    offline_proof.remove_guard()


def test_a_connection_to_another_machine_is_blocked_and_recorded(guard):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OSError):
            s.connect(("93.184.216.34", 443))
        assert s.connect_ex(("8.8.8.8", 53)) != 0
    finally:
        s.close()
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("huggingface.co", 443)
    assert [b["kind"] for b in guard] == ["connect", "connect_ex", "lookup"]


def test_loopback_is_allowed(guard):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(("127.0.0.1", server.getsockname()[1]))
        socket.getaddrinfo("localhost", 80)
    finally:
        client.close()
        server.close()
    assert guard == []


def test_removing_the_guard_restores_the_real_functions():
    offline_proof.install_guard()
    offline_proof.remove_guard()
    assert socket.socket.connect is offline_proof._real_connect and socket.getaddrinfo is offline_proof._real_getaddrinfo

"""The unit-test offline guard (tests/unit/conftest.py) covers every socket entry point.

Each test calls one entry point with a non-local target, asserts it raises,
then clears the recorded attempts so teardown does not fail. Targets are
reserved names and TEST-NET addresses, never routed, so nothing would leave
the machine even if the guard were missing.
"""

from __future__ import annotations

import socket

import pytest

# RFC 2606 reserved name and RFC 5737 TEST-NET-1 address.
_REMOTE_NAME = "api.example.invalid"
_REMOTE_IP = "192.0.2.1"


@pytest.mark.parametrize(
    ("label", "call"),
    [
        ("getaddrinfo", lambda: socket.getaddrinfo(_REMOTE_NAME, 443)),
        ("gethostbyname", lambda: socket.gethostbyname(_REMOTE_NAME)),
        ("gethostbyname_ex", lambda: socket.gethostbyname_ex(_REMOTE_NAME)),
        ("gethostbyaddr", lambda: socket.gethostbyaddr(_REMOTE_IP)),
    ],
)
def test_guard_blocks_dns_lookups(label, call, _offline_socket_guard):
    with pytest.raises(RuntimeError, match="offline"):
        call()
    assert len(_offline_socket_guard) == 1
    assert label in _offline_socket_guard[0]
    _offline_socket_guard.clear()


def test_guard_blocks_udp_sendto(_offline_socket_guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(RuntimeError, match="offline"):
            sock.sendto(b"x", (_REMOTE_IP, 53))
        with pytest.raises(RuntimeError, match="offline"):
            sock.sendto(b"x", 0, (_REMOTE_IP, 53))
    finally:
        sock.close()
    assert len(_offline_socket_guard) == 2
    _offline_socket_guard.clear()


@pytest.mark.skipif(not hasattr(socket.socket, "sendmsg"), reason="no sendmsg")
def test_guard_blocks_udp_sendmsg(_offline_socket_guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(RuntimeError, match="offline"):
            sock.sendmsg([b"x"], [], 0, (_REMOTE_IP, 53))
    finally:
        sock.close()
    assert len(_offline_socket_guard) == 1
    _offline_socket_guard.clear()


def test_guard_blocks_tcp_connect_ex(_offline_socket_guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="offline"):
            sock.connect_ex((_REMOTE_IP, 443))
    finally:
        sock.close()
    assert len(_offline_socket_guard) == 1
    _offline_socket_guard.clear()


def test_guard_allows_loopback_udp_and_lookups(_offline_socket_guard):
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        address = receiver.getsockname()
        assert sender.sendto(b"ping", address) == 4
        assert sender.sendmsg([b"pong"], [], 0, address) == 4
        assert socket.gethostbyname("localhost")
        assert socket.gethostbyname_ex("localhost")
    finally:
        sender.close()
        receiver.close()
    assert _offline_socket_guard == []

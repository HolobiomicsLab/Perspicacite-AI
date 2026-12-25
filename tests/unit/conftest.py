"""Unit test configuration.

Provides fixtures that apply to all unit tests under this directory:

- ``app_state`` looks initialized, so routers skip the full bootstrap;
- every credential environment variable is cleared for the test and
  restored afterwards, and LiteLLM's import-time ``.env`` load is disabled
  so it cannot put them back;
- the credential registry's active config is restored after each test;
- an offline guard fails any real outbound connection (tests marked
  ``live`` are exempt);
- the data home points at an empty temporary folder, so a real
  ``~/.perspicacite/config.yml`` is never read.
"""

import ipaddress
import os
import socket
from unittest.mock import AsyncMock

import pytest

# LiteLLM calls dotenv.load_dotenv() on import unless LITELLM_MODE is set to
# something other than "DEV". That search starts at LiteLLM's own install
# directory, so with a shared venv it loads the .env of whichever checkout
# owns the venv, putting real keys back into os.environ after
# _clear_credential_env removed them. Set before any test imports LiteLLM.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")


@pytest.fixture(autouse=True, scope="session")
def _isolated_data_home(tmp_path_factory):
    from perspicacite.config.home import HOME_ENV

    previous = os.environ.get(HOME_ENV)
    # Not created: an absent data home is what a fresh machine has.
    os.environ[HOME_ENV] = str(tmp_path_factory.mktemp("data-home") / "absent")
    yield
    if previous is None:
        os.environ.pop(HOME_ENV, None)
    else:
        os.environ[HOME_ENV] = previous


@pytest.fixture(autouse=True)
def _forget_europepmc_searches():
    """Start each test with no remembered Europe PMC search.

    The download package remembers a search per DOI in-process; a test
    must never be answered by the previous test's fake client.
    """
    from perspicacite.pipeline.download import pmc

    pmc._search_memo.clear()


@pytest.fixture(autouse=True)
def _forget_paused_sources():
    """A source paused by one test must still be asked by the next one."""
    from perspicacite.search import source_pause

    source_pause.clear_pauses()


@pytest.fixture(autouse=True)
def _mock_app_state_initialized(monkeypatch):
    """Prevent app_state.initialize() from running in unit tests.

    Unit tests that exercise router functions directly need app_state to
    appear already initialized so the preflight LLM-key check and full
    component bootstrap (ChromaDB, embeddings, etc.) are skipped. Each
    test that needs specific app_state attributes should patch those
    attributes individually via monkeypatch or unittest.mock.patch.
    """
    from perspicacite.web import state as _state_mod

    monkeypatch.setattr(_state_mod.app_state, "initialized", True, raising=False)
    monkeypatch.setattr(
        _state_mod.app_state,
        "initialize",
        AsyncMock(return_value=None),
        raising=False,
    )
    monkeypatch.setattr(_state_mod.app_state, "session_store", None, raising=False)
    monkeypatch.setattr(_state_mod.app_state, "provenance_store", None, raising=False)


def _registry_env_names() -> set[str]:
    from perspicacite.config import credentials

    names = {credentials.AUTH_TOKEN_ENV}
    for spec in credentials.CREDENTIALS:
        names.update(spec.env)
    return names


@pytest.fixture(autouse=True)
def _clear_credential_env():
    """Hide the developer's real keys from every unit test.

    Each registry environment variable (and ``PERSPICACITE_AUTH_TOKEN``) is
    removed before the test and restored afterwards, so a failing assertion
    can never print a real key, and a test that writes one (for example
    through ``apply_exported_env``) cannot leak it into the next test.
    """
    from perspicacite.config import credentials

    saved = {name: os.environ.pop(name, None) for name in _registry_env_names()}
    yield
    # apply_exported_env's record of what it set belongs to this test only.
    credentials._exported_env.clear()
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def _restore_active_credentials_config():
    """Keep one test's ``load_config`` from leaking into another's credential lookups."""
    from perspicacite.config import credentials

    saved = credentials.get_active_config()
    yield
    credentials.set_active_config(saved)


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------


class RealNetworkAccessError(RuntimeError):
    """A unit test tried to reach a non-loopback host."""


_LOCAL_HOST_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "testserver"}


def _is_local_host(host: object) -> bool:
    if host is None or host == "" or host == b"":
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    host = host.strip("[]").split("%", 1)[0].lower()
    if host in _LOCAL_HOST_NAMES or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _is_local_address(address: object) -> bool:
    # AF_UNIX addresses are paths (str / bytes); AF_INET/AF_INET6 are tuples.
    if not isinstance(address, tuple):
        return True
    return _is_local_host(address[0] if address else None)


@pytest.fixture(autouse=True)
def _offline_socket_guard(request, monkeypatch):
    """Fail any real outbound connection from a unit test.

    ``connect`` / ``connect_ex`` to a non-loopback address, ``sendto`` /
    ``sendmsg`` (connectionless UDP) to a non-loopback address, and DNS
    lookups of non-local names (``getaddrinfo``, ``gethostbyname``,
    ``gethostbyname_ex``, ``gethostbyaddr``) raise
    :class:`RealNetworkAccessError`. Because code under
    test may swallow the exception, every blocked attempt is also recorded and
    the test fails at teardown. AF_UNIX and loopback (127.0.0.0/8, ::1,
    localhost) stay allowed so local test servers work. Tests marked ``live``
    are exempt.
    """
    if request.node.get_closest_marker("live"):
        yield []
        return

    blocked: list[str] = []

    def _refuse(what: str) -> RealNetworkAccessError:
        blocked.append(what)
        return RealNetworkAccessError(
            f"unit tests are offline: blocked {what}. Mock the HTTP client "
            "(respx / httpx.MockTransport / monkeypatch) or mark the test 'live'."
        )

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sendto = socket.socket.sendto
    real_sendmsg = socket.socket.sendmsg
    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname
    real_gethostbyname_ex = socket.gethostbyname_ex
    real_gethostbyaddr = socket.gethostbyaddr

    def guarded_connect(self, address):
        if self.family == getattr(socket, "AF_UNIX", object()) or _is_local_address(address):
            return real_connect(self, address)
        raise _refuse(f"connect to {address!r}")

    def guarded_connect_ex(self, address):
        if self.family == getattr(socket, "AF_UNIX", object()) or _is_local_address(address):
            return real_connect_ex(self, address)
        raise _refuse(f"connect_ex to {address!r}")

    def guarded_sendto(self, data, *args):
        # sendto(data, address) or sendto(data, flags, address).
        address = args[-1] if args else None
        if self.family == getattr(socket, "AF_UNIX", object()) or _is_local_address(address):
            return real_sendto(self, data, *args)
        raise _refuse(f"sendto {address!r}")

    def guarded_sendmsg(self, buffers, *args):
        # sendmsg(buffers[, ancdata[, flags[, address]]]); no address means
        # the socket is already connected, which connect() has checked.
        address = args[2] if len(args) >= 3 else None
        if self.family == getattr(socket, "AF_UNIX", object()) or _is_local_address(address):
            return real_sendmsg(self, buffers, *args)
        raise _refuse(f"sendmsg to {address!r}")

    def _guard_lookup(name: str, real):
        def guarded(host, *args, **kwargs):
            if _is_local_host(host):
                return real(host, *args, **kwargs)
            raise _refuse(f"DNS lookup ({name}) of {host!r}")

        return guarded

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", guarded_sendto)
    monkeypatch.setattr(socket.socket, "sendmsg", guarded_sendmsg)
    monkeypatch.setattr(socket, "getaddrinfo", _guard_lookup("getaddrinfo", real_getaddrinfo))
    monkeypatch.setattr(
        socket, "gethostbyname", _guard_lookup("gethostbyname", real_gethostbyname)
    )
    monkeypatch.setattr(
        socket, "gethostbyname_ex", _guard_lookup("gethostbyname_ex", real_gethostbyname_ex)
    )
    monkeypatch.setattr(
        socket, "gethostbyaddr", _guard_lookup("gethostbyaddr", real_gethostbyaddr)
    )
    # A test that exercises the guard itself can request this fixture by name
    # and clear the returned list after asserting on it.
    yield blocked
    if blocked:
        pytest.fail(
            "unit test attempted real network access (offline guard): " + "; ".join(blocked[:5]),
            pytrace=False,
        )

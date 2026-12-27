"""``perspicacite mcp``: a stdio MCP bridge to one shared local daemon.

Perspicacité holds state (Chroma knowledge bases, the KB registry, the paper
cache) and loads heavy models. A harness that started one stdio server per
session would run several writers against the same Chroma folder and load
the models each time. The bridge instead:

1. probes the daemon (``perspicacite serve``) at ``/api/health``;
2. when it is down, takes a lock in the data home, probes again, starts it
   detached and waits until it reports itself initialized;
3. proxies MCP between stdio and the daemon's ``/mcp`` endpoint, passing the
   API token when one is configured.

stdout belongs to the MCP protocol: nothing else may be written there.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx

from perspicacite.config.credentials import redact
from perspicacite.config.home import data_home, is_home_config
from perspicacite.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = get_logger("perspicacite.bridge")

Probe = Literal["up", "starting", "down", "foreign"]

DEFAULT_WAIT_S = 120.0
LOCK_NAME = "daemon.lock"
LOG_NAME = "serve.log"
_ERROR_LINE = re.compile(r"[\w.]*(?:Error|Exception)(?:: |$)")
_STARTUP_FAILED = "Application startup failed"


class DaemonUnavailableError(RuntimeError):
    """The daemon is not running and could not be (or may not be) started."""


def daemon_base_url(config: Any) -> str:
    """Loopback URL of the daemon this config describes."""
    host = str(config.server.host or "").strip()
    if host in ("", "0.0.0.0", "::", "*"):
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{config.server.port}"


def probe(base_url: str, timeout: float = 2.0) -> Probe:
    """Classify what answers at ``base_url``."""
    try:
        response = httpx.get(f"{base_url}/api/health", timeout=timeout)
    except httpx.HTTPError:
        return "down"
    try:
        body = response.json()
    except ValueError:
        return "foreign"
    if response.status_code != 200 or not isinstance(body, dict) or "initialized" not in body:
        return "foreign"
    return "up" if body.get("initialized") else "starting"


def daemon_command(config_file: Path | None) -> list[str]:
    """The command that starts the daemon on the same config as the bridge."""
    cmd = [sys.executable, "-m", "perspicacite"]
    if config_file is not None:
        cmd += ["-c", str(Path(config_file).expanduser().resolve())]
    return [*cmd, "serve"]


def daemon_cwd(config_file: Path | None) -> Path:
    """Where the daemon runs: the data home, or the checkout holding the config."""
    if config_file is None or is_home_config(config_file):
        return data_home()
    return Path(config_file).expanduser().resolve().parent


def spawn_daemon(config_file: Path | None) -> subprocess.Popen:
    """Start ``perspicacite serve`` detached, logging to the data home."""
    logs = data_home() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = open(logs / LOG_NAME, "ab")  # noqa: SIM115 - handed to the child
    try:
        return subprocess.Popen(
            daemon_command(config_file),
            cwd=daemon_cwd(config_file),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # outlives the harness session
            env=os.environ.copy(),
        )
    finally:
        log.close()


def _why_it_stopped(path: Path, limit: int = 500) -> str:
    """Return the last line of the daemon log, or the error above it when the start failed.

    The log keeps the earlier starts, so an error counts only when it ended this one.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 8192))
            lines = handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    written = [line.strip() for line in lines if line.strip()]
    if not written:
        return ""
    errors = [number for number, line in enumerate(written) if _ERROR_LINE.match(line)]
    failed_at_start = errors and _STARTUP_FAILED in written[-1]
    reason = " ".join(written[errors[-1] : -1]) if failed_at_start else written[-1]
    # Masked before it is cut: the start of a key would not be recognised.
    return redact(reason)[:limit]


@contextlib.contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def ensure_daemon(
    config: Any,
    config_file: Path | None,
    *,
    start: bool = True,
    wait_s: float = DEFAULT_WAIT_S,
    poll_s: float = 0.5,
    probe_fn: Callable[[str], Probe] = probe,
    spawn_fn: Callable[[Path | None], Any] = spawn_daemon,
) -> str:
    """Return the base URL of a running, initialized daemon; start it if allowed."""
    base_url = daemon_base_url(config)

    def _wait(proc: Any | None) -> str:
        deadline = time.monotonic() + wait_s
        while True:
            state = probe_fn(base_url)
            if state == "up":
                return base_url
            if state == "foreign":
                raise DaemonUnavailableError(
                    f"{base_url} answers, but not as Perspicacité: another program uses "
                    f"port {config.server.port}. Set server.port in the config."
                )
            if proc is not None and proc.poll() is not None:
                log_path = data_home() / "logs" / LOG_NAME
                last = _why_it_stopped(log_path)
                raise DaemonUnavailableError(
                    f"perspicacite serve exited with code {proc.returncode}"
                    + (f": {last}" if last else "")
                    + f"; see {log_path}"
                )
            if time.monotonic() >= deadline:
                raise DaemonUnavailableError(
                    f"no initialized daemon at {base_url} after {wait_s:.0f} s; "
                    f"see {data_home() / 'logs' / LOG_NAME}"
                )
            time.sleep(poll_s)

    first = probe_fn(base_url)
    if first == "up":
        return base_url
    if first in ("starting", "foreign"):
        return _wait(None)
    if not start:
        raise DaemonUnavailableError(
            f"no Perspicacité daemon at {base_url}; start it with `perspicacite serve`"
        )
    # One starter at a time: harnesses often open several sessions at once.
    with _exclusive_lock(data_home() / LOCK_NAME):
        if probe_fn(base_url) != "down":
            return _wait(None)
        logger.info("bridge_starting_daemon", url=base_url)
        proc = spawn_fn(config_file)
        return _wait(proc)


def build_proxy(base_url: str, token: str | None) -> Any:
    """An MCP server that forwards every request to the daemon's ``/mcp``."""
    from fastmcp.client.transports import StreamableHttpTransport
    from fastmcp.server import create_proxy

    headers = {"Authorization": f"Bearer {token}"} if token else None
    transport = StreamableHttpTransport(f"{base_url}/mcp", headers=headers)
    return create_proxy(transport, name="perspicacite")


def run_stdio_proxy(base_url: str, token: str | None) -> None:
    build_proxy(base_url, token).run(transport="stdio", show_banner=False)

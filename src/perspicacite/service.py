"""``perspicacite service``: start the server at login.

macOS gets a launchd user agent, Linux a systemd user unit. Both run the
same command the stdio bridge would start (``python -m perspicacite -c
<config> serve``) in the same folder, log to the data home, and restart the
server after a crash, not after a clean stop.

Nothing here needs administrator rights: the files live in the user's own
``~/Library/LaunchAgents`` or ``~/.config/systemd/user``.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from perspicacite.bridge import LOG_NAME, daemon_command, daemon_cwd
from perspicacite.config.home import HOME_ENV, data_home

if TYPE_CHECKING:
    from collections.abc import Callable

Kind = Literal["launchd", "systemd"]

LABEL = "io.github.holobiomicslab.perspicacite"
UNIT_NAME = "perspicacite.service"
RESTART_DELAY_S = 30

# Interpreters under these folders belong to a uv cache entry (`uvx`), which
# uv may delete at any time; a login service needs a stable interpreter.
_EPHEMERAL_MARKERS = ("/.cache/uv/", "/Library/Caches/uv/", "/uv/cache/", "archive-v")


class ServiceError(RuntimeError):
    """The service cannot be installed, removed or queried here."""


@dataclass
class ServiceSpec:
    command: list[str]
    cwd: Path
    log: Path
    env: dict[str, str] = field(default_factory=dict)


def platform_kind() -> Kind:
    if sys.platform == "darwin":
        return "launchd"
    if sys.platform.startswith("linux"):
        return "systemd"
    raise ServiceError(f"no login service support on {sys.platform}; run `perspicacite serve`")


def service_path(kind: Kind) -> Path:
    if kind == "launchd":
        return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "systemd" / "user" / UNIT_NAME


def interpreter_is_ephemeral(executable: str | None = None) -> bool:
    exe = executable or sys.executable
    return any(marker in exe for marker in _EPHEMERAL_MARKERS)


def build_spec(config_file: Path | None) -> ServiceSpec:
    env = {"PYTHONUNBUFFERED": "1"}
    if os.environ.get(HOME_ENV):
        env[HOME_ENV] = str(data_home())
    # launchd and systemd start with a bare PATH: keep the interpreter's
    # folder (uv-installed tools, the venv's scripts) reachable.
    bin_dir = str(Path(sys.executable).parent)
    env["PATH"] = os.pathsep.join([bin_dir, "/usr/local/bin", "/usr/bin", "/bin"])
    return ServiceSpec(
        command=daemon_command(config_file),
        cwd=daemon_cwd(config_file),
        log=data_home() / "logs" / LOG_NAME,
        env=env,
    )


def render_launchd(spec: ServiceSpec) -> bytes:
    return plistlib.dumps(
        {
            "Label": LABEL,
            "ProgramArguments": spec.command,
            "WorkingDirectory": str(spec.cwd),
            "EnvironmentVariables": spec.env,
            "RunAtLoad": True,
            # Restart after a crash, not after `launchctl bootout` or a clean exit.
            "KeepAlive": {"SuccessfulExit": False},
            "ThrottleInterval": RESTART_DELAY_S,
            "StandardOutPath": str(spec.log),
            "StandardErrorPath": str(spec.log),
            "ProcessType": "Background",
        }
    )


def _systemd_quote(arg: str) -> str:
    if arg and not any(c in arg for c in ' \t"\\\'$%'):
        return arg
    escaped = arg.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$").replace("%", "%%")
    return f'"{escaped}"'


def render_systemd(spec: ServiceSpec) -> str:
    env_lines = "\n".join(
        f"Environment={_systemd_quote(f'{k}={v}')}" for k, v in sorted(spec.env.items())
    )
    exec_start = " ".join(_systemd_quote(a) for a in spec.command)
    return f"""\
[Unit]
Description=Perspicacité server (web UI, REST API, MCP at /mcp)
After=network-online.target

[Service]
Type=simple
WorkingDirectory={_systemd_quote(str(spec.cwd))}
ExecStart={exec_start}
{env_lines}
Restart=on-failure
RestartSec={RESTART_DELAY_S}
StandardOutput=append:{spec.log}
StandardError=append:{spec.log}

[Install]
WantedBy=default.target
"""


def render(kind: Kind, spec: ServiceSpec) -> bytes:
    return render_launchd(spec) if kind == "launchd" else render_systemd(spec).encode()


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _gui_domain() -> str:
    return f"gui/{os.getuid()}"


def _check(result: Any, what: str) -> None:
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ServiceError(f"{what} failed ({result.returncode}): {detail}")


def install(kind: Kind, spec: ServiceSpec, *, run: Callable[[list[str]], Any] = _run) -> Path:
    """Write the service file and start it now and at every login."""
    path = service_path(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec.log.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(render(kind, spec))
    if kind == "launchd":
        # Reinstalling replaces a loaded agent; bootout fails harmlessly when none is.
        run(["launchctl", "bootout", f"{_gui_domain()}/{LABEL}"])
        _check(run(["launchctl", "bootstrap", _gui_domain(), str(path)]), "launchctl bootstrap")
    else:
        _check(run(["systemctl", "--user", "daemon-reload"]), "systemctl daemon-reload")
        _check(
            run(["systemctl", "--user", "enable", "--now", UNIT_NAME]), "systemctl enable --now"
        )
    return path


def uninstall(kind: Kind, *, run: Callable[[list[str]], Any] = _run) -> Path | None:
    """Stop the service, remove its file. Returns the removed path, if any."""
    path = service_path(kind)
    if kind == "launchd":
        run(["launchctl", "bootout", f"{_gui_domain()}/{LABEL}"])
    else:
        run(["systemctl", "--user", "disable", "--now", UNIT_NAME])
    if not path.exists():
        return None
    path.unlink()
    if kind == "systemd":
        run(["systemctl", "--user", "daemon-reload"])
    return path


def status(kind: Kind, *, run: Callable[[list[str]], Any] = _run) -> dict[str, Any]:
    path = service_path(kind)
    if kind == "launchd":
        loaded = run(["launchctl", "print", f"{_gui_domain()}/{LABEL}"]).returncode == 0
    else:
        loaded = run(["systemctl", "--user", "is-active", "--quiet", UNIT_NAME]).returncode == 0
    return {"kind": kind, "file": str(path), "installed": path.exists(), "loaded": loaded}

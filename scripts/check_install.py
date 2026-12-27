#!/usr/bin/env python3
"""Perspicacité install preflight — verify the environment is ready to `serve`.

Prints a status table for every prerequisite (python, uv venv, config,
provider keys, optional server probe). Exits 0 if all critical checks pass.

Mirrors the Scriptorium ``scripts/check_services.py`` convention. Mirror'd
intentionally — the same agent flow that runs ``/setup`` against Scriptorium
should produce the same shape of output here.

Credential checks resolve through the credential registry
(``perspicacite.config.credentials``), the same route ``serve`` uses: the
shell, then ``.env``, then ``keys.<name>`` in ``config.yml``, then deprecated
config paths. They report where a key comes from, never its value, and
need ``perspicacite`` importable (run inside the project venv).

Run from the repo root::

    uv run python scripts/check_install.py
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
COL1 = 26
COL2 = 6
SEP = " " + "─" * 60


def _check_python() -> tuple[str, str]:
    v = sys.version_info
    if (v.major, v.minor) >= (3, 12):
        return "OK", f"{v.major}.{v.minor}.{v.micro}"
    return "FAIL", f"need >=3.12, got {v.major}.{v.minor}.{v.micro}"


def _check_uv() -> tuple[str, str]:
    if uv := shutil.which("uv"):
        return "OK", uv
    return "FAIL", "uv not on PATH — `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`"


def _check_venv() -> tuple[str, str]:
    venv = REPO_ROOT / ".venv"
    if not venv.exists():
        return "FAIL", "no .venv — run: uv sync"
    pkg = venv / "lib"
    if not pkg.exists():
        return "WARN", ".venv exists but looks empty"
    return "OK", ".venv present"


def _check_config() -> tuple[str, str]:
    config = REPO_ROOT / "config.yml"
    if not config.exists():
        return "FAIL", "config.yml missing — run: cp config.example.yml config.yml"
    return "OK", "config.yml present"


def _load_dotenv(path: Path) -> set[str]:
    """Load ``path`` into ``os.environ`` the way the CLI does, without override.

    The CLI loads ``.env`` at startup (cli.py: main -> load_dotenv) and a
    variable already set in the shell wins. Returns the names this call set,
    so a check can say whether a key came from the shell or from ``.env``.
    Values are never returned or printed.
    """
    if not path.exists():
        return set()
    try:
        from dotenv import dotenv_values
    except ImportError:
        return set()
    loaded: set[str] = set()
    for name, value in dotenv_values(path).items():
        if value is not None and name not in os.environ:
            os.environ[name] = value
            loaded.add(name)
    return loaded


def _load_config() -> tuple[Any, str | None]:
    """Load ``config.yml`` through the registry's loader.

    Returns ``(config, None)``, or ``(None, reason)`` when it cannot be
    loaded. The reason names the exception type only: a validation message
    can quote a value from the file, and that value may be a key.
    """
    config_path = REPO_ROOT / "config.yml"
    if not config_path.exists():
        return None, "config.yml missing"
    try:
        from perspicacite.config import load_config
    except ImportError:
        return None, "perspicacite not importable"
    try:
        return load_config(str(config_path)), None
    except Exception as exc:  # noqa: BLE001 - reported, never re-raised
        return None, f"config.yml failed to load ({type(exc).__name__})"


def _describe_source(source: str, name: str, from_dotenv: set[str]) -> str:
    """Human label for a registry source: never contains a value."""
    if source.startswith("env:"):
        var = source.removeprefix("env:")
        return f"{var} via {'.env' if var in from_dotenv else 'shell'}"
    if source == "config":
        return f"keys.{name} in config.yml"
    if source.startswith("legacy:"):
        return f"{source.removeprefix('legacy:')} in config.yml (deprecated: move to keys.{name})"
    return source


def _check_provider_key(cfg: Any, error: str | None, from_dotenv: set[str]) -> tuple[str, str]:
    """The key of ``llm.default_provider``: without it the server starts and searches only."""
    if cfg is None:
        return "FAIL", f"cannot check: {error}"
    from perspicacite.config.credentials import (
        LLM_PROVIDER_CREDENTIALS,
        credential_source,
        env_names,
        missing_llm_key,
    )

    provider = (cfg.llm.default_provider or "anthropic").lower()
    name = LLM_PROVIDER_CREDENTIALS.get(provider)
    if name is None:
        return "SKIP", f"default_provider '{provider}' takes no registry key"
    source = credential_source(name, cfg)
    if source != "unset":
        return "OK", f"{provider}: {_describe_source(source, name, from_dotenv)}"
    if missing_llm_key(cfg) is None:
        return "OK", f"{provider}: no key, but an agent CLI or free models answer"
    return "WARN", (
        f"no key for default_provider '{provider}': search works, reports and the web chat "
        f"do not — set keys.{name} in config.yml "
        f"or {' / '.join(env_names(name, cfg))} in the shell or .env "
        "(tip: if set in your shell config, run `source ~/.zshrc` or `source ~/.profile`)"
    )


def _check_embedding_key(cfg: Any, error: str | None, from_dotenv: set[str]) -> tuple[str, str]:
    """The OpenAI key backs the default embeddings; without it, fallback to MiniLM."""
    if cfg is None:
        return "SKIP", f"({error})"
    from perspicacite.config.credentials import credential_source

    source = credential_source("openai", cfg)
    if source != "unset":
        return "OK", f"{_describe_source(source, 'openai', from_dotenv)} (text-embedding-3-small)"
    return "WARN", (
        "no OpenAI key (keys.openai / OPENAI_API_KEY) → embeddings will fall back "
        "to local all-MiniLM-L6-v2 (~3s first boot)"
    )


def _check_contact_email(cfg: Any, error: str | None, from_dotenv: set[str]) -> tuple[str, str]:
    """Contact e-mail for Unpaywall / NCBI polite pools; non-critical for serve."""
    if cfg is None:
        return "SKIP", f"({error})"
    from perspicacite.config.credentials import credential_source

    # Placeholder addresses (you@example.com) resolve as unset.
    source = credential_source("contact_email", cfg)
    if source != "unset":
        return "OK", _describe_source(source, "contact_email", from_dotenv)
    return "WARN", (
        "contact e-mail not configured — set keys.contact_email in config.yml "
        "or PERSPICACITE_CONTACT_EMAIL (needed for Unpaywall and PubMed)"
    )


def _check_port_8000() -> tuple[str, str]:
    """Optional — is the server already up? Useful when paired with an audit run."""
    try:
        with socket.create_connection(("localhost", 8000), timeout=0.5):
            return "OK", "server already listening on :8000"
    except (ConnectionRefusedError, OSError, TimeoutError, socket.timeout):
        return "SKIP", "no server on :8000 (start with: uv run perspicacite -c config.yml serve)"


def _check_import() -> tuple[str, str]:
    """Confirm perspicacite + python-dotenv (used by the new `main()` shim) import."""
    try:
        import perspicacite  # noqa: F401
        try:
            from dotenv import load_dotenv  # noqa: F401
            return "OK", "perspicacite + dotenv importable"
        except ImportError:
            return "WARN", "perspicacite importable but python-dotenv missing — .env won't load"
    except ImportError as e:
        return "FAIL", f"import failed: {e} (run `uv sync`)"


def main() -> int:
    # Keys resolve through the credential registry, exactly as `serve` does:
    # environment (shell, then .env) > keys.<name> > deprecated config paths.
    from_dotenv = _load_dotenv(REPO_ROOT / ".env")
    cfg, cfg_error = _load_config()
    rows: list[tuple[str, str, str]] = [
        ("Python ≥ 3.12", *_check_python()),
        ("uv on PATH", *_check_uv()),
        (".venv installed", *_check_venv()),
        ("Importable", *_check_import()),
        ("config.yml", *_check_config()),
        ("Provider key (chat)", *_check_provider_key(cfg, cfg_error, from_dotenv)),
        ("Provider key (embed)", *_check_embedding_key(cfg, cfg_error, from_dotenv)),
        ("Contact email", *_check_contact_email(cfg, cfg_error, from_dotenv)),
        ("Server :8000", *_check_port_8000()),
    ]

    print("Perspicacité — install check")
    print()
    print(f" {'Check':<{COL1}}  {'Status':<{COL2}}  Details")
    print(SEP)
    for name, status, detail in rows:
        print(f" {name:<{COL1}}  {status:<{COL2}}  {detail}")
    print(SEP)
    n_fail = sum(1 for _, s, _ in rows if s == "FAIL")
    n_warn = sum(1 for _, s, _ in rows if s == "WARN")
    n_ok = sum(1 for _, s, _ in rows if s == "OK")
    print(f" {n_ok} OK · {n_warn} WARN · {n_fail} FAIL")
    if n_fail == 0:
        print()
        print(" Next: start the server →")
        print("   uv run perspicacite -c config.yml serve")
        print("   curl -s http://localhost:8000/api/health")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

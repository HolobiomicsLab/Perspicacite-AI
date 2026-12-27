"""The data home: one folder that holds an installed Perspicacité's state.

A checkout keeps its ``config.yml``, ``chroma_db/`` and ``data/`` in the
working directory. An install made with ``uvx perspicacite`` has no such
folder, so it keeps them in the data home instead: ``$PERSPICACITE_HOME``, or
``~/.perspicacite``.

Many modules address their files relative to the working directory
(``data/papers``, ``./chroma_db``, ``data/claim_graphs/...``). The process that
holds the state, the server, therefore runs *inside* the data home when its
configuration comes from there, rather than each path being rewritten.
"""

from __future__ import annotations

import os
from pathlib import Path

HOME_ENV = "PERSPICACITE_HOME"
CONFIG_NAME = "config.yml"

# The model a fresh install embeds with: small, local, no key, works offline.
# sentence-transformers ships in the core install, so nothing more to fetch
# than the model itself on first use.
DEFAULT_LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def data_home() -> Path:
    """``$PERSPICACITE_HOME`` when set, otherwise ``~/.perspicacite``."""
    if env := os.environ.get(HOME_ENV, "").strip():
        return Path(env).expanduser()
    return Path.home() / ".perspicacite"


def home_config_path() -> Path:
    return data_home() / CONFIG_NAME


def is_home_config(path: str | Path | None) -> bool:
    """True when ``path`` is the data-home config file."""
    if path is None:
        return False
    try:
        return Path(path).expanduser().resolve() == home_config_path().resolve()
    except OSError:
        return False


CONFIG_TEMPLATE = f"""\
# Perspicacité configuration, written by `perspicacite init`.
#
# This folder is the data home: knowledge bases (chroma_db/), the KB registry
# and paper cache (data/) and the server log (logs/) live next to this file.
# Every key not set here keeps its built-in default; the full list is in
# https://holobiomicslab.github.io/Perspicacite-AI/reference/configuration/
#
# API keys: put them in the environment or in a `.env` file in this folder
# (OPENAI_API_KEY, DEEPSEEK_API_KEY, ANTHROPIC_API_KEY, ...). They are never
# written here by Perspicacité.

server:
  # Loopback only. Binding another interface requires auth.token below.
  # The MCP endpoint is served on the same port, at /mcp.
  host: 127.0.0.1
  port: 8000

mcp:
  host: 127.0.0.1

knowledge_base:
  # Local embeddings: no API key, works offline. A knowledge base keeps the
  # model it was built with; changing this affects new knowledge bases only.
  embedding_model: {DEFAULT_LOCAL_EMBEDDING_MODEL}

llm:
  # The model that writes answers. Reports and the web chat need the key of this
  # provider, here DEEPSEEK_API_KEY; the search tools work without it.
  default_provider: deepseek
  default_model: deepseek-chat

# auth:
#   enabled: true
#   token: "<long random string>"   # then required on /api/* and /mcp
"""


class HomeExistsError(FileExistsError):
    """``init`` would overwrite an existing data-home config."""


def init_home(home: Path | None = None, *, force: bool = False) -> Path:
    """Create the data home and write its commented ``config.yml``.

    Returns the config path. Refuses to overwrite an existing config unless
    ``force``; the folders are created either way.
    """
    home = (home or data_home()).expanduser()
    config_path = home / CONFIG_NAME
    if config_path.exists() and not force:
        raise HomeExistsError(str(config_path))
    for sub in ("", "data", "logs"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    config_path.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    return config_path

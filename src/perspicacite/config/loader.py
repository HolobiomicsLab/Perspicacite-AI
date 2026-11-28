"""Configuration loader with layered loading."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from perspicacite.config.credentials import redact, secret_paths, set_active_config
from perspicacite.config.home import home_config_path
from perspicacite.config.schema import Config


def get_config_search_paths() -> list[Path]:
    """Get list of paths to search for config files."""
    paths = []

    # 1. Explicit env variable
    if env_path := os.environ.get("PERSPICACITE_CONFIG_PATH"):
        paths.append(Path(env_path).expanduser())

    # 2. Current directory
    paths.append(Path.cwd() / "config.yml")

    # 3. Data home (~/.perspicacite, or $PERSPICACITE_HOME), written by `init`
    paths.append(home_config_path())

    # 4. User config directory (XDG)
    if xdg_config := os.environ.get("XDG_CONFIG_HOME"):
        paths.append(Path(xdg_config) / "perspicacite" / "config.yml")
    else:
        paths.append(Path.home() / ".config" / "perspicacite" / "config.yml")

    return paths


def load_yaml_file(path: Path) -> dict[str, Any] | None:
    """Load YAML file if it exists."""
    if not path.exists():
        return None

    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        # str(e) quotes the offending line, which can hold a secret: report
        # the problem and its position only.
        mark = getattr(e, "problem_mark", None)
        where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        problem = getattr(e, "problem", None) or type(e).__name__
        raise ValueError(f"Invalid YAML in {path}{where}: {problem}") from None
    except OSError as e:
        raise ValueError(f"Cannot read config file {path}: {e}") from e


def load_from_env() -> dict[str, Any]:
    """Load non-credential configuration overrides from environment variables.

    Values stay strings: pydantic's lax mode converts ``"8000"`` to int and
    ``"true"`` to bool where the field type asks for it, and leaves
    digit-only strings (Zotero library ids) as strings where the field is a
    string. Credentials are not copied here; ``get_credential`` reads the
    environment at call time (see ``config/credentials.py``).
    ``PERSPICACITE_AUTH_TOKEN`` is kept: ``auth.token`` is Perspicacité's own
    secret, not a registry credential.
    """
    overrides: dict[str, dict[str, Any]] = {}

    # Map of env var -> config path.
    env_mappings = {
        "PERSPICACITE_SERVER_HOST": ("server", "host"),
        "PERSPICACITE_SERVER_PORT": ("server", "port"),
        "PERSPICACITE_MCP_ENABLED": ("mcp", "enabled"),
        "PERSPICACITE_MCP_PORT": ("mcp", "port"),
        "PERSPICACITE_DB_PATH": ("database", "path"),
        "PERSPICACITE_DB_CHROMA_PATH": ("database", "chroma_path"),
        "PERSPICACITE_LLM_DEFAULT_PROVIDER": ("llm", "default_provider"),
        "PERSPICACITE_LLM_DEFAULT_MODEL": ("llm", "default_model"),
        "PERSPICACITE_LOG_LEVEL": ("logging", "level"),
        "PERSPICACITE_AUTH_ENABLED": ("auth", "enabled"),
        "PERSPICACITE_AUTH_TOKEN": ("auth", "token"),
        "PERSPICACITE_ZOTERO_LIBRARY_ID": ("zotero", "library_id"),
        "PERSPICACITE_ZOTERO_LIBRARY_TYPE": ("zotero", "library_type"),
        "PERSPICACITE_ZOTERO_BASE_URL": ("zotero", "base_url"),
    }

    for env_var, (section, key) in env_mappings.items():
        if value := os.environ.get(env_var):
            overrides.setdefault(section, {})[key] = value

    return overrides


def resolve_config_path(path: str | None = None) -> Path | None:
    """The config file ``load_config(path)`` reads, or None for defaults only."""
    if path:
        return Path(path).expanduser()
    for search_path in get_config_search_paths():
        if load_yaml_file(search_path):
            return search_path
    return None


def load_config(path: str | None = None) -> Config:
    """
    Load configuration from layered sources.

    Loading order (later overrides earlier):
    1. Built-in defaults (from Config model)
    2. Config file(s) from search paths
    3. Environment variables

    Args:
        path: Optional explicit config file path

    Returns:
        Validated Config instance

    Raises:
        ValueError: If config file is invalid
        ValidationError: If config fails Pydantic validation
    """
    # Start with defaults (from Config model defaults)
    config_dict: dict[str, Any] = {}

    # Load from config file(s)
    if path:
        # Explicit path
        file_config = load_yaml_file(Path(path).expanduser())
        if file_config:
            config_dict.update(file_config)
    else:
        # Search paths
        for search_path in get_config_search_paths():
            file_config = load_yaml_file(search_path)
            if file_config:
                config_dict.update(file_config)
                break  # Use first found

    # Apply environment overrides
    env_overrides = load_from_env()
    _deep_merge(config_dict, env_overrides)

    # Create and validate config
    try:
        config = Config(**config_dict)
    except ValidationError as e:
        # The models set hide_input_in_errors, so the text carries no input
        # values; redact() is the second guard (known secrets from the raw
        # file and the environment, secret-looking query parameters).
        raise ValueError(f"Configuration validation failed: {redact(str(e), config_dict)}") from e
    # ``get_credential(name)`` with no config resolves against this one.
    set_active_config(config)
    return config


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> None:
    """Deep merge override into base dict."""
    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def save_config(config: Config, path: Path | None = None) -> None:
    """Save configuration to a YAML file readable by its owner only (mode 0600).

    Secrets are never written: every path from
    :func:`credentials.secret_paths` (``keys.<name>``, the legacy key
    fields, ``auth.token``) is dropped from the dumped dict. Keep keys in
    the environment or ``.env``, or add them to the file by hand.

    Args:
        config: Config to save
        path: Path to save to (default: ~/.config/perspicacite/config.yml)
    """
    if path is None:
        config_dir = Path.home() / ".config" / "perspicacite"
        config_dir.mkdir(parents=True, exist_ok=True)
        path = config_dir / "config.yml"

    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = config.model_dump(mode="json")
    _drop_secret_paths(config_dict)
    # Remove defaults to keep file minimal
    config_dict = _remove_defaults(config_dict)

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    # O_CREAT's mode applies to a new file only; tighten an existing one.
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_dict, f, default_flow_style=False, sort_keys=False)


def _drop_secret_paths(data: dict[str, Any]) -> None:
    """Remove every :func:`credentials.secret_paths` entry from a dumped config, in place."""
    for dotted in secret_paths():
        parts = dotted.split(".")
        node: Any = data
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(parts[-1], None)


def _remove_defaults(data: dict[str, Any]) -> dict[str, Any]:
    """Remove default values to keep config file minimal."""
    # For now, keep all values
    # TODO: Implement comparison with default Config to remove defaults
    return data

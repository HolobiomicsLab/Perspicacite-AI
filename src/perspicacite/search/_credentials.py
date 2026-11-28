"""Credential resolution helpers shared by the search providers.

Every search provider resolves its keys through the registry in
:mod:`perspicacite.config.credentials` (env > ``keys.<name>`` > legacy path).
Some providers also accept a key as a constructor argument; that argument is
treated as a config-layer value, so an environment variable still wins over it.
"""

from __future__ import annotations

from typing import Any

from perspicacite.config.credentials import get_credential


def resolve_credential(name: str, configured: str | None = None, config: Any = None) -> str:
    """Resolve credential ``name`` with an optional caller-supplied value.

    Precedence: environment (canonical name, then aliases) > ``configured`` >
    ``keys.<name>`` > legacy config paths of ``config`` (None = active config).

    Args:
        name: Registry name, e.g. ``"serpapi"``.
        configured: A value the caller read from configuration, or ``""``.
        config: Config used when ``configured`` is empty.

    Returns:
        The resolved value, or ``""`` when nothing is set.
    """
    configured = (configured or "").strip()
    if configured:
        # The caller's value takes the config layer: the env still wins.
        return get_credential(name, {"keys": {name: configured}}) or ""
    return get_credential(name, config) or ""

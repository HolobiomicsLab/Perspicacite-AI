"""Deep research is carried out by the caller's agent, not by the server.

The server mode stays in the code, off by default, so that earlier results can be
reproduced with ``rag_modes.deep_research_enabled: true``.
"""

from functools import cache
from pathlib import Path
from typing import Any

from perspicacite.models.rag import RAGMode

_MODES = {RAGMode.DEEP_RESEARCH, RAGMode.PROFOUND}
_RECIPE = Path(__file__).resolve().parents[1] / "mcp" / "deep_research_recipe.md"

MESSAGE = (
    "Deep research now runs in your own agent (Claude Code, Codex, Vibe or another), which "
    "searches with Perspicacité and writes the answer. Ask it to follow the deep research "
    "recipe of the perspicacite-mcp skill. Without an agent, use the advanced or "
    "literature_survey mode."
)


class DeepResearchOffError(ValueError):
    """The server was asked for deep research while the mode is off."""

    def __init__(self) -> None:
        super().__init__(MESSAGE)


def is_on(config: Any) -> bool:
    """Whether the configuration turns the server mode on."""
    modes = getattr(config, "rag_modes", None)
    return getattr(modes, "deep_research_enabled", False) is True


def is_off(config: Any, mode: Any) -> bool:
    """Whether ``mode``, a RAGMode or its name, is deep research and is not turned on."""
    return mode in _MODES and not is_on(config)


@cache
def recipe() -> str:
    """The instructions an agent follows, the same text as in the perspicacite-mcp skill."""
    return _RECIPE.read_text(encoding="utf-8")

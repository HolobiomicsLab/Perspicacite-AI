"""Sources that refused a call are left alone for a few minutes.

A search source that answers 429 usually keeps doing so for a while, and each
new attempt costs the whole search its time budget (30 to 40 s) for no result.
The first refusal pauses the source for the whole process; searches skip it and
say so. OpenAlex keeps its own rule in ``scilex_adapter``: its headers tell how
long its daily budget is spent.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

from perspicacite.logging import get_logger

logger = get_logger("perspicacite.search.source_pause")

PAUSE_S = 300.0

_UNTIL: dict[str, float] = {}
_LOCK = threading.Lock()


def pause_source(name: str, retry_after_s: float | None = None) -> None:
    """Skip ``name`` for ``PAUSE_S`` seconds, or longer if the source asks for it."""
    seconds = max(PAUSE_S, float(retry_after_s or 0))
    with _LOCK:
        _UNTIL[name] = max(_UNTIL.get(name, 0.0), time.monotonic() + seconds)
    logger.warning("search_source_paused", source=name, seconds=round(seconds))


def pause_remaining(name: str) -> int | None:
    """Seconds left before ``name`` is asked again, or None when it is not paused."""
    with _LOCK:
        until = _UNTIL.get(name)
        if until is None:
            return None
        left = until - time.monotonic()
        if left <= 0:
            _UNTIL.pop(name, None)
            return None
        return math.ceil(left)


def paused_warning(paused: dict[str, int]) -> dict[str, Any]:
    """Describe skipped sources, given ``{name: seconds left}``, to the caller."""
    return {
        "kind": "source_paused",
        "databases": sorted(paused),
        "retry_after_s": max(paused.values()),
        "advice": (
            "These databases refused a recent call and were not asked this time. "
            "The other databases answered. Leave these out until the delay has passed."
        ),
    }


def clear_pauses() -> None:
    """Forget every pause."""
    with _LOCK:
        _UNTIL.clear()

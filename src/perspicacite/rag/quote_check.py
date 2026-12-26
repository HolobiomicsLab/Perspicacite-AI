"""Check that quoted words are really in a paper. No model is involved.

Two texts match when they hold the same words, numbers and signs in the same
order. Case, punctuation, line breaks, hyphenation, typographic variants,
reference numbers and words that the writer added in square brackets are ignored.
"[M + H]+", "[13C]glucose" and "95% CI [3.3, 6.5]" are the authors' own brackets:
the paper tells them apart. A quote with one word changed is found next to the
authors' own sentence, and the difference is shown.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import product
from typing import Any

MIN_WORDS = 4
# Below this similarity, the closest passage is another sentence.
_ALTERED_FROM = 0.75
_DOTS = r"(?:…|\.{3})"
_ELLIPSIS = re.compile(rf"\s*(?:\[\s*{_DOTS}\s*\]|\(\s*{_DOTS}\s*\)|{_DOTS})\s*")
# A minus sign counts where it cannot be a hyphen or the exponent of a unit:
# after a comparison sign or an opening bracket, and before a decimal number.
_MINUS = (
    r"(?:(?<=[=<>≤≥≈(\[])|(?<=[=<>≤≥≈(\[]\s))[-\u2013\u2212](?=\d)"
    r"|(?<=\s)[-\u2013\u2212](?=\d+[.,]\d)"
)
_TOKEN = re.compile(rf"\d+(?:[.,]\d+)*|[^\W\d_]+|[<>=≤≥≈±%+]|{_MINUS}")
_REFERENCE_MARK = re.compile(r"\[\s*\d+(?:\s*[,;\u2013-]\s*\d+)*\s*\]")
_BRACKETS = re.compile(r"\[[^\]]{1,60}\]")
# With more brackets in one quote, all are kept or all are left out.
_MAX_BRACKETS = 5
_BROKEN_WORD = re.compile(r"(?<=[a-z])-\s*\n\s*(?=[a-z])")


@dataclass
class QuoteCheck:
    """Outcome for one quote: ``exact``, ``altered``, ``not_found`` or ``too_short``."""

    status: str
    source_text: str = ""
    differences: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return the non-empty fields."""
        row: dict[str, Any] = {"status": self.status}
        if self.source_text:
            row["source_text"] = self.source_text
        if self.differences:
            row["differences"] = self.differences
        return row


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u00ad", "")
    return _REFERENCE_MARK.sub(" ", _BROKEN_WORD.sub("", text))


def _tokens(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Return the comparable words of a cleaned text and where each one stands."""
    found = list(_TOKEN.finditer(text))
    words = [m.group().casefold() for m in found]
    return ["-" if word in "\u2013\u2212" else word for word in words], [m.span() for m in found]


def _readings(part: str) -> list[list[str]]:
    """Return the words of a quote with, then without, each group in square brackets."""
    groups = [m.span() for m in _BRACKETS.finditer(part)]
    size = len(groups)
    kept = [(True,) * size, (False,) * size]
    if size <= _MAX_BRACKETS:
        kept = list(product((True, False), repeat=size))
    readings = []
    for keeps in kept:
        text = part
        for (begin, end), keep in reversed(list(zip(groups, keeps, strict=True))):
            if not keep:
                text = f"{text[:begin]} {text[end:]}"
        readings.append(_tokens(text)[0])
    return readings


def _find(words: list[str], text: list[str], start: int) -> int:
    """Return the position after the first run of ``words`` in ``text``, or -1."""
    size = len(words)
    for i in range(start, len(text) - size + 1):
        if text[i] == words[0] and text[i : i + size] == words:
            return i + size
    return -1


def _closest(words: list[str], text: list[str]) -> tuple[int, int, float]:
    """Return the window of ``text`` most similar to ``words``, and its similarity.

    Windows are proposed by the quote's rarest words, so a long paper stays fast.
    """
    size, counts = len(words), Counter(text)
    known = sorted({w for w in words if counts[w]}, key=lambda w: counts[w])[:4]
    starts = {
        max(0, i - offset)
        for word in known
        for offset in (n for n, w in enumerate(words) if w == word)
        for i in (n for n, w in enumerate(text) if w == word)
    }
    best = (0, 0, 0.0)
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(words)
    for start in starts:
        window = text[start : start + size]
        matcher.set_seq1(window)
        if matcher.real_quick_ratio() <= best[2] or matcher.quick_ratio() <= best[2]:
            continue
        ratio = matcher.ratio()
        if ratio > best[2]:
            best = (start, start + len(window), ratio)
    return best


def _compare(
    words: list[str], text: list[str], start: int, end: int
) -> tuple[int, int, list[dict[str, str]]]:
    """Fit the window to the quote and list what differs."""
    slack = max(3, len(words) // 4)
    low, high = max(0, start - slack), min(len(text), end + slack)
    window = text[low:high]
    blocks = SequenceMatcher(None, window, words, autojunk=False).get_matching_blocks()[:-1]
    first, last = blocks[0], blocks[-1]
    head = first.a - first.b if first.a >= first.b else first.a
    tail = min(len(window), last.a + last.size + (len(words) - last.b - last.size))
    window = window[head:tail]
    changes = [
        {"quote": " ".join(words[b1:b2]), "source": " ".join(window[a1:a2])}
        for tag, a1, a2, b1, b2 in SequenceMatcher(
            None, window, words, autojunk=False
        ).get_opcodes()
        if tag != "equal"
    ]
    return low + head, low + tail, changes


def check_quote(quote: str, text: str) -> QuoteCheck:
    """Look for ``quote`` in ``text``. Parts around an ellipsis are found in order."""
    text = _clean(text)
    source, spans = _tokens(text)
    parts = [_readings(part) for part in _ELLIPSIS.split(_clean(quote))]
    parts = [readings for readings in parts if readings[0]]
    if sum(len(readings[0]) for readings in parts) < MIN_WORDS:
        return QuoteCheck("too_short")
    position, found_words, passages, changes = 0, 0, [], []
    for readings in parts:
        ends = ((_find(words, source, position), len(words)) for words in readings if words)
        after, size = next((found for found in ends if found[0] >= 0), (-1, 0))
        if after >= 0:
            position = after
            found_words += size
            continue
        closest = [
            (_closest(words, source), words) for words in (readings[0], readings[-1]) if words
        ]
        (start, end, ratio), words = max(closest, key=lambda found: found[0][2])
        if ratio < _ALTERED_FROM:
            return QuoteCheck("not_found")
        start, end, found = _compare(words, source, start, end)
        passages.append(" ".join(text[spans[start][0] : spans[end - 1][1]].split()))
        changes.extend(found)
    if not passages and found_words < MIN_WORDS:
        return QuoteCheck("too_short")
    if not passages:
        return QuoteCheck("exact")
    return QuoteCheck("altered", " … ".join(passages), changes)

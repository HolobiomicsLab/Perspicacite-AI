"""Check that quoted words are really in a paper. No model is involved.

Two texts match when they hold the same words and numbers in the same order, and no
minus sign is lost or added. Case, punctuation, line breaks, hyphenation, typographic
variants, reference numbers and words that the writer added in square brackets are
ignored. A bracket that holds a number or a charge, as in "[M + H]+", "[13C]glucose" and
"95% CI [3.3, 6.5]", is not such an addition: it must be in the paper. A quote with one
word changed is found next to the authors' own sentence, and the difference is shown.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import product
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

MIN_WORDS = 4
# Below this similarity, the closest passage is another sentence.
_ALTERED_FROM = 0.75
_DOTS = r"(?:…|\.{3})"
_ELLIPSIS = re.compile(rf"\s*(?:\[\s*{_DOTS}\s*\]|\(\s*{_DOTS}\s*\)|{_DOTS})\s*")
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[<>=≤≥≈±%+]")
_BROKEN_WORD = re.compile(r"(?<=[a-z])-\s*\n\s*(?=[a-z])")
# "[12, 14]" is a reference, unless it is the interval announced just before.
_NUMBERS_IN_BRACKETS = re.compile(
    r"(\b(?:CI|CrI|IQR|HDI|interval)s?\b[\s:,=]{0,3}\[\s*\d+\s*[,;\u2010\u2013-]\s*\d+\s*\])"
    r"|\[\s*\d+(?:\s*[,;\u2010\u2013-]\s*\d+)*\s*\]"
)
# "[T]he": the writer changed a capital letter.
_CHANGED_CAPITAL = re.compile(r"(?<!\w)\[([^\W\d_])\](?=[a-z])")
_BRACKETS = re.compile(r"\[[^\]]{1,60}\]")
# A number, a charge or a molecule (M) in a bracket is not a remark of the writer.
_MEASURE = re.compile(r"[\d+\u2212]|\bM\b(?!\.)")
# With more brackets in one quote, all are kept or all are left out.
_MAX_BRACKETS = 5

# The minus sign of a number is certain ("-"), possible ("?") or absent ("").
_DASH = re.compile(r"([-\u2010\u2013\u2212])(\s?)\.?$")
_COMPARED = re.compile(r"[=<>≤≥≈~(\[]\s?$")
_POWER_OR_LIST = re.compile(r"(?:[,;:/^]\s?|(?<!\d)10\s?|\d[eE]\s?)$")
_LITTLE_WORD = re.compile(
    r"\b(?:to|than|of|is|are|was|were|at|by|and|or|from|between|below|above|with)\s$"
)
_APART = re.compile(r"(?:^|\s)$")
_UNIT_AFTER = re.compile(r"\s?[°%‰]")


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


@dataclass
class _Words:
    """The comparable words of a text, where each one stands, and its minus sign."""

    text: str
    words: list[str]
    spans: list[tuple[int, int]]
    signs: list[str]

    def shown(self, begin: int, end: int) -> str:
        """Return some of the words with their certain signs."""
        pairs = zip(self.signs[begin:end], self.words[begin:end], strict=True)
        return " ".join(f"-{word}" if sign == "-" else word for sign, word in pairs)


@dataclass
class _Reading:
    """A part of a quote, and whether a remark was left out before or after its words."""

    quote: _Words
    cut_before: bool
    cut_after: bool


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u00ad", "")
    text = _CHANGED_CAPITAL.sub(r"\1", _BROKEN_WORD.sub("", text))
    return _NUMBERS_IN_BRACKETS.sub(lambda found: found[1] or " ", text)


def _words(text: str, quoted: bool = False) -> _Words:
    """Return the comparable words of a cleaned text."""
    found = list(_TOKEN.finditer(text))
    signs = [_sign(text, *m.span(), quoted) if m.group()[0].isdigit() else "" for m in found]
    spans = [m.span() for m in found]
    for n, sign in enumerate(signs):
        if sign == "-":  # a passage that begins with a negative number shows its sign
            begin, end = spans[n]
            spans[n] = _DASH.search(text, max(0, begin - 3), begin).start(), end
    return _Words(text, [m.group().casefold() for m in found], spans, signs)


def _sign(text: str, begin: int, end: int, quoted: bool) -> str:
    """Tell whether the number at ``begin`` is negative: ``-``, perhaps ``?``, or no.

    A dash can also be a hyphen ("COVID-19", often read as "COVID -19"), a range or the
    exponent of a unit. Those who quote write a hyphen for all of them, but set it apart
    only before a negative number.
    """
    dash = _DASH.search(text, max(0, begin - 3), begin)
    if not dash:
        return ""
    before, number = text[max(0, dash.start() - 9) : dash.start()], text[begin:end]
    minus = dash[1] == "\u2212"
    if _COMPARED.search(before):
        return "-"
    if dash[2] and not minus:  # "in men - 24 in all"
        return "?"
    if _POWER_OR_LIST.search(before) or _LITTLE_WORD.search(before):
        return "-"
    if not _APART.search(before):  # "7.4-7.6", "min-1"
        return "?"
    if quoted or minus or not number.isdigit() or _UNIT_AFTER.match(text, end):
        return "-"
    return "?"


def _readings(part: str) -> list[_Reading]:
    """Return a part of a quote with, then without, each remark in square brackets."""
    remarks = [
        found.span()
        for found in _BRACKETS.finditer(part)
        if not _MEASURE.search(found.group())
        and not re.match(r"[\w+\u2212\u2013-]", part[found.end() :])
    ]
    kept = [(True,) * len(remarks), (False,) * len(remarks)]
    if len(remarks) <= _MAX_BRACKETS:
        kept = list(product((True, False), repeat=len(remarks)))
    first = bool(remarks) and not _TOKEN.search(part[: remarks[0][0]])
    last = bool(remarks) and not _TOKEN.search(part[remarks[-1][1] :])
    readings = []
    for keeps in kept:
        text = part
        for (begin, end), keep in reversed(list(zip(remarks, keeps, strict=True))):
            if not keep:
                text = f"{text[:begin]} {text[end:]}"
        words = _words(text, quoted=True)
        readings.append(_Reading(words, first and not keeps[0], last and not keeps[-1]))
    return readings


def _places(reading: _Reading, source: _Words, start: int) -> Iterator[tuple[int, int, bool]]:
    """Yield each run of the paper that holds the words of a reading, whatever their signs.

    The last value tells whether the paper has its own bracket where a remark was left out.
    """
    words, size = reading.quote.words, len(reading.quote.words)
    for i in range(start, len(source.words) - size + 1 if size else 0):
        if source.words[i] == words[0] and source.words[i : i + size] == words:
            before = source.text[: source.spans[i][0]].rstrip(" \t\n(,;")
            after = source.text[source.spans[i + size - 1][1] :].lstrip(" \t\n),;")
            replaced = (reading.cut_before and before.endswith("]")) or (
                reading.cut_after and after.startswith("[")
            )
            yield i, i + size, replaced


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


def _fit(words: list[str], text: list[str], start: int, end: int) -> tuple[int, int]:
    """Move the ends of a window of ``text`` to where the quote begins and ends."""
    slack = max(3, len(words) // 4)
    low, high = max(0, start - slack), min(len(text), end + slack)
    window = text[low:high]
    blocks = SequenceMatcher(None, window, words, autojunk=False).get_matching_blocks()[:-1]
    first, last = blocks[0], blocks[-1]
    head = first.a - first.b if first.a >= first.b else first.a
    tail = min(len(window), last.a + last.size + (len(words) - last.b - last.size))
    return low + head, low + tail


def _differences(quote: _Words, source: _Words, start: int, end: int) -> list[dict[str, str]]:
    """List the words, numbers and minus signs that differ, in the order of the text."""
    changes = []
    matcher = SequenceMatcher(None, source.words[start:end], quote.words, autojunk=False)
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag != "equal":
            pairs = [((b1, b2), (start + a1, start + a2))]
        else:
            pairs = [
                ((b, b + 1), (a, a + 1))
                for a, b in zip(range(start + a1, start + a2), range(b1, b2), strict=True)
                if {source.signs[a], quote.signs[b]} == {"-", ""}
            ]
        changes += [{"quote": quote.shown(*q), "source": source.shown(*s)} for q, s in pairs]
    return changes


def _exact_place(readings: list[_Reading], source: _Words, start: int) -> tuple[int, int] | None:
    """Return where a part of a quote stands in the paper, words and signs alike."""
    for reading in readings:
        for begin, end, replaced in _places(reading, source, start):
            if not replaced and not _differences(reading.quote, source, begin, end):
                return begin, end
    return None


def _closest_place(
    readings: list[_Reading], source: _Words, start: int
) -> tuple[_Words, int, int] | None:
    """Return the reading closest to the paper and where it stands, unless none is close."""
    own_bracket = False
    for reading in readings:
        for begin, end, replaced in _places(reading, source, start):
            if not replaced:  # only a minus sign differs
                return reading.quote, begin, end
            own_bracket = True
    quotes = [reading.quote for reading in readings[:1] + ([] if own_bracket else readings[-1:])]
    closest = [(_closest(quote.words, source.words), quote) for quote in quotes]
    (begin, end, ratio), quote = max(closest, key=lambda found: found[0][2])
    if ratio < _ALTERED_FROM and not own_bracket:
        return None
    return quote, *_fit(quote.words, source.words, begin, end)


def check_quote(quote: str, text: str) -> QuoteCheck:
    """Look for ``quote`` in ``text``. Parts around an ellipsis are found in order."""
    source = _words(_clean(text))
    parts = [_readings(part) for part in _ELLIPSIS.split(_clean(quote))]
    parts = [readings for readings in parts if readings[0].quote.words]
    if sum(len(readings[0].quote.words) for readings in parts) < MIN_WORDS:
        return QuoteCheck("too_short")
    position, found_words, passages, changes = 0, 0, [], []
    for readings in parts:
        exact = _exact_place(readings, source, position)
        if exact:
            found_words += exact[1] - exact[0]
            position = exact[1]
            continue
        if not readings[-1].quote.words:  # nothing but a remark of the writer
            continue
        closest = _closest_place(readings, source, position)
        if not closest:
            return QuoteCheck("not_found")
        written, begin, end = closest
        passage = source.text[source.spans[begin][0] : source.spans[end - 1][1]]
        passages.append(" ".join(passage.split()))
        changes.extend(_differences(written, source, begin, end))
    if not passages and found_words < MIN_WORDS:
        return QuoteCheck("too_short")
    if not passages:
        return QuoteCheck("exact")
    return QuoteCheck("altered", " … ".join(passages), changes)

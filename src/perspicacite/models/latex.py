"""Plain text from the LaTeX that BibTeX files hold in their names, titles and abstracts."""

from __future__ import annotations

import html
import re
import unicodedata
from functools import cache

# Accent commands, with the combining character that stands after its letter.
_ACCENTS = {
    "`": "\u0300",
    "'": "\u0301",
    "^": "\u0302",
    "~": "\u0303",
    "=": "\u0304",
    "u": "\u0306",
    ".": "\u0307",
    '"': "\u0308",
    "r": "\u030a",
    "H": "\u030b",
    "v": "\u030c",
    "d": "\u0323",
    "c": "\u0327",
    "k": "\u0328",
    "b": "\u0331",
}
_LETTER = r"(\\[ij](?![A-Za-z])|[^\W\d_][\u0300-\u036f]*)"
_SIGN_ACCENT = re.compile(rf"\\([`'^~=.\"])\s*(?:\{{\s*{_LETTER}\s*\}}|{_LETTER})")
_WORD_ACCENT = re.compile(rf"\\([urHvdckb])(?:\s*\{{\s*{_LETTER}\s*\}}|\s+{_LETTER})")
_COMMAND = re.compile(r"\\([A-Za-z]+)\s*(?:\{\})?")
_ESCAPED = re.compile(r"\\([&%$#_])")
_FORMULA = re.compile(r"(?<!\\)\$(?=\S)([^$]*?)(?<=[^\s\\])\$(?!\d)")
# An unbreakable space. Between two figures, the sign more often gives a range.
_TIE = re.compile(r"(?<=[^\s\d])~(?=\S)|(?<=\d)~(?=[^\s\d])")
_TAG = re.compile(
    r"</?(?:i|b|u|em|strong|small|span|sub|sup|scp|(?:mml|jats):[\w-]+)(?:\s[^<>]*=[^<>]*)?/?>",
    re.IGNORECASE,
)

# Commands that the table of bibtexparser lacks.
_MORE_COMMANDS = {
    "dh": "ð",
    "ge": "≥",
    "j": "ȷ",
    "le": "≤",
    "textgreater": ">",
    "textless": "<",
    "textmu": "µ",
    "textquotedblleft": "“",
    "textquotedblright": "”",
    "textquoteleft": "\u2018",
    "textquoteright": "\u2019",
    "textquotesingle": "'",
    "textunderscore": "_",
    "times": "\u00d7",
}


@cache
def _commands() -> dict[str, str]:
    """Return the character of each LaTeX command that stands for one."""
    from bibtexparser.latexenc import unicode_to_latex_map

    known: dict[str, str] = {}
    for character, latex in unicode_to_latex_map.items():
        name = re.fullmatch(r"[{$]?\\([A-Za-z]+)[}$]?", latex.strip())
        if name:
            known.setdefault(name[1], character)
    return known | _MORE_COMMANDS


def _accented(found: re.Match[str]) -> str:
    letter = (found[2] or found[3]).removeprefix("\\")
    return unicodedata.normalize("NFC", letter + _ACCENTS[found[1]])


def _decode(value: str) -> str:
    """Turn commands into characters. The braces that group words stay."""
    if "\\" not in value and "$" not in value:
        return value
    value = _FORMULA.sub(lambda found: re.sub(r"[\^_]", "", found[1]) + "{}", value)
    before = None
    while value != before:  # an accent may stand on an accented letter
        before = value
        value = _WORD_ACCENT.sub(_accented, _SIGN_ACCENT.sub(_accented, value))
    value = _COMMAND.sub(lambda found: _commands().get(found[1], ""), value)
    value = _ESCAPED.sub(r"\1", value)
    value = re.sub(r"\\[,;: ]?", " ", re.sub(r"\\[-/!]", "", value))
    return re.sub(r"\{([^\W\d_]?)\}", r"\1", value)


def latex_to_text(value: str) -> str:
    """Return a field of a BibTeX entry as plain text.

    Accents and symbols become characters, formatting commands and braces go, as do the HTML tags
    that publishers leave in titles.
    """
    text = re.sub(r"[{}]", "", _decode(value))
    text = _TIE.sub(" ", text).replace("---", "\u2014").replace("--", "\u2013")
    return " ".join(html.unescape(_TAG.sub("", text)).split())


def bibtex_names(field: str) -> list[tuple[str, str | None, str]]:
    """Return the (full name, given name, family name) of each author of a BibTeX field.

    A name between braces is that of an organisation, and stays whole.
    """
    names = []
    for part in re.split(r"(?:^|\s+)and(?:\s+|$)(?![^{]*\})", _decode(field).strip()):
        whole = re.fullmatch(r"\{[^{}]*\}", part)
        pieces = [latex_to_text(piece) for piece in part.split(",")]
        if whole or (len(pieces) == 1 and " " not in pieces[0]):
            name = latex_to_text(part)
            if name and name.lower() != "others":
                names.append((name, None, name))
            continue
        if len(pieces) == 1:  # Given Family
            given, family = pieces[0].rsplit(" ", 1)
            names.append((pieces[0], given, family))
            continue
        family, *suffix, given = pieces  # Family, Jr, Given
        names.append((" ".join(filter(None, (given, family, *suffix))), given or None, family))
    return names

"""Check every inline citation link of an answer against the retrieved sources.

The modes ask the model to write Markdown links with an author, a year and a DOI. Those can be
wrong. Here the address and the hover title come from the server's metadata, a wrong author or
year is corrected, and a DOI that was never retrieved loses its link and says so.

This checks the identity of a reference. It does not check that the paper supports the sentence.
Links to other web pages are left as they are. A DOI written outside a link is left in the text,
and named in a closing note when the model read it nowhere.
"""

import re
import unicodedata
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import unquote

from perspicacite.logging import get_logger
from perspicacite.rag.utils import clean_scholar_author_blob, strip_bibtex_braces

logger = get_logger(__name__)

MAX_LINK_CHARS = 4000
MIN_TITLE_WORDS = 2
# Shorter DOI ends, such as `n71`, could be found in a file name by chance.
MIN_DOI_END = 8
PLACEHOLDERS = {"author", "authors", "unknown", "surname", "year", "et", "al", "n", "d", "nd"}
NOT_FOUND = " [reference not found in the retrieved sources]"
UNREAD = "\n\n*DOI not found in the retrieved sources: {}.*"
AMBIGUOUS = " [reference unclear: the text and the link name different sources]"

_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>\]}]+", re.I)
_DOI_ADDRESS = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:)?(10\.\d{4,9}/\S+)", re.I)
_DOI_SITE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/?|doi:)", re.I)
# Preprint DOIs that state their date: arXiv `2605.24018`, bioRxiv and medRxiv `2021.07.22.453446`.
_DATED_DOI = re.compile(
    r"10\.48550/arxiv\.(\d\d)(?:0[1-9]|1[0-2])\.\d{4,5}|10\.\d{4,9}/(20\d\d)\.\d\d\.\d\d\.\d+", re.I
)
_YEAR = re.compile(r"\b(?:1[89]|20)\d\d\b")
_CITATION_LABEL = re.compile(r"\b(?:1[89]|20)\d\d\b|\bet al\b", re.I)
_LABEL = r"\[((?:\\.|[^\[\]\\]|\[(?:\\.|[^\[\]\\])*\])*)\]"
_URL = r"<[^<>\n]*>|(?:\\.|[^\s()\\]|\((?:\\.|[^\s()\\]|\([^\s()]*\))*\))*"
_LINK = re.compile(rf"{_LABEL}\([ \t]*({_URL})(?:\s+(?:\"[^\n]*\"|'[^\n]*'))?\s*\)", re.S)
_CLOSED_LABEL = re.compile(_LABEL, re.S)
_PARTS = re.compile(r"[^\W_]+")
_FILE_ENDINGS = {"md", "pdf", "html", "htm", "xml", "txt", "full", "abstract"}


@dataclass
class LinkReport:
    """What happened to the links of one answer."""

    resolved: int = 0
    relabeled: int = 0
    unresolved: int = 0
    given: int = 0
    external: int = 0
    unresolved_urls: list[str] = field(default_factory=list)


@dataclass
class Reference:
    """Metadata of one retrieved source. Missing fields stay empty."""

    title: str = ""
    author: str = ""
    several_authors: bool = False
    year: str = ""
    journal: str = ""
    doi: str = ""
    url: str = ""
    identifiers: tuple[str, ...] = ()

    def complete_with(self, other: "Reference") -> None:
        """Fill the empty fields from another record of the same paper."""
        if not self.author:
            self.author, self.several_authors = other.author, other.several_authors
        for name in ("title", "year", "journal", "url"):
            setattr(self, name, getattr(self, name) or getattr(other, name))

    def named_in(self, label: str) -> bool:
        """The label carries a name of the first author and the year, as far as they are known."""
        return all(self._matches(label))

    def partly_named_in(self, label: str) -> bool:
        """One of the two is right, so the other one can be corrected."""
        known = (bool(self.author), bool(self.year))
        return any(k and m for k, m in zip(known, self._matches(label), strict=True))

    def _matches(self, label: str) -> tuple[bool, bool]:
        words = set(_words(label))
        names = _name_words(self.author)
        return not names or bool(names & words), not self.year or self.year in words

    def titled_in(self, label: str) -> bool:
        """The label opens with the title, or with the first words of it."""
        named, title = [w for w in _words(label) if not w.isdigit()], _words(self.title)
        size = min(len(named), len(title))
        return size >= MIN_TITLE_WORDS and named[:size] == title[:size]

    @property
    def label(self) -> str:
        """`(Author et al., Year)`. A name without a comma is shown whole, never guessed."""
        name = self.author.split(",")[0].strip() or "Author unknown"
        return f"({name}{' et al.' if self.several_authors else ''}, {self.year or 'n.d.'})"

    def link(self, label: str) -> str:
        """Markdown link with the address and the hover title of the index.

        A source known only by an internal identifier has no address, so its label stays plain.
        """
        address = f"https://doi.org/{self.doi}" if self.doi else self.url
        if not address:
            return label
        parts = [p.rstrip(". ") for p in (self.title, self.year, self.journal) if p]
        hover = ". ".join(parts).replace("\\", "").replace('"', "'")
        return f'[{label}]({address} "{hover}.")' if hover else f"[{label}]({address})"


def _plain(text: str) -> str:
    letters = unicodedata.normalize("NFD", text)
    return "".join(c for c in letters if not unicodedata.combining(c)).casefold()


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", _plain(text))


def _name_words(author: str) -> set[str]:
    """Words of a name, without initials unless there is nothing else."""
    words = re.findall(r"\w+", author)
    return {_plain(w) for w in words if len(w) > 1 and not w.isupper()} or set(map(_plain, words))


def _first_author(authors: Any) -> tuple[str, bool]:
    """First author as written in the metadata, and whether others follow."""
    items = [authors] if isinstance(authors, str) else list(authors or [])
    items = [strip_bibtex_braces(clean_scholar_author_blob(str(a))) for a in items if a]
    if not items:
        return "", False
    first, *others = re.split(r"\s+and\s+|;", items[0])
    parts = [p.strip() for p in first.split(",") if p.strip()]
    # "Lowry, Oliver" is one person. "R Tautenhahn, C Bottcher" is a list.
    if len(parts) == 2 and min(len(p.split()) for p in parts) == 1:
        return ", ".join(parts), bool(others or items[1:])
    return parts[0] if parts else "", bool(others or items[1:] or parts[1:])


def _doi_of(address: str) -> str:
    """The DOI of a doi.org address or of a bare DOI, lower case, else an empty string."""
    found = _DOI_ADDRESS.fullmatch(unquote(address.strip()))
    if not found:
        return ""
    doi = found[1].split("?")[0].split("#")[0].rstrip(".,;:")
    return doi.rstrip(")").lower() if doi.count(")") > doi.count("(") else doi.lower()


def _dois_in(text: str) -> set[str]:
    return {doi for match in _DOI.findall(text) if (doi := _doi_of(match))}


def _year_of(doi: str) -> str:
    """Year stated by the DOI of a preprint, else an empty string."""
    found = _DATED_DOI.match(doi)
    if not found:
        return ""
    return found[2] or f"20{found[1]}"


def _is_filed_under(doi: str, name: str) -> bool:
    """Whether an address or a file name ends with the last part of this DOI.

    A page saved without metadata keeps its address as a title, such as
    `nature.com_articles_s41467_025_59231_1.md`. The whole end must agree, so that a truncated
    DOI is not taken for the real one.
    """
    end = [w.casefold() for w in _PARTS.findall(doi.partition("/")[2])]
    parts = [w.casefold() for w in _PARTS.findall(name)]
    while parts and parts[-1] in _FILE_ENDINGS:
        parts.pop()
    letters = "".join(end)
    is_specific = len(letters) >= MIN_DOI_END and any(c.isdigit() for c in letters)
    return is_specific and parts[-len(end) :] == end


def _passage(document: Any) -> str:
    """The text of a document as the model could read it."""
    record = getattr(document, "chunk", document)
    fields = ("full_text", "text", "chunk_text", "abstract", "claims")
    return "\n".join(str(_field(record, name) or "") for name in fields)


def _same_page(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.strip()).rstrip("/")


def _field(record: Any, name: str) -> Any:
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


def _reference(document: Any) -> Reference:
    """Read a source object, a paper dict or a retrieved chunk."""
    record = getattr(document, "chunk", document)
    if not (_field(record, "title") or _field(record, "doi")):
        record = _field(record, "metadata") or record

    def get(name: str) -> Any:
        return _field(record, name)

    author, several = _first_author(get("authors"))
    year = re.search(r"\d{4}", str(get("year") or ""))
    url = str(get("url") or "")
    doi = _doi_of(str(get("doi") or "")) or _doi_of(url)
    return Reference(
        title=" ".join(strip_bibtex_braces(str(get("title") or "")).split()),
        author=author,
        several_authors=several,
        year=year[0] if year else _year_of(doi),
        journal=" ".join(strip_bibtex_braces(str(get("journal") or "")).split()),
        doi=doi,
        url=url,
        identifiers=tuple(str(get(name)).lower() for name in ("doi", "paper_id") if get(name)),
    )


class LinkIndex:
    """Every source shown to the model, by DOI and by address.

    `given` is text the model received from the user or from earlier turns. A DOI found there was
    not invented by the model, even if this search did not retrieve it.
    """

    def __init__(self, documents: Iterable[Any], given: str = "") -> None:
        self.references: list[Reference] = []
        self._known: dict[str, Reference] = {}
        self._given = _dois_in(given)
        self._quoted: set[str] = set()
        for document in documents:
            reference = _reference(document)
            self._quoted |= _dois_in(_passage(document))
            keys = [reference.doi, _same_page(reference.url), *reference.identifiers]
            keys = [k for k in keys if k]
            known = next((self._known[k] for k in keys if k in self._known), None)
            if known:
                known.complete_with(reference)
            else:
                self.references.append(reference)
            for key in keys:
                self._known.setdefault(key, known or reference)

    def unread_dois(self, text: str) -> list[str]:
        """DOIs of an answer that no source, passage or earlier turn contains."""
        read = self._given | self._quoted | self._known.keys()
        return sorted(_dois_in(text) - read)

    def resolve(self, label: str, address: str, original: str, report: LinkReport) -> str:
        """The text to show for one link."""
        address = re.sub(r"\\(.)", r"\1", address.strip("<>"))
        doi = _doi_of(address)
        site = _DOI_SITE.match(address)
        target = unquote(address[site.end() :]).lower() if site else _same_page(address)
        reference = self._known.get(doi or target) or self._saved_page(doi)
        if reference:
            return self._show(label, reference, address, report)
        if doi in self._given and doi:
            report.given += 1
            return original
        if not site and address not in ("", "#"):
            report.external += 1
            return original
        without_doi = [r for r in self.references if not r.doi and r.author and r.named_in(label)]
        if not site and len(without_doi) == 1:
            report.resolved += 1
            return label
        return self._refuse(label, address, NOT_FOUND, report)

    def _saved_page(self, doi: str) -> Reference | None:
        """The only source without a DOI whose address or file name carries this one."""
        named = [
            r
            for r in self.references
            if not r.doi and (_is_filed_under(doi, r.url) or _is_filed_under(doi, r.title))
        ]
        if not doi or len(named) != 1:
            return None
        named[0].doi = doi
        self._known[doi] = named[0]
        return named[0]

    def _show(self, label: str, reference: Reference, address: str, report: LinkReport) -> str:
        """Keep a right label, complete or correct one, and refuse to choose between two sources."""
        is_citation = _CITATION_LABEL.search(label)
        if not is_citation or reference.named_in(label) or reference.titled_in(label):
            report.resolved += 1
            return reference.link(label)
        is_empty = all(w in PLACEHOLDERS or w.isdigit() for w in _words(label))
        others = [r for r in self.references if r is not reference]
        names_another = any(
            (r.author and r.year and r.named_in(label)) or r.titled_in(label) for r in others
        )
        if not is_empty and not names_another and not reference.author:
            # Only the year is known, so only the year can be corrected.
            report.relabeled += 1
            return reference.link(_YEAR.sub(reference.year, label))
        if not is_empty and (names_another or not reference.partly_named_in(label)):
            return self._refuse(label, address, AMBIGUOUS, report)
        report.relabeled += 1
        return reference.link(reference.label)

    @staticmethod
    def _refuse(label: str, address: str, reason: str, report: LinkReport) -> str:
        report.unresolved += 1
        report.unresolved_urls.append(address)
        return label + reason


class LinkStream:
    """Resolve links in a text that arrives in pieces.

    One character at a time, so the way the text is cut never changes the result. Only an open
    link or an open inline code is held back. Code and images pass unchanged.
    """

    def __init__(self, index: LinkIndex) -> None:
        self.report = LinkReport()
        self._index = index
        self._held = ""
        self._out: list[str] = []
        self._line = ""
        self._fence = ""
        self._is_escaped = False
        self._is_image = False

    def feed(self, chunk: str) -> str:
        """Add a piece of text and return what can be shown now."""
        waiting = list(reversed(chunk))
        while waiting:
            self._read(waiting.pop(), waiting)
        return self._flush()

    def close(self) -> str:
        """Return what was still held back."""
        while self._held:
            if self._is_code_closed(self._held):
                self._emit(self._held)
                self._held = ""
            else:
                waiting: list[str] = []
                self._release(waiting)
                while waiting:
                    self._read(waiting.pop(), waiting)
        return self._flush()

    def _flush(self) -> str:
        text = "".join(self._out)
        self._out.clear()
        return text

    def _emit(self, text: str) -> None:
        self._out.append(text)
        self._line = (self._line + text).rsplit("\n", 1)[-1]

    def _read(self, char: str, waiting: list[str]) -> None:
        if self._fence:
            self._read_fenced(char)
        elif not self._held:
            self._read_plain(char)
        elif self._held[0] == "[":
            self._read_link(char, waiting)
        else:
            self._read_code(char, waiting)

    def _read_plain(self, char: str) -> None:
        if not self._is_escaped and (char in "[`" or (char == "~" and not self._line.strip())):
            self._held = char
            return
        self._is_image = char == "!" and not self._is_escaped
        self._is_escaped = char == "\\" and not self._is_escaped
        self._emit(char)

    def _read_fenced(self, char: str) -> None:
        line = self._line.strip()
        self._emit(char)
        if char == "\n" and set(line) == {self._fence[0]} and len(line) >= len(self._fence):
            self._fence = ""

    def _read_code(self, char: str, waiting: list[str]) -> None:
        """Inline code, or the first line of a fenced block, held until its kind is known."""
        held = self._held
        is_plain_tilde = set(held) == {"~"} and len(held) < 3
        if char != held[-1] and (is_plain_tilde or self._is_code_closed(held)):
            self._emit(held)
            self._held = ""
            self._is_image = False
            waiting.append(char)
            return
        self._held += char
        if char == "\n" and self._is_fence_opening(self._held):
            self._fence = self._held[: self._opening_size(self._held)]
            self._emit(self._held)
            self._held = ""
        elif char == "\n" or len(self._held) > MAX_LINK_CHARS:
            self._release(waiting)

    @staticmethod
    def _opening_size(held: str) -> int:
        return len(held) - len(held.lstrip(held[0]))

    def _is_fence_opening(self, held: str) -> bool:
        """Three marks at the start of a line, without a backtick later on that line."""
        size = self._opening_size(held)
        return size >= 3 and not self._line.strip() and "`" not in held[size:]

    @staticmethod
    def _is_code_closed(held: str) -> bool:
        opening = LinkStream._opening_size(held)
        closing = len(held) - len(held.rstrip("`"))
        return held[0] == "`" and opening < len(held) and opening == closing

    def _read_link(self, char: str, waiting: list[str]) -> None:
        self._held += char
        held = self._held
        if char == ")" and (link := _LINK.fullmatch(held)) and "](" not in link[1]:
            self._held = ""
            is_image, self._is_image = self._is_image, False
            shown = held if is_image else self._index.resolve(link[1], link[2], held, self.report)
            self._emit(shown)
            return
        closed = _CLOSED_LABEL.match(held) if held[-2] == "]" else None
        is_text = closed and closed.end() == len(held) - 1 and char != "("
        if is_text or held.endswith("\n\n") or len(held) > MAX_LINK_CHARS:
            self._release(waiting)

    def _release(self, waiting: list[str]) -> None:
        """The held text was not a link or a code. Show its opening and read the rest again."""
        held, self._held = self._held, ""
        size = 1 if held[0] == "[" else self._opening_size(held)
        self._is_image = False
        self._emit(held[:size])
        waiting.extend(reversed(held[size:]))


class CitationLinks:
    """The link check of one answer, whole or streamed."""

    def __init__(self, documents: Iterable[Any], request: Any, *, mode: str) -> None:
        turns = getattr(request, "conversation_history", None) or []
        given = [request.query, *(str(turn.get("content", "")) for turn in turns)]
        self._index = LinkIndex(documents, "\n".join(given))
        self._mode = mode

    def resolve(self, text: str) -> str:
        """Check a complete answer."""
        stream = LinkStream(self._index)
        shown = stream.feed(text) + stream.close()
        self._log(stream.report)
        return shown + self._note(shown)

    async def stream(self, chunks: AsyncIterable[str]) -> AsyncIterator[str]:
        """Check an answer while it arrives. Never yields an empty piece."""
        stream, body = LinkStream(self._index), ""
        async for chunk in chunks:
            if shown := stream.feed(chunk):
                body += shown
                yield shown
        tail = stream.close()
        if tail := tail + self._note(body + tail):
            yield tail
        self._log(stream.report)

    def _note(self, shown: str) -> str:
        unread = self._index.unread_dois(shown)
        return UNREAD.format(", ".join(unread)) if unread else ""

    def _log(self, report: LinkReport) -> None:
        logger.info("citation_links", mode=self._mode, **asdict(report))

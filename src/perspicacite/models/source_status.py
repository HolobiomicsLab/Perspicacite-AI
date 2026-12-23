"""Facts about a source that its reader should see. Unknown stays None, and nothing is ranked."""

import re
from typing import Any
from urllib.parse import urlsplit

_PREPRINT_DOI = re.compile(
    r"10\.(?:48550/"  # arXiv
    r"|1101/(?:\d{6}(?!\d)|\d{4}\.\d\d\.\d\d\.)"  # bioRxiv, medRxiv, not the journals of the prefix
    r"|64898/\d{4}\.\d\d\.\d\d\."  # bioRxiv, medRxiv, newer prefix
    r"|26434/"  # ChemRxiv
    r"|21203/rs\."  # Research Square
    r"|20944/preprints"  # Preprints.org
    r"|22541/au\."  # Authorea
    r"|2139/ssrn\.)",  # SSRN
    re.IGNORECASE,
)
_PREPRINT_NAME = re.compile(r"\b(?:a|bio|med|chem)rxiv\b", re.IGNORECASE)
_HOSTS = {
    "arxiv.org": "preprint",
    "biorxiv.org": "preprint",
    "medrxiv.org": "preprint",
    "chemrxiv.org": "preprint",
    "youtube.com": "video",
    "youtu.be": "video",
}
_TYPES = {
    "preprint": "preprint",
    "postedcontent": "preprint",
    "journalarticle": "journal_article",
    "article": "journal_article",
    "conferencepaper": "conference_paper",
    "inproceedings": "conference_paper",
    "proceedingsarticle": "conference_paper",
    "book": "book",
    "booksection": "book",
    "bookchapter": "book",
    "incollection": "book",
    "inbook": "book",
    "thesis": "thesis",
    "phdthesis": "thesis",
    "mastersthesis": "thesis",
    "dissertation": "thesis",
    "report": "report",
    "techreport": "report",
    "videorecording": "video",
    "presentation": "talk",
    "computerprogram": "software",
    "software": "software",
    "dataset": "dataset",
}
_TYPE_FIELDS = ("item_type", "itemType", "entry_type", "type")


def publication_type(
    doi: str | None = None,
    url: str | None = None,
    metadata: dict[str, Any] | None = None,
    journal: str | None = None,
) -> str | None:
    """Kind of publication, when the DOI, the source database or the address states it.

    The DOI comes first, because databases often call a preprint an article. An address counts only
    without a DOI: a published paper may be read from its copy on a preprint server.
    """
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", (doi or "").strip(), flags=re.I)
    if _PREPRINT_DOI.match(doi) or _PREPRINT_NAME.search(journal or ""):
        return "preprint"
    for field in _TYPE_FIELDS:
        stated = re.sub(r"[^a-z]", "", str((metadata or {}).get(field) or "").lower())
        if stated in _TYPES:
            return _TYPES[stated]
    return None if doi else _HOSTS.get(_host(url))


def _host(url: str | None) -> str:
    try:
        host = urlsplit(url or "").hostname or ""
    except ValueError:
        return ""
    return re.sub(r"^(?:www|m|export)\.", "", host)


def text_tier(paper: dict[str, Any]) -> str | None:
    """Text the server held for this paper, as recorded, or its abstract when it is all there is.

    A recorded None means unknown. It is not replaced by a guess.
    """
    if (recorded := paper.get("content_type", "none")) != "none":
        return recorded and str(recorded)
    abstract, body = paper.get("abstract"), paper.get("full_text")
    return "abstract" if abstract and body in (None, "", abstract) else None

"""Warn about retracted sources, from a local copy of the public Retraction Watch list.

Crossref publishes the list every working day. Sources are matched on this machine, so no
reference of a collection is sent anywhere. Only retractions and expressions of concern are kept.
A source without a notice is not thereby reliable: the list is large, not complete.
"""

import asyncio
import csv
import json
import os
import re
import sqlite3
import time
import unicodedata
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable
from contextlib import closing
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from perspicacite.logging import get_logger
from perspicacite.models.rag import RAGResponse, StreamEvent

logger = get_logger("perspicacite.integrations.retraction_watch")

LIST_URL = "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"
RETRACTION, CONCERN = "retraction", "expression_of_concern"
_NATURES = {
    "Retraction": RETRACTION,
    "Expression of concern": CONCERN,
    "Correction": "correction",
    "Reinstatement": "reinstatement",
}
_LABELS = {RETRACTION: "Retracted", CONCERN: "Expression of concern"}
_COLUMNS = {
    "Title",
    "RetractionDate",
    "RetractionDOI",
    "OriginalPaperDOI",
    "RetractionNature",
    "Reason",
}
# Shorter titles, such as "Introduction", are shared by unrelated papers.
MIN_TITLE_LETTERS = 30
# The list held 74,926 notices in December 2026. Fewer than this means a truncated file.
MIN_NOTICES = 50_000
_DAY_SECONDS = 86_400
# After a failed download, wait before trying again.
_RETRY_SECONDS = 3_600
_CSV_FIELD_LIMIT = 10_000_000

Reference = tuple[str | None, str | None]  # DOI, title


def _doi_key(doi: str | None) -> str:
    bare = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)\s*", "", (doi or "").strip(), flags=re.I)
    return bare.lower().rstrip(".") if bare.startswith("10.") else ""


def _title_key(title: str | None) -> str:
    text = unicodedata.normalize("NFKC", re.sub(r"<[^>]+>", "", title or "")).casefold()
    key = "".join(re.findall(r"\w+", text))
    return key if len(key) >= MIN_TITLE_LETTERS else ""


def _iso_date(text: str) -> str:
    try:
        return datetime.strptime(text.split()[0], "%m/%d/%Y").date().isoformat()
    except (IndexError, ValueError):
        return ""


def _in_force(notices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The notice a reader should see for one paper, or None.

    A reinstatement cancels what came before it. A retraction outweighs an expression of concern.
    A later correction does not lift a concern, so its date is stated beside it.
    """
    standing: dict[str, Any] = {}
    for notice in sorted(notices, key=lambda n: n["date"]):
        if notice["kind"] == "reinstatement":
            standing = {}
        elif notice["kind"] == "correction":
            if CONCERN in standing:
                standing[CONCERN]["corrected"] = notice["date"]
        else:
            standing[notice["kind"]] = dict(notice)
    return standing.get(RETRACTION) or standing.get(CONCERN)


def build_list(source: Path, target: Path, *, min_notices: int = MIN_NOTICES) -> int:
    """Turn the published CSV into the local list, replaced in one step. Return its size."""
    csv.field_size_limit(_CSV_FIELD_LIMIT)
    papers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0
    with source.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if missing := _COLUMNS - set(reader.fieldnames or ()):
            raise ValueError(f"Retraction Watch list without columns {sorted(missing)}")
        for row in reader:
            total += 1
            kind = _NATURES.get((row["RetractionNature"] or "").strip())
            doi, title = _doi_key(row["OriginalPaperDOI"]), _title_key(row["Title"])
            if kind and (doi or title):
                papers[doi or title].append(
                    dict(
                        kind=kind,
                        date=_iso_date(row["RetractionDate"] or ""),
                        reasons=[r.strip() for r in (row["Reason"] or "").split(";") if r.strip()],
                        notice_doi=_doi_key(row["RetractionDOI"]) or None,
                        paper_doi=doi or None,
                        title=title,
                    )
                )
    if total < min_notices:
        raise ValueError(f"Retraction Watch list too short: {total} notices")
    standing = [notice for notices in papers.values() if (notice := _in_force(notices))]
    _write_list(standing, target)
    return len(standing)


def _own_file(target: Path, suffix: str) -> Path:
    """Working file beside the list. Two processes may refresh it at the same time."""
    return target.with_name(f"{target.name}.{os.getpid()}.{suffix}")


def _write_list(standing: list[dict[str, Any]], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    draft = _own_file(target, "new")
    with closing(sqlite3.connect(draft)) as base, base:
        base.execute("create table notices (doi text, title text, notice text)")
        base.executemany(
            "insert into notices values (?, ?, ?)",
            [(n["paper_doi"], n.pop("title"), json.dumps(n)) for n in standing],
        )
        base.execute("create index by_doi on notices (doi)")
        base.execute("create index by_title on notices (title)")
    draft.replace(target)


class RetractionList:
    """The local list. Without a file, nothing is matched and ``available`` is False."""

    def __init__(self, path: Path, max_age_days: float = 1):
        self.path = Path(path)
        self.max_age_days = max_age_days
        self._refreshing: asyncio.Task | None = None
        self._next_attempt = 0.0

    @property
    def available(self) -> bool:
        return self.path.is_file()

    @property
    def updated(self) -> str | None:
        """Day of the last successful download."""
        if not self.available:
            return None
        return datetime.fromtimestamp(self.path.stat().st_mtime).date().isoformat()

    def find(self, doi: str | None = None, title: str | None = None) -> dict[str, Any] | None:
        """Notice for a source. ``match`` is "doi", or "title" when only the title agrees.

        A title match may be another version of the paper, such as its preprint, or a namesake.
        """
        doi_key, title_key = _doi_key(doi), _title_key(title)
        if not self.available or not (doi_key or title_key):
            return None
        try:
            with closing(sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)) as base:
                for match, key in (("doi", doi_key), ("title", title_key)):
                    row = (
                        key
                        and base.execute(
                            f"select notice from notices where {match} = ? limit 1", (key,)
                        ).fetchone()
                    )
                    if row:
                        return json.loads(row[0]) | {"match": match}
        except sqlite3.Error as error:
            logger.warning("retraction_list_unreadable", error=str(error))
        return None

    def check_import(self, references: Iterable[Reference]) -> dict[str, Any]:
        """Report for an import. References without a DOI or a long enough title are counted."""
        references = list(references)
        if not self.available:
            return {"status": "unavailable", "checked": 0, "notices": []}
        notices, not_checkable = [], 0
        for doi, title in references:
            if not (_doi_key(doi) or _title_key(title)):
                not_checkable += 1
            elif notice := self.find(doi, title):
                notices.append({"doi": doi, "title": title, **notice})
        return {
            "status": "checked",
            "list_date": self.updated,
            "checked": len(references) - not_checkable,
            "not_checkable": not_checkable,
            "notices": notices,
        }

    def _is_old(self) -> bool:
        if not self.available:
            return True
        return time.time() - self.path.stat().st_mtime > self.max_age_days * _DAY_SECONDS

    def refresh_in_background(self) -> None:
        """Start a download when the list is old and none is running. The old list keeps serving."""
        running = self._refreshing is not None and not self._refreshing.done()
        if running or time.monotonic() < self._next_attempt or not self._is_old():
            return
        self._next_attempt = time.monotonic() + _RETRY_SECONDS
        self._refreshing = asyncio.create_task(self.refresh())

    async def refresh(self, client: httpx.AsyncClient | None = None) -> bool:
        """Download and rebuild the list. On failure, keep the previous one and return False."""
        download = _own_file(self.path, "csv")
        logger.info("retraction_list_download_started", url=LIST_URL, size="about 70 MB")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            async with (
                client or httpx.AsyncClient(timeout=120, follow_redirects=True) as http,
                http.stream("GET", LIST_URL) as response,
            ):
                response.raise_for_status()
                with download.open("wb") as handle:
                    async for chunk in response.aiter_bytes():
                        handle.write(chunk)
            size = await asyncio.to_thread(build_list, download, self.path)
        except (httpx.HTTPError, OSError, ValueError, sqlite3.Error, csv.Error) as error:
            logger.warning("retraction_list_refresh_failed", error=str(error))
            return False
        finally:
            download.unlink(missing_ok=True)
            _own_file(self.path, "new").unlink(missing_ok=True)
        logger.info("retraction_list_refreshed", notices=size)
        return True


@lru_cache(maxsize=4)
def _shared(path: Path, max_age_days: float) -> RetractionList:
    return RetractionList(path, max_age_days)


def shared_list(owner: Any) -> RetractionList | None:
    """The list shared by the web app and the MCP server, or None when the check is off.

    ``owner`` is whatever holds the configuration. Without one, the answer goes on unchecked.
    """
    settings = getattr(getattr(owner, "config", None), "retraction_watch", None)
    if getattr(settings, "enabled", False) is not True:
        return None
    return _shared(Path(settings.path), settings.max_age_days)


def import_report(owner: Any, references: Iterable[Reference]) -> dict[str, Any]:
    """``{"retraction_check": …}`` to merge into an import result, empty when the check is off."""
    known = shared_list(owner)
    if known is None:
        return {}
    known.refresh_in_background()
    return {"retraction_check": known.check_import(references)}


def flag(source: dict[str, Any], known: RetractionList | None) -> bool:
    """Attach its notice to a source given as a dict. Return whether there is one."""
    notice = known.find(source.get("doi"), source.get("title")) if known else None
    if notice:
        source["retraction"] = notice
    return notice is not None


def flag_results(owner: Any, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach its notice to each search result an agent will read, and return the results."""
    known = shared_list(owner)
    if known is None:
        return results
    known.refresh_in_background()
    for result in results:
        nested = result.get("source")
        paper = nested if isinstance(nested, dict) else result
        notice = known.find(paper.get("doi") or paper.get("source_doi"), paper.get("title"))
        if notice:
            result["retraction"] = notice
    return results


def warning_text(flagged: list[dict[str, Any]]) -> str:
    """Block added to an answer by the server. The model neither writes nor sees it.

    Bold, a list and links only: the web page has its own small Markdown reader.
    """
    lines = []
    for source in flagged:
        notice = source["retraction"]
        when = f", {notice['date']}" if notice.get("date") else ""
        line = f"- **{_LABELS[notice['kind']]}**{when}: {_plain(source.get('title'))}"
        if notice["match"] == "title":
            line += " (same title, to be checked: it may be another version of the paper)"
        if notice.get("corrected"):
            line += f". A correction followed on {notice['corrected']}"
        if notice.get("notice_doi"):
            line += f". [Notice](https://doi.org/{notice['notice_doi']})"
        lines.append(line)
    head = "⚠️ **Check these sources before relying on this answer** (Retraction Watch)"
    return "\n".join([head, "", *lines])


def warn(response: RAGResponse, known: RetractionList | None) -> RAGResponse:
    """Same warning for an answer that is not streamed."""
    flagged = {}
    for source in response.sources:
        if notice := known and known.find(source.doi, source.title):
            source.retraction = notice
            key = _doi_key(source.doi) or _title_key(source.title)
            flagged.setdefault(key, {"title": source.title, "retraction": notice})
    if flagged:
        response.answer = f"{warning_text(list(flagged.values()))}\n\n{response.answer}"
    return response


def _plain(title: str | None) -> str:
    """Title on one line, without the characters that would make markup or a link."""
    text = re.sub(r"<[^>]*>|[`*<>|\\]", "", title or "Untitled source")
    return re.sub(r"\s+", " ", text).replace("[", "(").replace("]", ")").strip()


async def with_warnings(
    events: AsyncIterator[StreamEvent], known: RetractionList | None
) -> AsyncIterator[StreamEvent]:
    """Attach its notice to each source event and add one warning block to the answer.

    The block opens the answer when the sources come first, as in most modes. Sources that arrive
    during or after the text are named at its end.
    """
    if known is None or not known.available:
        async for event in events:
            yield event
        return
    waiting: list[dict[str, Any]] = []
    named: set[str] = set()
    started = False
    async for event in events:
        if event.event == "source":
            source = json.loads(event.data)
            if flag(source, known):
                event = StreamEvent(event="source", data=json.dumps(source))
                key = _doi_key(source.get("doi")) or _title_key(source.get("title"))
                if key not in named:
                    named.add(key)
                    waiting.append(source)
        elif waiting and event.event == "content" and not started:
            yield StreamEvent.content(warning_text(waiting) + "\n\n")
            waiting = []
        elif waiting and event.event == "done":
            yield StreamEvent.content("\n\n" + warning_text(waiting))
            waiting = []
        started = started or event.event == "content"
        yield event
    if waiting:
        yield StreamEvent.content("\n\n" + warning_text(waiting))

"""What a report mode gives the model to read of each paper.

A paper of a knowledge base runs to 40,000 characters and more, and a prompt
holds a share of it. The start says what the paper is about. What answers the
question is often further, in the passages that made the search keep the paper.

Everything is cut out of the paper's ``full_text``, so nothing is read twice and
the checks that compare an answer with ``full_text`` see all the model has read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from perspicacite.logging import get_logger
from perspicacite.models.search import SearchFilters

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = get_logger("perspicacite.rag.reading")

Span = tuple[int, int]

# The record of a paper: title, authors, year, DOI. Some list hundreds of authors.
RECORD_CHARS = 1000
ABSTRACT_CHARS = 3000
# Read of a paper stored without an abstract.
START_CHARS = 2000
PASSAGES_PER_PAPER = 5
_CUT = "\n[...]\n"
# Knowledge bases built before 27 May 2026 keep the abstract inside the record.
_ABSTRACT_IN_RECORD = "\n\nAbstract:\n"


async def add_best_passages(
    papers: list[dict[str, Any]],
    query: str,
    *,
    collections: list[str],
    vector_store: Any,
    embedding_provider: Any,
) -> None:
    """Put in each paper's ``best_passages`` where those that answer ``query`` stand.

    A failure is logged and leaves the start of the paper to read.
    """
    long = [paper for paper in papers if len(paper.get("full_text") or "") > START_CHARS]
    if not long:
        return
    try:
        embedding = (await embedding_provider.embed_query([query]))[0]
    except Exception as error:
        logger.warning("best_passages_query_failed", error=str(error))
        return
    for paper in long:
        hits: list[Any] = []
        for collection in dict.fromkeys(collections):
            hits += await _search_paper(paper.get("paper_id"), embedding, collection, vector_store)
        hits.sort(key=lambda hit: hit.score, reverse=True)
        stored = _stored_passages(paper)
        spans = [_locate(hit.chunk, paper["full_text"], stored) for hit in hits]
        paper["best_passages"] = [span for span in spans if span]


async def _search_paper(
    paper_id: str | None, embedding: list[float], collection: str, vector_store: Any
) -> list[Any]:
    """Return the best passages of one paper in one collection, without its record."""
    if not paper_id:
        return []
    try:
        hits = await vector_store.search(
            collection=collection,
            query_embedding=embedding,
            top_k=PASSAGES_PER_PAPER + 1,
            filters=SearchFilters(paper_ids=[paper_id]),
        )
    except Exception as error:
        logger.warning("best_passages_failed", collection=collection, error=str(error))
        return []
    return [hit for hit in hits if hit.chunk.metadata.section != "metadata"]


def _stored_passages(paper: dict[str, Any]) -> dict[tuple[Any, Any], Span]:
    """Return where each stored passage stands in ``full_text``, by index and section."""
    spans: dict[tuple[Any, Any], Span] = {}
    begin = 0
    for chunk in paper.get("chunks") or []:
        end = begin + len(chunk["text"])
        section = getattr(chunk.get("metadata"), "section", None)
        spans.setdefault((chunk.get("chunk_index"), section), (begin, end))
        begin = end + 1  # full_text joins the passages with one space
    return spans


def _locate(chunk: Any, full_text: str, stored: dict[tuple[Any, Any], Span]) -> Span | None:
    """Return where a passage that was found stands in ``full_text``, None if it does not.

    A stored passage loses the part it shares with the one before, and its line
    breaks with it. It is then known by its end, and the shared part stands before.
    """
    begin = full_text.find(chunk.text)
    if begin >= 0:
        return begin, begin + len(chunk.text)
    begin, end = stored.get((chunk.metadata.chunk_index, chunk.metadata.section), (0, 0))
    found, kept = " ".join(chunk.text.split()), " ".join(full_text[begin:end].split())
    if not kept or not found.endswith(kept):
        return None
    return max(0, begin - (len(found) - len(kept))), end


def text_to_read(paper: dict[str, Any], max_chars: int) -> str:
    """Return at most ``max_chars`` of a paper: its start, then its best passages.

    The parts keep the order of the paper. Without ``best_passages``, or when the
    paper fits, this is its first ``max_chars`` characters.
    """
    full_text = paper.get("full_text") or ""
    best = paper.get("best_passages")
    if len(full_text) <= max_chars or not best:
        return full_text[:max_chars]
    kept: list[Span] = []
    left = max_chars
    for span in [*_opening(paper), *best]:
        for begin, end in list(_not_kept(span, kept)):
            stop = min(end, begin + left)
            if begin < stop:
                kept.append((begin, stop))
                left -= stop - begin + len(_CUT)
    return _join(full_text, sorted(kept))


def _opening(paper: dict[str, Any]) -> list[Span]:
    """Return the record and the abstract of a paper, or its first characters."""
    for (_, section), (begin, end) in _stored_passages(paper).items():
        if section == "metadata":
            marker = paper["full_text"].find(_ABSTRACT_IN_RECORD, begin, end)
            if marker < 0:
                continue
            begin = marker
        elif section != "abstract":
            continue
        return [(0, RECORD_CHARS), (begin, min(end, begin + ABSTRACT_CHARS))]
    return [(0, START_CHARS)]


def _not_kept(span: Span, kept: list[Span]) -> Iterator[Span]:
    """Yield the parts of ``span`` that ``kept`` does not hold yet."""
    begin, end = span
    for kept_begin, kept_end in sorted(kept):
        if kept_end <= begin or kept_begin >= end:
            continue
        if begin < kept_begin:
            yield begin, kept_begin
        begin = kept_end
    if begin < end:
        yield begin, end


def _join(full_text: str, spans: list[Span]) -> str:
    """Join parts of a text and mark where something was left out."""
    parts: list[str] = []
    previous_end = 0
    for begin, end in spans:
        if begin > previous_end + 1:
            parts.append(_CUT)
        elif begin > previous_end:  # the space between two passages
            parts.append(full_text[previous_end:begin])
        parts.append(full_text[begin:end])
        previous_end = end
    return "".join(parts)

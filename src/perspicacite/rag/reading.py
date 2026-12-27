"""What a report mode gives the model to read of each paper.

A paper of a knowledge base runs to 40,000 characters and more, and a prompt
holds a share of it. The start says what the paper is about. What answers the
question is often further, in the passages that made the search keep the paper.
A passage runs to a thousand words, and a prompt holds two of them. So the paper is
read in short pieces, those closest to the question by their words and by their vectors.
A piece cut out of a table is read with the caption and the column headings of the table.

Everything is cut out of the paper's ``full_text``, so nothing is read twice and
the checks that compare an answer with ``full_text`` see all the model has read.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from rank_bm25 import BM25Okapi

from perspicacite.logging import get_logger
from perspicacite.models.search import SearchFilters
from perspicacite.rag.stored_tables import (
    ROW_END,
    Span,
    Table,
    context_of,
    find_tables,
    table_at,
    with_whole_rows,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = get_logger("perspicacite.rag.reading")

# The record of a paper: title, authors, year, DOI. Some list hundreds of authors.
RECORD_CHARS = 1000
ABSTRACT_CHARS = 3000
# Read of a paper stored without an abstract.
START_CHARS = 2000
# Enough to hold most papers whole: their pieces are ranked among themselves.
PASSAGES_PER_PAPER = 20
PIECE_WORDS = 150
# A passage brings about five new pieces of a paper: the rest repeats the passage before.
PIECES_PER_PASSAGE = 5
# A row of a table is not cut, unless it runs on for this many words.
ROW_WORDS = 3 * PIECE_WORDS
# Flattens the first ranks, so that neither order decides alone.
RANK_OFFSET = 10
# A small plan of a remote service refuses many calls at the same time.
PAPERS_AT_ONCE = 8
# Words are compared by their first letters: "annotated", "annotation" and the French "annoter".
STEM_CHARS = 6
_CUT = "\n[...]\n"
_STOP = re.compile(r"(?:(?<!\S)\|\||[.!?])(?=\s)")
# Knowledge bases built before 27 May 2026 keep the abstract inside the record.
_ABSTRACT_IN_RECORD = "\n\nAbstract:\n"
_COMMON_WORDS = re.compile(
    "a|an|the|of|in|on|for|to|and|or|is|are|was|were|be|been|do|does|did|how|what|which|who|whom"
    "|whose|when|where|why|with|by|from|as|at|that|this|these|those|it|its|they|their|he|she|we|our"
    "|you|your|i|can|could|should|would|may|might|will|than|then|there|here|have|has|had|not|no|any"
    "|some|all|more|most|such|other|into|over|under|between|about|used|use|using"
    "|le|la|les|l|un|une|des|du|de|d|et|ou|en|dans|sur|pour|par|avec|sans|est|sont|quels?|quelles?"
    "|comment|pourquoi|que|qui|quoi|dont|ce|cette|ces|ils?|elles?|se|sa|son|ses|leurs?|aux?"
)


class _Cut(NamedTuple):
    """The short pieces of the passages found in a paper."""

    pieces: list[Span]
    contexts: list[list[Span]]  # the caption and the headings that a part of a table needs
    texts: list[str]  # each piece, after its context
    passages: list[int]  # the rank of the passage each piece comes from


async def add_best_passages(
    papers: list[dict[str, Any]],
    query: str,
    *,
    collections: list[str],
    vector_store: Any,
    embedding_provider: Any,
) -> None:
    """Put in each paper's ``best_passages`` where those that answer ``query`` stand.

    The vectors of the pieces are computed on the first reading of a paper, then kept in the
    embedding cache of the server. Without ``collections``, the whole text of a paper is cut and
    ranked: it can come from elsewhere. A failure is logged. Without the vector of the question,
    the start of the paper is read; without those of the pieces, the best passages.
    """
    long = [paper for paper in papers if len(paper.get("full_text") or "") > START_CHARS]
    if not long:
        return
    try:
        embedding = (await embedding_provider.embed_query([query]))[0]
    except Exception as error:
        logger.warning("best_passages_query_failed", error=str(error))
        return
    cuts = []
    for paper in long:
        hits: list[Any] = []
        for collection in dict.fromkeys(collections):
            hits += await _search_paper(paper.get("paper_id"), embedding, collection, vector_store)
        hits.sort(key=lambda hit: hit.score, reverse=True)
        stored = _stored_passages(paper)
        spans = [_locate(hit.chunk, paper["full_text"], stored) for hit in hits]
        if not collections:
            spans = [(0, len(paper["full_text"]))]
        cuts.append(_cut(paper["full_text"], list(filter(None, spans))))
    gate = asyncio.Semaphore(PAPERS_AT_ONCE)
    ranks = await asyncio.gather(
        *(_ranks_by_vector(cut.texts, embedding, embedding_provider, gate) for cut in cuts)
    )
    for paper, cut, near in zip(long, cuts, ranks, strict=True):
        paper["best_passages"] = _best_pieces(cut, query, near)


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


def _cut(full_text: str, passages: list[Span]) -> _Cut:
    """Cut in short pieces, in the order of the text, passages given from the best one."""
    tables = find_tables(full_text)
    passages = [with_whole_rows(passage, tables) for passage in passages]
    pieces = [piece for run in _merged(passages) for piece in _pieces(full_text, *run, tables)]
    contexts = [context_of(begin, full_text, tables) for begin, _ in pieces]
    texts = [
        " ".join(full_text[slice(*span)] for span in [*context, piece])
        for context, piece in zip(contexts, pieces, strict=True)
    ]
    origins = [
        next(n for n, (begin, end) in enumerate(passages) if begin <= sum(piece) / 2 <= end)
        for piece in pieces
    ]
    return _Cut(pieces, contexts, texts, origins)


async def _ranks_by_vector(
    texts: list[str], question: list[float], embedding_provider: Any, gate: asyncio.Semaphore
) -> list[int] | None:
    """Rank texts by the likeness of their vectors with the one of the question.

    None when the model does not answer, or gives vectors of another length.
    """
    if not texts:
        return None
    try:
        async with gate:
            vectors = np.asarray(await embedding_provider.embed(texts), dtype=float)
        likeness = vectors @ np.asarray(question, dtype=float) / np.linalg.norm(vectors, axis=1)
        ranks = np.empty(len(texts), dtype=int)
        ranks[np.argsort(-likeness, kind="stable")] = np.arange(len(texts))
    except Exception as error:
        logger.warning("piece_vectors_failed", error=str(error))
        return None
    return ranks.tolist()


def _best_pieces(cut: _Cut, query: str, near: list[int] | None = None) -> list[Span]:
    """Return the pieces of a paper, those that answer ``query`` first.

    Two orders are merged: the words a piece shares with the question, and ``near``, its rank
    by vectors. The second one still works when the question uses other words than the paper,
    or another language. Without vectors, the rank of the passage it comes from stands in.
    A piece of a table comes after the caption and the headings that it needs.
    """
    if not cut.pieces:
        return []
    index = BM25Okapi([_stems(text) or [""] for text in cut.texts])
    scores = [max(score, 0) for score in index.get_scores(_stems(query))]
    levels = sorted(set(scores), reverse=True)
    near = near or [PIECES_PER_PASSAGE * passage for passage in cut.passages]

    def closeness(position: int) -> float:
        close = 1 / (RANK_OFFSET + near[position])
        if scores[position]:
            close += 1 / (RANK_OFFSET + levels.index(scores[position]))
        return close

    order = sorted(range(len(cut.pieces)), key=closeness, reverse=True)
    return [span for n in order for span in [*cut.contexts[n], cut.pieces[n]]]


def _merged(spans: list[Span]) -> list[Span]:
    """Return the same text as ``spans``, in order, where no part is held twice."""
    runs: list[Span] = []
    for begin, end in sorted(spans):
        if runs and begin < runs[-1][1]:
            runs[-1] = runs[-1][0], max(runs[-1][1], end)
        else:
            runs.append((begin, end))
    return runs


def _pieces(text: str, begin: int, end: int, tables: list[Table]) -> Iterator[Span]:
    """Cut a part of a text in pieces of about ``PIECE_WORDS`` words.

    A piece ends with a sentence, or with a row inside a table. A text without sentences
    is cut after half as many words again.
    """
    count = 0
    for word in re.compile(r"\S+").finditer(text, begin, end):
        count += 1
        if count < PIECE_WORDS:
            continue
        if table_at(word.start(), tables):
            ends, limit = word[0] == ROW_END, ROW_WORDS
        else:
            ends, limit = word[0].endswith((".", "!", "?")), PIECE_WORDS * 3 // 2
        if ends or count >= limit:
            yield begin, word.end()
            begin, count = word.end(), 0
    if count:
        yield begin, end


def _stems(text: str) -> list[str]:
    """Return the first letters of each word that carries meaning, without accents."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z0-9]+", plain)
    return [word[:STEM_CHARS] for word in words if not _COMMON_WORDS.fullmatch(word)]


def text_to_read(paper: dict[str, Any], max_chars: int) -> str:
    """Return at most ``max_chars`` of a paper: its start, then its best passages.

    The parts keep the order of the paper. Without ``best_passages``, or when the
    paper fits, this is its first ``max_chars`` characters.
    """
    full_text = paper.get("full_text") or ""
    best = paper.get("best_passages")
    if len(full_text) <= max_chars or not best:
        return full_text[:max_chars]
    tables = find_tables(full_text)
    kept: list[Span] = []
    left = max_chars
    for span in [*_opening(paper), *best]:
        for begin, end in list(_not_kept(span, kept)):
            # A mark says that the text goes on elsewhere, or that it does not start here.
            room = left - (len(_CUT) if begin > 1 and not kept else 0)
            stop, table = min(end, begin + max(room, 0)), None
            if stop < end:
                table = table_at(stop, tables)
                stop = _last_stop(full_text, (begin, end), stop, table)
            if begin < stop:
                kept.append((begin, stop))
                left = room - (stop - begin) - len(_CUT)
            if table and kept:  # the rows that come next would be read without their headings
                return _join(full_text, sorted(kept))
    return _join(full_text, sorted(kept))


def _last_stop(text: str, span: Span, limit: int, table: Table | None = None) -> int:
    """Return where the last whole sentence or table row ends, or else the last whole word.

    Cut at any character, "42.7" would be read as "42". Inside a table only a whole row counts.
    """
    begin, end = span
    if text.find(" ", begin, end) < 0:  # a language written without spaces
        return limit
    stops = [found.end() for found in _STOP.finditer(text, begin, limit)]
    if table:
        whole = [stop for stop in stops if stop <= table.head[0] or text.endswith(ROW_END, 0, stop)]
        return whole[-1] if whole else begin
    return stops[-1] if stops else max(begin, text.rfind(" ", begin, limit))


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

"""What a report mode gives the model to read of each paper.

A paper of a knowledge base runs to 40,000 characters and more, and a prompt
holds a share of it. The start says what the paper is about. What answers the
question is often further, in the passages that made the search keep the paper.
"""

from __future__ import annotations

from typing import Any

from perspicacite.logging import get_logger
from perspicacite.models.search import SearchFilters

logger = get_logger("perspicacite.rag.reading")

# The title, the authors and, for most papers, the abstract.
START_CHARS = 2000
PASSAGES_PER_PAPER = 3
_CUT = "\n[...]\n"
# ``section`` of the passages that the start of the paper already gives.
_START_SECTIONS = frozenset({"metadata", "abstract"})


async def add_best_passages(
    papers: list[dict[str, Any]],
    query: str,
    *,
    collections: list[str],
    vector_store: Any,
    embedding_provider: Any,
) -> None:
    """Put in each paper's ``passages`` those of its own that answer ``query`` best.

    A failure is logged and leaves the paper as it was: its start is then read.
    """
    long = [paper for paper in papers if len(paper.get("full_text") or "") > START_CHARS]
    if not long:
        return
    try:
        embedding = (await embedding_provider.embed_query([query]))[0]
        for paper in long:
            paper["passages"] = await _best_of(
                paper["paper_id"], embedding, collections, vector_store
            )
    except Exception as error:
        logger.warning("best_passages_failed", error=str(error))


async def _best_of(
    paper_id: str, embedding: list[float], collections: list[str], vector_store: Any
) -> list[tuple[int, str]]:
    """Return the (position, text) of the paper's best passages, best first."""
    found: list[Any] = []
    for collection in collections:
        found += await vector_store.search(
            collection=collection,
            query_embedding=embedding,
            top_k=PASSAGES_PER_PAPER + len(_START_SECTIONS),
            filters=SearchFilters(paper_ids=[paper_id]),
        )
    found.sort(key=lambda hit: hit.score, reverse=True)
    texts = [hit.chunk for hit in found if hit.chunk.metadata.section not in _START_SECTIONS]
    return [(chunk.metadata.chunk_index, chunk.text) for chunk in texts[:PASSAGES_PER_PAPER]]


def text_to_read(paper: dict[str, Any], max_chars: int) -> str:
    """Return at most about ``max_chars`` of a paper: its start, then its best passages.

    The passages keep the order of the paper. Without passages, or when the paper
    fits, this is its first ``max_chars`` characters.
    """
    full_text = paper.get("full_text") or ""
    passages = paper.get("passages")
    if len(full_text) <= max_chars or not passages:
        return full_text[:max_chars]
    start = full_text[:START_CHARS]
    left = max_chars - len(start)
    kept: list[tuple[int, str]] = []
    for position, text in passages:
        if left <= 0:
            break
        kept.append((position, text[:left]))
        left -= len(text)
    return _CUT.join([start, *(text for _, text in sorted(kept))])

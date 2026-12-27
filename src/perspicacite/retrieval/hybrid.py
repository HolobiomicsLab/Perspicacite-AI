"""Hybrid retrieval combining vector similarity and BM25.

This module implements hybrid retrieval as described in the release package:
- Vector similarity for semantic matching
- BM25 for lexical/keyword matching
- Optional LLM-based weight determination
- Score normalization and combination
"""

import asyncio
from collections.abc import Sequence
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from perspicacite.llm.embeddings import EmbeddingFailedError
from perspicacite.logging import get_logger
from perspicacite.models.search import RetrievedChunk, SearchFilters
from perspicacite.retrieval.words import rarity_of_words, words_of

logger = get_logger("perspicacite.retrieval.hybrid")


async def search_collections(
    vector_store: Any,
    collections: Sequence[str],
    question: str,
    embedding: list[float],
    *,
    top_k: int,
    filters: SearchFilters | None = None,
    vector_weight: float = 0.5,
) -> list[RetrievedChunk]:
    """Return the chunks closest to a question by meaning and by words, the best first.

    Both are looked for in the whole collections: a chunk that the vectors miss is found by its
    words. The score is the mean of the cosine and of the share of the question's words that the
    chunk holds, rare words counting more. What a word counts for comes from all the collections
    together, so that a KB of one paper compares with a large one.

    ``vector_weight=1`` leaves the words out. Among several collections, each chunk says in
    ``kb_name`` where it comes from, and one that cannot be read is skipped with a warning.
    """
    options: dict[str, Any] = {"filters": filters} if filters else {}
    if vector_weight < 1 and getattr(vector_store, "searches_words", False) is True:
        rarity = await _rarity_in(vector_store, collections, question)
        options |= {"words": rarity, "vector_weight": vector_weight}
    hits: list[RetrievedChunk] = []
    for collection in collections:
        try:
            found = await vector_store.search(
                collection=collection, query_embedding=embedding, top_k=top_k, **options
            )
        except EmbeddingFailedError:
            raise  # a degenerate query fails against every collection
        except Exception as error:
            if len(collections) == 1:
                raise
            logger.warning("search_collection_failed", collection=collection, error=str(error))
            continue
        if len(collections) > 1:
            for hit in found:
                hit.kb_name = collection
        hits += found
    return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


async def _rarity_in(
    vector_store: Any, collections: Sequence[str], question: str
) -> dict[str, float]:
    """Return what each word of a question counts for in these collections."""
    read = await asyncio.gather(
        *(vector_store.word_index(name) for name in collections), return_exceptions=True
    )
    return rarity_of_words(question, [i for i in read if not isinstance(i, BaseException)])


def resolve_hybrid_weights(
    request: Any,
    default: tuple[float, float] = (0.5, 0.5),
) -> tuple[float, float]:
    """Return (vector_weight, bm25_weight). Request overrides win; else `default`
    (which may come from config or determine_weights_with_llm()). If only one of
    request.vector_weight / request.bm25_weight is set, the other is its complement.
    Always returns a pair that sums to 1.0 when at least one override is given."""
    rv = getattr(request, "vector_weight", None)
    rb = getattr(request, "bm25_weight", None)
    if rv is None and rb is None:
        return default
    if rv is None:
        rv = max(0.0, 1.0 - (rb or 0.0))
    if rb is None:
        rb = max(0.0, 1.0 - (rv or 0.0))
    total = rv + rb
    if total <= 0:
        return default
    return rv / total, rb / total


def vector_weight_of(request: Any, use_hybrid: bool) -> float:
    """Return what the meaning counts for in the search of a request. 1 leaves the words out."""
    asked = getattr(request, "use_hybrid", None)
    if not (use_hybrid if asked is None else asked):
        return 1.0
    return resolve_hybrid_weights(request)[0]


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Normalize scores to 0-1 range using min-max normalization."""
    min_score = scores.min()
    max_score = scores.max()

    if max_score == min_score:
        return np.ones_like(scores) * 0.5  # All equal, return middle value

    return (scores - min_score) / (max_score - min_score)


def combine_scores(
    vector_scores: np.ndarray,
    bm25_scores: np.ndarray,
    vector_weight: float = 0.5,
    bm25_weight: float = 0.5,
) -> np.ndarray:
    """
    Combine vector and BM25 scores with given weights.

    Args:
        vector_scores: Vector similarity scores
        bm25_scores: BM25 scores
        vector_weight: Weight for vector scores (0-1)
        bm25_weight: Weight for BM25 scores (0-1)

    Returns:
        Combined scores array
    """
    # Normalize both score arrays
    norm_vector = normalize_scores(vector_scores)
    norm_bm25 = normalize_scores(bm25_scores)

    # Combine with weights
    combined = vector_weight * norm_vector + bm25_weight * norm_bm25

    return combined


async def determine_weights_with_llm(
    query: str,
    llm: Any,
) -> tuple[float, float]:
    """
    Use LLM to determine optimal weights for vector and BM25 retrieval.

    Ported from: core/hybrid_retrieval.py::determine_weights_with_llm()

    Args:
        query: The search query
        llm: LLM client

    Returns:
        Tuple of (vector_weight, bm25_weight)
    """
    system_prompt = """You are a weight determination system for hybrid document retrieval.
Your task is to analyze a query and output ONLY two numbers separated by a comma, representing the optimal weights for vector and BM25 retrieval.
The numbers must sum to 1.0.

Consider these factors in your analysis:
1. Higher vector weight (e.g., 0.7) if the query requires semantic understanding
2. Higher BM25 weight (e.g., 0.7) if the query contains specific named entities or exact terms
3. Balanced weights (0.5,0.5) if both aspects are equally important

IMPORTANT: Your response must be EXACTLY in this format: number,number
Example responses:
0.7,0.3
0.3,0.7
0.5,0.5

DO NOT include any explanation or additional text in your response.
"""

    try:
        response = await llm.complete(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query to analyze: {query}"},
            ],
            temperature=0.3,
            max_tokens=20,
        )

        # Clean the response to ensure it only contains numbers and comma
        cleaned = "".join(c for c in response.strip() if c.isdigit() or c == "," or c == ".")
        parts = cleaned.split(",")

        if len(parts) >= 2:
            vector_weight = float(parts[0])
            bm25_weight = float(parts[1])

            # Ensure weights sum to 1.0
            total = vector_weight + bm25_weight
            if total == 0:
                logger.warning("LLM returned zero weights, using defaults")
                return 0.5, 0.5

            vector_weight /= total
            bm25_weight /= total

            logger.info(
                "hybrid_weights_determined",
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
            )
            return vector_weight, bm25_weight
        else:
            logger.warning("Could not parse LLM weights, using defaults")
            return 0.5, 0.5

    except Exception as e:
        logger.warning("hybrid_weight_determination_error", error=str(e))
        return 0.5, 0.5


def compute_bm25_scores(
    documents: list[str],
    query: str,
) -> np.ndarray:
    """
    Compute BM25 scores for documents given a query.

    Args:
        documents: List of document texts
        query: Search query

    Returns:
        Array of BM25 scores (all-zero when no document has any tokens,
        e.g. KB ingested with titles-only or semantic-only content)
    """
    n = len(documents)
    if n == 0:
        return np.array([])

    # Tokenize documents
    tokenized_docs = [words_of(doc) for doc in documents]

    # Guard: BM25Okapi raises ZeroDivisionError when every document is empty
    # (no tokens).  This happens on semantic KBs (e.g. BEIR citation-prediction)
    # where only embeddings were stored and full_text is empty.
    if not any(tokenized_docs):
        return np.zeros(n)

    # Create BM25 index
    bm25 = BM25Okapi(tokenized_docs)

    # Tokenize query
    tokenized_query = words_of(query)

    # Get scores
    scores = bm25.get_scores(tokenized_query)

    return np.array(scores)


async def hybrid_retrieval(
    query: str,
    documents: list[Any],
    vector_scores: list[float],
    vector_weight: float = 0.5,
    bm25_weight: float = 0.5,
    use_llm_weights: bool = False,
    llm: Any = None,
) -> list[tuple[Any, float]]:
    """
    Perform hybrid retrieval combining vector similarity and BM25.

    Ported from: core/hybrid_retrieval.py::hybrid_retrieval()

    Args:
        query: Search query
        documents: List of documents (with page_content attribute)
        vector_scores: Vector similarity scores for documents
        vector_weight: Weight for vector scores
        bm25_weight: Weight for BM25 scores
        use_llm_weights: Whether to use LLM to determine weights
        llm: LLM client (required if use_llm_weights is True)

    Returns:
        List of (document, combined_score) tuples sorted by score
    """
    logger.info("hybrid_retrieval_start", query=query[:100], num_docs=len(documents))

    # Determine weights using LLM if requested
    if use_llm_weights and llm is not None:
        vector_weight, bm25_weight = await determine_weights_with_llm(query, llm)

    # Extract document texts
    doc_texts = []
    for doc in documents:
        if hasattr(doc, "chunk") and hasattr(doc.chunk, "text"):
            text = doc.chunk.text
        elif hasattr(doc, "page_content"):
            text = doc.page_content or ""
        elif hasattr(doc, "content"):
            text = str(doc.content)
        else:
            text = str(doc)
        doc_texts.append(text or "")

    # Compute BM25 scores
    bm25_scores = compute_bm25_scores(doc_texts, query)
    vector_scores_arr = np.array(vector_scores)

    logger.info(
        "hybrid_scores_computed",
        vector_scores_range=(vector_scores_arr.min(), vector_scores_arr.max()),
        bm25_scores_range=(bm25_scores.min(), bm25_scores.max()),
    )

    # Graceful degradation: if one component has no signal, use the other as-is.
    # This is common on semantic tasks (e.g. citation-prediction) where BM25
    # returns all-zero scores because query vocabulary doesn't match document
    # terms.  Without this guard the combined score is flat (all 0.5) and the
    # sort is arbitrary, discarding the vector ranking.
    if bm25_scores.max() == 0.0:
        logger.info(
            "hybrid_bm25_no_signal_fallback",
            query=query[:100],
            fallback="vector_only",
        )
        results = sorted(
            zip(documents, vector_scores_arr.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return list(results)

    if vector_scores_arr.max() == 0.0:
        logger.info(
            "hybrid_vector_no_signal_fallback",
            query=query[:100],
            fallback="bm25_only",
        )
        results = sorted(
            zip(documents, bm25_scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return list(results)

    # Combine scores
    combined_scores = combine_scores(
        vector_scores_arr,
        bm25_scores,
        vector_weight,
        bm25_weight,
    )

    # Create result tuples
    results = list(zip(documents, combined_scores))

    # Sort by combined score (descending)
    results.sort(key=lambda x: x[1], reverse=True)

    logger.info(
        "hybrid_retrieval_complete",
        top_score=results[0][1] if results else 0,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
    )

    return results


class HybridRetriever:
    """
    Hybrid retriever class that combines vector and BM25 retrieval.

    This is a wrapper class that provides a consistent interface for hybrid retrieval,
    matching the expected API from web_app_full.py.
    """

    def __init__(
        self,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        use_llm_weights: bool = False,
    ):
        """
        Initialize hybrid retriever.

        Args:
            vector_weight: Weight for vector scores (0-1)
            bm25_weight: Weight for BM25 scores (0-1)
            use_llm_weights: Whether to use LLM to determine optimal weights
        """
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.use_llm_weights = use_llm_weights

        logger.info(
            "hybrid_retriever_initialized",
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            use_llm_weights=use_llm_weights,
        )

    async def retrieve(
        self,
        query: str,
        documents: list[Any],
        vector_scores: list[float],
        llm: Any = None,
    ) -> list[tuple[Any, float]]:
        """
        Retrieve documents using hybrid scoring.

        Args:
            query: Search query
            documents: List of documents
            vector_scores: Vector similarity scores
            llm: LLM client (required if use_llm_weights is True)

        Returns:
            List of (document, combined_score) tuples sorted by score
        """
        return await hybrid_retrieval(
            query=query,
            documents=documents,
            vector_scores=vector_scores,
            vector_weight=self.vector_weight,
            bm25_weight=self.bm25_weight,
            use_llm_weights=self.use_llm_weights,
            llm=llm,
        )

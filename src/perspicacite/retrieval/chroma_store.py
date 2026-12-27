"""ChromaDB vector store implementation."""

import asyncio
import itertools
import sqlite3
import threading
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import chromadb
import numpy as np

try:
    import resource
except ImportError:  # Windows ships no resource module
    resource = None

# Note: IncludeEnum was removed in ChromaDB 0.6.0+, use Include type instead
try:
    from chromadb.api.types import IncludeEnum
except ImportError:
    IncludeEnum = None  # Will use literal values instead

from perspicacite.llm.embeddings import (
    EmbeddingFailedError,
    EmbeddingProvider,
    embed_to_store,
    is_zero_vector,
)
from perspicacite.logging import get_logger
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.papers import paper_id_forms
from perspicacite.models.search import RetrievedChunk, SearchFilters
from perspicacite.retrieval.words import WordIndex

logger = get_logger("perspicacite.retrieval.chroma")

SQLITE_READ_TIMEOUT_S = 60

# FDs chroma may spend on open HNSW indices.
CHROMA_HNSW_FD_BUDGET = 2048
# 4 data files + 1 metadata, mirrors chromadb/api/rust.py.
CHROMA_FDS_PER_HNSW_INDEX = 5
# Chroma's rust runtime panics with EMFILE below ~500 FDs (measured, 1.5.9).
CHROMA_MIN_SOFT_FD_LIMIT = 1024
# Spare FDs above those already open, so construction cannot starve.
CHROMA_FD_HEADROOM = 256
# Kernel descriptor directories, Linux first then BSD/macOS.
FD_DIRS = ("/proc/self/fd", "/dev/fd")
# Sentinel: platform exposes no descriptor directory.
FD_COUNT_UNAVAILABLE = -1

# Start of chroma's error when a read needs an index that left its cache
# without ever being written to disk (measured, 1.5.9).
CHROMA_LOST_INDEX_ERROR = "Error creating hnsw segment reader"

# One lowering per directory; chroma caches a System per path string.
_budgeted_persist_dirs: set[str] = set()
_budget_lock = threading.Lock()

# One client per directory, shared by every store on it, so that a rebuilt
# client replaces the lost one for all of them.
_clients: dict[str, Any] = {}
_client_rebuilds: dict[str, int] = {}
_client_lock = threading.RLock()

T = TypeVar("T")


# Chroma keeps one METADATA segment per collection; chunks hang off it.
_BULK_STATS_SQL = """
SELECT col.name, COUNT(e.id), COUNT(DISTINCT em.string_value)
FROM collections col
JOIN segments s ON s.collection = col.id AND s.scope = 'METADATA'
LEFT JOIN embeddings e ON e.segment_id = s.id
LEFT JOIN embedding_metadata em ON em.id = e.id AND em.key = 'paper_id'
GROUP BY col.id
"""


def _reject_degenerate_embeddings(
    texts: list[str], embeddings: list[list[float]], collection: str
) -> None:
    """Refuse embeddings that would poison the collection.

    Chroma accepts a zero vector and then reports cosine distance 1.0 against
    everything, so a poisoned collection answers every query with the same
    passages at the same score. No zero vector may be stored, whatever produced
    it: for a text with content it means the embedder failed, and for an empty
    text it means the chunk has nothing to retrieve.
    """
    if len(embeddings) != len(texts):
        raise EmbeddingFailedError(
            f"embedding provider returned {len(embeddings)} vector(s) for "
            f"{len(texts)} text(s) in collection {collection!r}; refusing to "
            "store misaligned embeddings"
        )
    degenerate = [
        index
        for index, vector in enumerate(embeddings)
        if is_zero_vector(vector)
    ]
    if not degenerate:
        return
    first = degenerate[0]
    reason = (
        "the embedding provider returned a zero vector"
        if texts[first].strip()
        else "the chunk has no text to embed"
    )
    raise EmbeddingFailedError(
        f"refusing to store {len(degenerate)} zero vector(s) in collection "
        f"{collection!r} (first at index {first}): {reason}"
    )


def open_fd_count() -> int:
    """Count the file descriptors this process currently holds open.

    Returns:
        Number of open descriptors, or FD_COUNT_UNAVAILABLE when the platform
        exposes no descriptor directory.
    """
    for fd_dir in FD_DIRS:
        listing = Path(fd_dir)
        if listing.is_dir():
            return len(list(listing.iterdir()))
    return FD_COUNT_UNAVAILABLE


def _hnsw_index_budget() -> int:
    """Report how many HNSW indices chroma may hold open at once.

    Mirrors chromadb/api/rust.py, which divides the soft RLIMIT_NOFILE it
    observes at client construction by the file count of a single index.

    Returns:
        Maximum number of simultaneously cached HNSW indices.
    """
    return CHROMA_HNSW_FD_BUDGET // CHROMA_FDS_PER_HNSW_INDEX


def _claim_budget_for(persist_dir: str) -> bool:
    """Claim the one-shot descriptor budgeting for a persist directory.

    Args:
        persist_dir: Normalised absolute path chroma keys its System on.

    Returns:
        True on the first claim, False once the directory is already budgeted.
    """
    with _budget_lock:
        if persist_dir in _budgeted_persist_dirs:
            return False
        # Claimed before building: chroma caches the System even if start fails.
        _budgeted_persist_dirs.add(persist_dir)
        return True


def _bounded_soft_limit(ambient_soft: int) -> int:
    """Pick the soft descriptor limit to construct chroma under.

    Never raises the operator's own limit, and never drops below the
    descriptors already open plus headroom, which would make chroma's rust
    runtime abort with EMFILE instead of merely bounding its cache.

    Args:
        ambient_soft: The process's current soft RLIMIT_NOFILE.

    Returns:
        Soft limit to apply for the construction window.
    """
    counted = open_fd_count()
    in_use = counted if counted != FD_COUNT_UNAVAILABLE else 0
    floor = max(CHROMA_MIN_SOFT_FD_LIMIT, in_use + CHROMA_FD_HEADROOM)
    return min(ambient_soft, max(CHROMA_HNSW_FD_BUDGET, floor))


def _bounded_chroma_client(persist_dir: str):
    """Build a PersistentClient whose HNSW index cache is bounded.

    Chroma sizes that cache once, from the soft RLIMIT_NOFILE visible while the
    client is built, so the limit is lowered only for that window and always
    restored afterwards.

    Args:
        persist_dir: Normalised absolute path for persistent storage.

    Returns:
        A chromadb PersistentClient rooted at persist_dir.
    """
    if resource is None or not _claim_budget_for(persist_dir):
        return chromadb.PersistentClient(path=persist_dir)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (_bounded_soft_limit(soft), hard))
    try:
        return chromadb.PersistentClient(path=persist_dir)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def is_lost_index_error(error: BaseException) -> bool:
    """Tell whether chroma failed because an index left its cache unsaved.

    Chroma writes the HNSW index of a collection to disk only once
    ``hnsw:sync_threshold`` records were added; below that it rebuilds the
    index from its log the first time a process touches the collection, and
    never again. When the bounded cache drops such an index, every later read
    that needs it fails with this error until the client is rebuilt.

    Args:
        error: The exception a chroma call raised.

    Returns:
        True when the message is chroma's lost-index error.
    """
    return CHROMA_LOST_INDEX_ERROR in str(error)


def _shared_chroma_client(persist_dir: str):
    """Return the one client of a directory, building it on first use.

    Args:
        persist_dir: Normalised absolute path for persistent storage.

    Returns:
        The live chromadb client rooted at persist_dir.
    """
    with _client_lock:
        if persist_dir not in _clients:
            _clients[persist_dir] = _bounded_chroma_client(persist_dir)
        return _clients[persist_dir]


def rebuild_chroma_client(persist_dir: str, lost: Any = None):
    """Replace a directory's client by a new one whose caches are empty.

    A new client rebuilds each index from the log on first use, as a new
    process does. The old client is closed first: chroma hands its cached
    System to any client opened on the same path while one is alive.

    Args:
        persist_dir: Normalised absolute path for persistent storage.
        lost: The client the caller saw fail. When another caller has already
            replaced it, nothing is rebuilt.

    Returns:
        The live chromadb client rooted at persist_dir.
    """
    with _client_lock:
        current = _clients.get(persist_dir)
        if lost is not None and current is not None and current is not lost:
            return current
        close = getattr(current, "close", None)
        if callable(close):
            close()
        _budgeted_persist_dirs.discard(persist_dir)
        _clients[persist_dir] = _bounded_chroma_client(persist_dir)
        _client_rebuilds[persist_dir] = client_rebuilds(persist_dir) + 1
        logger.warning(
            "chroma_client_rebuilt",
            persist_dir=persist_dir,
            rebuilds=_client_rebuilds[persist_dir],
        )
        return _clients[persist_dir]


def client_rebuilds(persist_dir: str) -> int:
    """Report how many times a directory's client was rebuilt in this process.

    Args:
        persist_dir: Normalised absolute path for persistent storage.

    Returns:
        The number of rebuilds since the process started.
    """
    return _client_rebuilds.get(persist_dir, 0)


class ChromaVectorStore:
    """
    ChromaDB-backed vector store.

    Uses PersistentClient for disk-backed storage.
    Supports metadata filtering and hybrid search.
    """

    # Tells that ``search`` accepts the words of the question (see ``retrieval.hybrid``).
    searches_words = True

    def __init__(
        self,
        persist_dir: str,
        embedding_provider: EmbeddingProvider,
    ):
        """
        Initialize Chroma vector store.

        Args:
            persist_dir: Directory for persistent storage
            embedding_provider: Provider for generating embeddings
        """
        # Normalised: chroma caches one System per persist-path string.
        self.persist_dir = str(Path(persist_dir).expanduser().resolve())
        self.embedding_provider = embedding_provider
        # Built now so a store that cannot open fails at start-up.
        _shared_chroma_client(self.persist_dir)
        # The words of the collections searched lately, each with the state it was read in.
        self._word_indexes: OrderedDict[str, tuple[Any, WordIndex]] = OrderedDict()
        self._word_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._writes: Counter[str] = Counter()
        logger.info(
            "chroma_store_initialized",
            persist_dir=self.persist_dir,
            hnsw_index_budget=_hnsw_index_budget(),
        )

    @property
    def client(self):
        """The live chroma client of this store's directory.

        Read it at each use and do not keep it, nor a collection taken from
        it, across an ``await``: the client is replaced when chroma loses an
        index (see ``rebuild_chroma_client``).
        """
        pinned = self.__dict__.get("_pinned_client")
        return pinned if pinned is not None else _shared_chroma_client(self.persist_dir)

    @client.setter
    def client(self, value) -> None:
        # A seam for tests: pins a client on this store alone.
        self._pinned_client = value

    def with_collection(self, collection: str, operation: Callable[[Any], T]) -> T:
        """Run one chroma read on a collection, surviving a lost index.

        When chroma reports that the collection's index left its cache, the
        client is rebuilt and the operation is run once more.

        Args:
            collection: Collection name.
            operation: Called with the chroma collection; may be called twice.

        Returns:
            Whatever the operation returns.
        """
        client = self.client
        try:
            return operation(client.get_collection(name=collection))
        except Exception as error:
            if not is_lost_index_error(error):
                raise
        logger.warning("chroma_index_lost", collection=collection)
        fresh = rebuild_chroma_client(self.persist_dir, lost=client)
        return operation(fresh.get_collection(name=collection))

    async def create_collection(
        self,
        name: str,
        embedding_dim: int | None = None,
    ) -> None:
        """
        Create a new collection.

        Args:
            name: Collection name
            embedding_dim: Embedding dimension (uses provider's dimension if None)
        """
        dim = embedding_dim or self.embedding_provider.dimension

        # Check if collection already exists
        try:
            existing = self.client.get_collection(name=name)
            if existing:
                logger.info("collection_already_exists", name=name)
                return
        except Exception:
            # Collection doesn't exist, proceed to create
            pass

        try:
            # Cosine space matches typical embedding APIs; L2 + (1-distance) breaks min_score filters.
            self.client.create_collection(
                name=name,
                metadata={"hnsw:space": "cosine", "dimension": dim},
            )
            logger.info(
                "collection_created",
                name=name,
                dimension=dim,
            )
        except Exception as e:
            # If already exists, just log and continue
            if "already exists" in str(e).lower():
                logger.info("collection_already_exists", name=name)
                return
            logger.error(
                "collection_create_failed",
                name=name,
                error=str(e),
            )
            raise

    async def delete_collection(self, name: str) -> None:
        """Delete a collection."""
        try:
            self.client.delete_collection(name=name)
            logger.info("collection_deleted", name=name)
        except Exception as e:
            logger.error(
                "collection_delete_failed",
                name=name,
                error=str(e),
            )
            raise

    async def list_collections(self) -> list[str]:
        """List all collections."""
        collections = self.client.list_collections()
        return [c.name for c in collections]

    async def add_documents(
        self,
        collection: str,
        chunks: list[DocumentChunk],
        *,
        per_chunk_context: list[str] | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        replace: bool = False,
    ) -> int:
        """
        Add documents to a collection.

        A chunk that the collection holds with the same text is left as it is, and costs no
        embedding. One that it holds with another text is replaced: Chroma's own ``add`` ignores
        it, so that a document added again after a change kept its former text.

        Args:
            collection: Collection name
            chunks: Document chunks to add
            per_chunk_context: Optional list of LLM-generated context
                strings (one per chunk, same order). When supplied, each
                string is prepended to the corresponding chunk's
                embedding text only (chunk.text is not modified). This is
                the integration point for Anthropic-style contextual
                retrieval — the caller generates contexts via
                ``retrieval.contextual.generate_chunk_contexts_bulk``
                and passes the result here. ``None`` or empty entries
                are treated as no-extra-context.
            embedding_provider: Gives the vectors of the chunks that have
                none. The provider of the store by default.
            replace: ``chunks`` hold the whole text of their papers. What the
                collection still holds of a former text is removed. A paper
                that got shorter is written again whole.

        Returns:
            Number of chunks written
        """
        if not chunks:
            return 0

        # Get or create collection
        try:
            coll = self.client.get_collection(name=collection)
        except Exception:
            await self.create_collection(collection)
            coll = self.client.get_collection(name=collection)

        document = chunks
        shorter = set(_rows_of_former_text(coll, document).values()) if replace else set()
        contexts = list(per_chunk_context or [])
        contexts += [""] * (len(chunks) - len(contexts))
        held = _held_texts(coll, [chunk.id for chunk in chunks])
        to_write = [
            (chunk, context)
            for chunk, context in zip(chunks, contexts, strict=False)
            if held.get(chunk.id) != chunk.text or chunk.metadata.paper_id in shorter
        ]
        chunks = [chunk for chunk, _ in to_write]
        if not chunks:
            return 0

        # Generate embeddings for chunks that don't have them.
        # We prefix the chunk text with title + section/heading_path
        # (always, free) plus an optional LLM-generated context
        # (Anthropic-style contextual retrieval, when caller supplies
        # ``per_chunk_context``). Stored ``documents`` and downstream
        # ``chunk.text`` are unchanged so display/synthesis aren't
        # affected — only the embedding sees the prefixes.
        texts_to_embed = []
        indices_to_embed = []

        for i, (chunk, context) in enumerate(to_write):
            if chunk.embedding is None:
                texts_to_embed.append(
                    _compose_embedding_text(chunk, extra_context=context or None)
                )
                indices_to_embed.append(i)

        if texts_to_embed:
            logger.debug(
                "generating_embeddings",
                count=len(texts_to_embed),
                collection=collection,
            )
            embeddings = await embed_to_store(
                embedding_provider or self.embedding_provider, texts_to_embed
            )
            _reject_degenerate_embeddings(texts_to_embed, embeddings, collection)
            for idx, embedding in zip(indices_to_embed, embeddings, strict=True):
                chunks[idx].embedding = embedding

        # Prepare data for Chroma (lists must stay aligned — never filter embeddings)
        ids = [chunk.id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        embeddings = [chunk.embedding for chunk in chunks]
        if any(e is None for e in embeddings):
            raise ValueError("All chunks must have embeddings before add_documents")
        # Callers may arrive with chunk.embedding already set. Those vectors skip
        # the check above, so screen everything that is about to be written.
        poisoned = [
            chunk.id
            for chunk, e in zip(chunks, embeddings, strict=True)
            if is_zero_vector(e)
        ]
        if poisoned:
            raise EmbeddingFailedError(
                f"refusing to store {len(poisoned)} zero vector(s) in collection "
                f"{collection!r} (first chunk: {poisoned[0]!r}); a zero vector matches "
                "every query at the same score"
            )
        metadatas = [_chunk_to_metadata(chunk.metadata) for chunk in chunks]

        # Add to Chroma. Taken again: embedding awaited, and the client may
        # have been rebuilt meanwhile.
        try:
            coll = self.client.get_collection(name=collection)
            coll.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            # Looked up again: another request may have written while the vectors were awaited.
            if replace and (former := _rows_of_former_text(coll, document)):
                coll.delete(ids=list(former))
            self._writes[collection] += 1
            logger.info(
                "documents_added",
                collection=collection,
                count=len(chunks),
            )
            return len(chunks)
        except Exception as e:
            logger.error(
                "add_documents_failed",
                collection=collection,
                error=str(e),
            )
            raise

    async def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: SearchFilters | None = None,
        *,
        words: dict[str, float] | None = None,
        vector_weight: float = 0.5,
    ) -> list[RetrievedChunk]:
        """
        Search for similar documents.

        Args:
            collection: Collection name
            query_embedding: Query embedding vector
            top_k: Number of results
            filters: Optional metadata filters
            words: The words of the question with what each counts for. The
                chunks that hold them are then found too, and the score is
                the mean of the cosine and of the share of the words held.
            vector_weight: What the cosine counts for in this mean.

        Returns:
            List of retrieved chunks with scores

        Raises:
            EmbeddingFailedError: the query vector has zero norm, which Chroma
                would answer with distance 1.0 for every document — a uniform
                score over an arbitrary ordering rather than a ranking.
        """
        if is_zero_vector(query_embedding):
            raise EmbeddingFailedError(
                f"refusing to search collection {collection!r} with a zero-norm query "
                "embedding: every document would score identically. The embedding "
                "provider most likely failed (check the API key and its quota)."
            )

        try:
            self.client.get_collection(name=collection)
        except Exception as e:
            # Benign on first-run / no-KB queries — callers fall back to web
            # search. Emit at WARNING so it doesn't pollute error dashboards.
            logger.warning(
                "collection_not_found",
                collection=collection,
                error=str(e),
            )
            return []

        # Convert filters to Chroma where clause
        where_clause = _filters_to_where(filters) if filters else None

        if words:
            return await asyncio.to_thread(
                self._search_words_and_vectors,
                collection, query_embedding, top_k, where_clause, words, vector_weight,
            )

        try:
            results = self.with_collection(
                collection,
                lambda coll: coll.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=where_clause,
                    include=["documents", "metadatas", "distances"],
                ),
            )

            # Convert to RetrievedChunk
            retrieved = []
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    distance = float(results["distances"][0][i])

                    # Chroma returns a distance (lower = more similar). Map to (0,1] so
                    # downstream min_score filters work for both cosine and legacy L2 collections.
                    score = 1.0 / (1.0 + max(0.0, distance))

                    retrieved.append(
                        RetrievedChunk(
                            chunk=_chunk_from_row(
                                doc_id, results["documents"][0][i], results["metadatas"][0][i]
                            ),
                            score=score,
                            retrieval_method="vector",
                        )
                    )

            logger.debug(
                "search_complete",
                collection=collection,
                query_hits=len(retrieved),
            )
            return retrieved

        except Exception as e:
            logger.error(
                "search_failed",
                collection=collection,
                error=str(e),
            )
            raise

    def _search_words_and_vectors(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None,
        words: dict[str, float],
        vector_weight: float,
    ) -> list[RetrievedChunk]:
        """Rank the chunks nearest to a vector together with those that hold the words best."""
        index = self._words_in(collection)
        shares = index.shares(words)
        count = max(top_k, _CANDIDATES)

        def read(coll: Any) -> Any:
            near = coll.query(
                query_embeddings=[query_embedding], n_results=count, where=where, include=[]
            )["ids"][0]
            if where is None:
                open_rows = np.flatnonzero(shares)
            else:
                allowed = [i for page in _read_pages(coll, [], where) for i in page["ids"]]
                rows = np.array([index.row_of[i] for i in allowed if i in index.row_of], dtype=int)
                open_rows = rows[shares[rows] > 0]
            best = open_rows[np.argsort(-shares[open_rows], kind="stable")[:count]]
            ids = dict.fromkeys([*near, *(index.ids[row] for row in best)])
            return coll.get(ids=list(ids), include=["documents", "metadatas", "embeddings"])

        found = self.with_collection(collection, read)
        if not found["ids"]:
            return []
        held = np.array([shares[index.row_of[i]] if i in index.row_of else 0 for i in found["ids"]])
        close = np.clip(_cosines(found["embeddings"], query_embedding), 0, 1)
        scores = vector_weight * close + (1 - vector_weight) * held
        order = np.argsort(-scores, kind="stable")[:top_k]
        logger.debug("search_with_words_complete", collection=collection, query_hits=len(order))
        return [
            RetrievedChunk(
                chunk=_chunk_from_row(
                    found["ids"][row], found["documents"][row], found["metadatas"][row]
                ),
                score=min(1.0, float(scores[row])),
                retrieval_method="hybrid",
            )
            for row in order
        ]

    async def word_index(self, collection: str) -> WordIndex:
        """Return the words of the chunks of a collection."""
        return await asyncio.to_thread(self._words_in, collection)

    def _words_in(self, collection: str) -> WordIndex:
        """Return the words of a collection, read again when it has changed.

        A text that another process replaces under the same id is seen at the next addition.
        """

        def state(coll: Any) -> Any:
            count = coll.count()
            last = coll.get(limit=1, offset=max(count - 1, 0), include=[])["ids"]
            return str(coll.id), count, last, self._writes[collection]

        def read(coll: Any) -> WordIndex:
            pages = list(_read_pages(coll, ["documents"]))
            ids = [i for page in pages for i in page["ids"]]
            return WordIndex(ids, (text or "" for page in pages for text in page["documents"]))

        with self._word_locks[collection]:
            now = self.with_collection(collection, state)
            known, index = self._word_indexes.pop(collection, (None, None))
            if index is None or known != now:
                index = self.with_collection(collection, read)
                logger.info("words_read", collection=collection, chunks=len(index.ids))
            self._word_indexes[collection] = (now, index)
        while (
            len(self._word_indexes) > 1
            and sum(len(kept.ids) for _, kept in list(self._word_indexes.values())) > _WORDS_KEPT
        ):
            self._word_indexes.popitem(last=False)
        return index

    async def all_collection_stats(self) -> dict[str, dict[str, int]]:
        """
        Chunk and unique-paper counts for every collection, in one query.

        Reads Chroma's sqlite index directly. The per-collection API loads
        every chunk's metadata into memory, which costs minutes once a
        corpus holds thousands of collections.

        Returns:
            Mapping of collection name to its "count" and "unique_papers",
            or an empty mapping if the index cannot be read.
        """
        return await asyncio.to_thread(self._read_all_collection_stats)

    def _read_all_collection_stats(self) -> dict[str, dict[str, int]]:
        """Run the bulk stats query read-only, so live writers are never blocked."""
        index = Path(self.persist_dir).resolve() / "chroma.sqlite3"
        try:
            conn = sqlite3.connect(
                f"{index.as_uri()}?mode=ro", uri=True, timeout=SQLITE_READ_TIMEOUT_S
            )
        except sqlite3.Error as e:
            logger.warning("chroma_bulk_stats_unavailable", error=str(e))
            return {}
        try:
            rows = conn.execute(_BULK_STATS_SQL).fetchall()
        except sqlite3.Error as e:
            logger.warning("chroma_bulk_stats_failed", error=str(e))
            return {}
        finally:
            conn.close()
        return {name: {"count": chunks, "unique_papers": papers} for name, chunks, papers in rows}

    async def get_collection_stats(self, collection: str) -> dict[str, Any]:
        """Get collection statistics."""
        try:
            coll = self.client.get_collection(name=collection)

            def _paper_ids() -> set[str | None]:
                pages = _read_pages(coll, ["metadatas"])
                return {(meta or {}).get("paper_id") for page in pages for meta in page["metadatas"]}

            papers = await asyncio.to_thread(_paper_ids)
            return {
                "name": collection,
                "count": coll.count(),
                "unique_papers": len(papers - {None}),
            }
        except Exception as e:
            logger.warning("collection_stats_failed", collection=collection, error=str(e))
            return {"name": collection, "count": 0}

    async def paper_exists(self, collection: str, paper_id: str) -> bool:
        """Check if a paper already exists in the collection by paper_id.

        A DOI finds its paper with or without ``doi:``.
        """
        try:
            coll = self.client.get_collection(name=collection)
            # Use get() with metadata filter instead of query() to avoid
            # ChromaDB's default embedding function (384-dim all-MiniLM-L6-v2)
            # which conflicts with the OpenAI embeddings used in the collection.
            results = coll.get(
                where={"paper_id": {"$in": paper_id_forms(paper_id)}},
                include=[],
                limit=1,
            )
            return bool(results["ids"])
        except Exception as e:
            logger.error(
                "paper_exists_check_failed",
                collection=collection,
                paper_id=paper_id,
                error=str(e),
            )
            return False

    async def holds_text_of(self, collection: str, paper_id: str) -> bool:
        """Tell whether a collection holds the text of a paper, and not its abstract alone."""
        try:
            coll = self.client.get_collection(name=collection)
            pages = _pages_of_papers(coll, [paper_id], [])
            return any(
                not row_id.endswith(("_metadata", "_abstract"))
                for page in pages
                for row_id in page["ids"]
            )
        except Exception as e:
            logger.error("holds_text_check_failed", collection=collection, error=str(e))
            return False

    async def peek_paper_metadata_row(
        self, collection: str, paper_id: str
    ) -> dict[str, Any] | None:
        """Return one raw metadata dict for a paper_id (any chunk), or None."""
        try:
            coll = self.client.get_collection(name=collection)
            r = coll.get(
                where={"paper_id": {"$in": paper_id_forms(paper_id)}},
                limit=1,
                include=["metadatas"],
            )
            metas = r.get("metadatas") or []
            return metas[0] if metas else None
        except Exception as e:
            logger.error(
                "peek_paper_metadata_failed",
                collection=collection,
                paper_id=paper_id,
                error=str(e),
            )
            return None

    async def list_paper_metadata(self, collection: str) -> list[dict[str, Any]]:
        """One merged row per ``paper_id`` for title/DOI resolution (RAG scope)."""
        try:
            coll = self.client.get_collection(name=collection)
            metas = [m for page in _read_pages(coll, ["metadatas"]) for m in page["metadatas"]]
        except Exception as e:
            logger.error(
                "list_paper_metadata_failed",
                collection=collection,
                error=str(e),
            )
            return []

        by_pid: dict[str, dict[str, Any]] = {}
        for m in metas:
            if not m:
                continue
            pid = m.get("paper_id")
            if not pid:
                continue
            cur = by_pid.get(pid)
            if cur is None:
                by_pid[pid] = {
                    "paper_id": pid,
                    "title": m.get("title"),
                    "authors": m.get("authors"),
                    "year": m.get("year"),
                    "journal": m.get("journal"),
                    "doi": m.get("doi"),
                    "abstract": m.get("abstract"),
                }
            else:
                for k in ("title", "authors", "journal", "doi", "abstract"):
                    if m.get(k) and not cur.get(k):
                        cur[k] = m[k]
                if m.get("year") is not None and cur.get("year") is None:
                    cur["year"] = m["year"]
        return list(by_pid.values())

    async def sample_paper_titles(self, collection: str, limit: int = 12) -> list[str]:
        """Up to ``limit`` distinct paper titles, read from a bounded slice.

        For callers that need a taste of a collection, not its contents:
        only the first rows are read, in a worker thread, so a large
        collection costs no more than a small one and the event loop stays
        free. Missing collection or error -> empty list.
        """
        max_rows = max(limit, 1) * 40

        def _read() -> list[str]:
            coll = self.client.get_collection(name=collection)
            result = coll.get(include=["metadatas"], limit=max_rows)
            titles: list[str] = []
            for meta in result.get("metadatas") or []:
                title = ((meta or {}).get("title") or "").strip()
                if title and title not in titles:
                    titles.append(title)
                    if len(titles) >= limit:
                        break
            return titles

        try:
            return await asyncio.to_thread(_read)
        except Exception as e:
            logger.info("sample_paper_titles_failed", collection=collection, error=str(e))
            return []

    async def list_chunk_texts(self, collection: str, limit: int = 2000) -> list[str]:
        """Return up to ``limit`` chunk documents from a collection.

        Fallback lexical (BM25) reference corpus for similarity screening when
        a KB has no stored abstracts. Empty docs dropped; missing collection
        / errors -> empty list.
        """
        try:
            coll = self.client.get_collection(name=collection)
            got = coll.get(limit=limit, include=["documents"])
        except Exception as e:
            logger.warning("list_chunk_texts_failed", collection=collection, error=str(e))
            return []
        return [d for d in (got.get("documents") or []) if d]

    async def list_paper_chunks(
        self, collection: str, max_per_paper: int = 20
    ) -> dict[str, list[str]]:
        """Per-``paper_id`` list of chunk texts (at most ``max_per_paper`` each).

        Used to represent papers that have no stored abstract: their chunk texts
        become the per-paper reference list for similarity scoring.
        """
        try:
            coll = self.client.get_collection(name=collection)
            rows = [
                row
                for page in _read_pages(coll, ["documents", "metadatas"])
                for row in zip(page["documents"], page["metadatas"], strict=True)
            ]
        except Exception as e:
            logger.error("list_paper_chunks_failed", collection=collection, error=str(e))
            return {}
        by_paper: dict[str, list[str]] = {}
        for doc, meta in rows:
            if not doc:
                continue
            pid = (meta or {}).get("paper_id") or ""
            if not pid:
                continue
            bucket = by_paper.setdefault(pid, [])
            if len(bucket) < max_per_paper:
                bucket.append(doc)
        return by_paper

    async def list_paper_ids_in_collection(
        self, collection_name: str
    ) -> list[tuple[str, str, int]]:
        """Return distinct ``(paper_id, title, chunk_count)`` for a collection.

        Backs the ``perspicacite://kb/{name}/papers`` MCP resource when the
        per-KB event log (Wave 4.3) is missing or empty (older KBs).
        Returns ``[]`` if the collection doesn't exist or none of the
        chunks carry a ``paper_id`` metadata key.
        """
        try:
            coll = self.client.get_collection(name=collection_name)
        except Exception as e:
            logger.warning(
                "list_paper_ids_collection_missing",
                collection=collection_name,
                error=str(e),
            )
            return []
        try:
            metas = [m for page in _read_pages(coll, ["metadatas"]) for m in page["metadatas"]]
        except Exception as e:
            logger.error(
                "list_paper_ids_get_failed",
                collection=collection_name,
                error=str(e),
            )
            return []
        counts: dict[str, dict[str, Any]] = {}
        for meta in metas:
            if not meta:
                continue
            pid = meta.get("paper_id")
            if not pid:
                continue
            entry = counts.setdefault(pid, {"title": meta.get("title", "") or "", "n": 0})
            entry["n"] += 1
            # Backfill title from any later chunk that has one.
            if not entry["title"] and meta.get("title"):
                entry["title"] = meta["title"]
        return [(pid, info["title"], info["n"]) for pid, info in counts.items()]

    async def get_chunks_by_paper_ids(
        self,
        collection: str,
        paper_ids: list[str],
    ) -> list[DocumentChunk]:
        """Fetch all chunks for given paper IDs using metadata filter.

        Uses coll.get() with ``$in`` filter — no embedding needed. A DOI finds
        its paper with or without ``doi:``.
        Results are sorted by (paper_id, chunk_index) for contiguous reading.
        """
        if not paper_ids:
            return []
        try:
            coll = self.client.get_collection(name=collection)
            all_chunks: list[DocumentChunk] = []
            for result in _pages_of_papers(coll, paper_ids, ["documents", "metadatas"]):
                for j, doc in enumerate(result["documents"]):
                    meta = result["metadatas"][j] if result["metadatas"] else {}
                    chunk = DocumentChunk(
                        id=result["ids"][j],
                        text=doc or "",
                        metadata=_metadata_to_chunk(meta),
                    )
                    all_chunks.append(chunk)
            all_chunks.sort(
                key=lambda c: (c.metadata.paper_id or "", c.metadata.chunk_index or 0)
            )
            logger.info(
                "get_chunks_by_paper_ids",
                collection=collection,
                paper_count=len(paper_ids),
                chunk_count=len(all_chunks),
            )
            return all_chunks
        except Exception as e:
            logger.error(
                "get_chunks_by_paper_ids_failed",
                collection=collection,
                error=str(e),
            )
            return []

    async def update_metadata(self, collection: str, chunks: list[DocumentChunk]) -> None:
        """Write the metadata of chunks that a collection holds. Text and vectors stay."""
        # Chroma keeps a key that is not given: an empty list has to be written.
        empty = {f"{field}_json": "[]" for field in _LIST_FIELDS}
        self.client.get_collection(name=collection).update(
            ids=[chunk.id for chunk in chunks],
            metadatas=[{**empty, **_chunk_to_metadata(chunk.metadata)} for chunk in chunks],
        )

    async def delete_documents(self, collection: str, ids: list[str]) -> int:
        """Delete documents by ID."""
        try:
            coll = self.client.get_collection(name=collection)
            coll.delete(ids=ids)
            self._writes[collection] += 1
            logger.info(
                "documents_deleted",
                collection=collection,
                count=len(ids),
            )
            return len(ids)
        except Exception as e:
            logger.error(
                "delete_documents_failed",
                collection=collection,
                error=str(e),
            )
            raise


# Chroma asks SQLite for one value per row, and SQLite takes 32,766 of them at most.
_ROWS_PER_READ = 10_000
_PAPERS_PER_READ = 400
# Chunks ranked in a search with words: so many by the vector, so many by the words.
_CANDIDATES = 150
# Chunks whose words are kept in memory, about 3 kB each.
_WORDS_KEPT = 100_000


def _chunk_from_row(row_id: str, text: str | None, metadata: Any) -> DocumentChunk:
    """Return the chunk that a row holds. Some old rows have no metadata but the id of the paper."""
    return DocumentChunk(
        id=row_id,
        text=text or "",
        metadata=_metadata_to_chunk(metadata or {"paper_id": row_id.removesuffix("_metadata")}),
    )


def _cosines(vectors: Any, query: list[float]) -> np.ndarray:
    """Return the cosine of each vector with that of the query."""
    rows, wanted = np.asarray(vectors, dtype=np.float32), np.asarray(query, dtype=np.float32)
    lengths = np.linalg.norm(rows, axis=1) * np.linalg.norm(wanted)
    cosines: np.ndarray = rows @ wanted / np.maximum(lengths, 1e-9)
    return cosines


def _read_pages(
    coll: Any, include: list[str], where: dict[str, Any] | None = None
) -> Iterator[Any]:
    """Yield the rows of a collection page by page. A single read of a large one fails."""
    for offset in itertools.count(0, _ROWS_PER_READ):
        page = coll.get(where=where, include=include, limit=_ROWS_PER_READ, offset=offset)
        yield page
        if len(page["ids"]) < _ROWS_PER_READ:
            return


def _pages_of_papers(coll: Any, paper_ids: Iterable[str], include: list[str]) -> Iterator[Any]:
    """Yield the rows of these papers, whichever form of their id the collection holds."""
    forms = list(dict.fromkeys(form for pid in paper_ids for form in paper_id_forms(pid)))
    for start in range(0, len(forms), _PAPERS_PER_READ):
        batch = forms[start : start + _PAPERS_PER_READ]
        yield from _read_pages(coll, include, {"paper_id": {"$in": batch}})


def _held_texts(coll: Any, ids: list[str]) -> dict[str, str]:
    """Return the text that a collection holds under each of these ids."""
    held: dict[str, str] = {}
    for start in range(0, len(ids), _ROWS_PER_READ):
        rows = coll.get(ids=ids[start : start + _ROWS_PER_READ], include=["documents"])
        held.update(zip(rows["ids"], rows["documents"], strict=True))
    return held


def _rows_of_former_text(coll: Any, chunks: list[DocumentChunk]) -> dict[str, str]:
    """Return the rows that a collection holds for these papers and that are not in ``chunks``.

    Each id with its paper. The metadata and the abstract of a paper are left out: a new text may
    come without them.
    """
    paper_ids = {chunk.metadata.paper_id for chunk in chunks if chunk.metadata.paper_id}
    kept = {chunk.id for chunk in chunks}
    return {
        row_id: meta["paper_id"]
        for page in _pages_of_papers(coll, paper_ids, ["metadatas"])
        for row_id, meta in zip(page["ids"], page["metadatas"], strict=True)
        if row_id not in kept and not row_id.endswith(("_metadata", "_abstract"))
    }


def _compose_embedding_text(
    chunk: DocumentChunk, *, extra_context: str | None = None,
) -> str:
    """Build the text that goes into the embedding model for a chunk.

    Two stacked prefixes, both embedding-only (stored chunk.text and
    Chroma's `documents` field are unchanged):

    1. **Structural** — paper title, section, heading_path. Free, no
       LLM calls.
    2. **LLM-generated context** — Anthropic-style contextual retrieval,
       passed via ``extra_context``. Caller is responsible for
       generating it (see ``retrieval.contextual.generate_chunk_context``).

    Layout:
        [<extra_context (LLM-generated)>]

        [<title>] · [<section> | <heading_path>] · [<source_section>]
        <chunk.text>

    Empty/missing fields are skipped. Each prefix is capped so it
    can't drown short chunks in metadata.
    """
    md = chunk.metadata
    parts: list[str] = []
    if md.title:
        parts.append(md.title.strip())
    # Prefer explicit `section`; fall back to joined `heading_path`.
    section = md.section
    if not section and md.heading_path:
        section = " > ".join(str(h) for h in md.heading_path if h)
    if section:
        parts.append(section.strip())
    if md.source_section and md.source_section != section:
        parts.append(str(md.source_section).strip())
    structural = " · ".join(parts) if parts else ""
    if len(structural) > 280:
        structural = structural[:277] + "..."

    extra = (extra_context or "").strip()
    # Cap LLM prefix separately at 500 chars (slightly above the
    # configured contextual_retrieval_max_chars default of 400).
    if len(extra) > 500:
        extra = extra[:497] + "..."

    if not extra and not structural:
        return chunk.text
    blocks: list[str] = []
    if extra:
        blocks.append(extra)
    if structural:
        blocks.append(structural)
    blocks.append(chunk.text)
    return "\n\n".join(blocks)


_LIST_FIELDS = ("heading_path", "figure_refs", "table_refs", "resource_refs", "imports")


def _chunk_to_metadata(metadata: ChunkMetadata) -> dict[str, Any]:
    """Convert ChunkMetadata to Chroma metadata dict.

    ChromaDB only accepts simple types: str, int, float, bool.
    None values are not allowed. List values are stored as JSON strings
    under the ``<field>_json`` key so we can round-trip them via
    ``_metadata_to_chunk``.
    """
    result: dict[str, Any] = {
        "paper_id": metadata.paper_id,
        "chunk_index": metadata.chunk_index,
        "source": metadata.source.value if metadata.source else "bibtex",
    }

    # Scalar identity / metadata fields
    scalar_fields = (
        "section", "page_number", "title", "authors", "year", "journal", "doi", "url",
        "abstract", "license_id",
        "content_type", "language", "source_file_path",
        "source_section", "page", "parent_paper_id",
        "symbol_name", "symbol_kind", "parent_class",
        "start_line", "end_line", "docstring",
        "embedding_model", "source_via", "cited_tool", "discovery_score",
    )
    for field in scalar_fields:
        val = getattr(metadata, field, None)
        if val is not None:
            result[field] = val

    # Bool fields (False is meaningful, not "missing")
    result["is_external"] = bool(getattr(metadata, "is_external", False))

    # Tuple-encoded char span -> "start,end" string (Chroma can't store tuples)
    cs = getattr(metadata, "char_span", None)
    if cs is not None and len(cs) == 2:
        result["char_span"] = f"{int(cs[0])},{int(cs[1])}"

    # List fields -> JSON string ("[]" omitted)
    import json as _json
    for field in _LIST_FIELDS:
        val = getattr(metadata, field, None)
        if val:
            result[f"{field}_json"] = _json.dumps(list(val))

    # ASB paper metadata JSON (round-trip through chroma)
    if getattr(metadata, "paper_metadata_json", None) is not None:
        result["paper_metadata_json"] = metadata.paper_metadata_json

    return result


def _metadata_to_chunk(metadata: dict[str, Any]) -> ChunkMetadata:
    """Convert Chroma metadata dict to ChunkMetadata."""
    import json as _json

    from perspicacite.models.papers import PaperSource

    def _list(key: str) -> list[Any]:
        raw = metadata.get(f"{key}_json")
        if not raw:
            return []
        try:
            parsed = _json.loads(raw)
            return list(parsed) if isinstance(parsed, list) else []
        except Exception:
            return []

    cs_raw = metadata.get("char_span")
    char_span: tuple[int, int] | None = None
    if isinstance(cs_raw, str) and "," in cs_raw:
        try:
            a, b = cs_raw.split(",", 1)
            char_span = (int(a), int(b))
        except Exception:
            char_span = None

    return ChunkMetadata(
        paper_id=metadata.get("paper_id", ""),
        chunk_index=metadata.get("chunk_index", 0),
        section=metadata.get("section"),
        page_number=metadata.get("page_number"),
        source=PaperSource(metadata.get("source", "bibtex")),
        title=metadata.get("title"),
        authors=metadata.get("authors"),
        year=metadata.get("year"),
        journal=metadata.get("journal"),
        doi=metadata.get("doi"),
        url=metadata.get("url"),
        abstract=metadata.get("abstract"),
        license_id=metadata.get("license_id"),
        content_type=metadata.get("content_type"),
        language=metadata.get("language"),
        heading_path=_list("heading_path") or None,
        source_file_path=metadata.get("source_file_path"),
        source_section=metadata.get("source_section"),
        page=metadata.get("page"),
        char_span=char_span,
        figure_refs=_list("figure_refs"),
        table_refs=_list("table_refs"),
        resource_refs=_list("resource_refs"),
        parent_paper_id=metadata.get("parent_paper_id"),
        is_external=bool(metadata.get("is_external", False)),
        symbol_name=metadata.get("symbol_name"),
        symbol_kind=metadata.get("symbol_kind"),
        parent_class=metadata.get("parent_class"),
        start_line=metadata.get("start_line"),
        end_line=metadata.get("end_line"),
        docstring=metadata.get("docstring"),
        imports=_list("imports"),
        embedding_model=metadata.get("embedding_model"),
        source_via=metadata.get("source_via"),
        cited_tool=metadata.get("cited_tool"),
        discovery_score=metadata.get("discovery_score"),
        paper_metadata_json=metadata.get("paper_metadata_json"),
    )


def _filters_to_where(filters: SearchFilters) -> dict[str, Any] | None:
    """Convert SearchFilters to Chroma where clause."""
    conditions = []

    if filters.year_min is not None:
        conditions.append({"year": {"$gte": filters.year_min}})
    if filters.year_max is not None:
        conditions.append({"year": {"$lte": filters.year_max}})
    if filters.authors:
        # Chroma doesn't support array contains directly
        # Use $in for each author
        conditions.append({"authors": {"$in": filters.authors}})
    if filters.journals:
        conditions.append({"journal": {"$in": filters.journals}})
    if filters.sources:
        conditions.append(
            {"source": {"$in": [s.value for s in filters.sources]}}
        )
    if filters.source_skill is not None:
        # 2026-05-15: composite skill-bundle KBs stamp each chunk with
        # `source_skill=<bundle.yml:name>` so queries can filter to one
        # skill inside a composite KB.
        conditions.append({"source_skill": filters.source_skill})
    if filters.paper_ids:
        conditions.append({"paper_id": {"$in": filters.paper_ids}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


if __name__ == "__main__":
    # Offline smoke check: no client, no chroma_db/ access.
    print(f"hnsw_index_budget={_hnsw_index_budget()}")
    print(f"open_fd_count={open_fd_count()}")
    assert _hnsw_index_budget() == CHROMA_HNSW_FD_BUDGET // CHROMA_FDS_PER_HNSW_INDEX
    assert open_fd_count() == FD_COUNT_UNAVAILABLE or open_fd_count() > 0
    assert _claim_budget_for("/smoke/only") is True
    assert _claim_budget_for("/smoke/only") is False
    print("chroma_store smoke ok")

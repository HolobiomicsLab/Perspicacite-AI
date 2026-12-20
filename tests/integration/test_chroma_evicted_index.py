"""Regression: a knowledge base whose index left chroma's cache must still answer.

chromadb 1.5.9 keeps the HNSW index of a small collection in memory only: it is
written to disk once ``hnsw:sync_threshold`` (1,000) records have been added,
and a paper knowledge base holds a few dozen. The index is rebuilt from the
write-ahead log the first time a process touches the collection, and chroma
remembers the collection as done. When the bounded index cache then drops that
index, nothing rebuilds it: the next vector query fails with
``Error creating hnsw segment reader: Nothing found on disk`` until the process
ends, while listing the collection's chunks keeps working.

Production signature, 2026-12-19: the server (cache of 409 indices) had served
a set of paper knowledge bases, a sweep then read 471 others, and every later
vector query on the first set failed for fourteen hours. The cache drops
indices long before it is full: with 204 places, 8 of the first 100 collections
opened were already lost.

The store now rebuilds its chroma client when chroma reports a lost index and
asks again. These tests reproduce the loss on a store written by another
process, as a server finds it at start-up.
"""

import subprocess
import sys

import pytest

from perspicacite.retrieval import chroma_store
from perspicacite.retrieval.chroma_store import ChromaVectorStore, is_lost_index_error

# Three quarters of the shrunken cache: about a fifth are lost at this load.
COLLECTION_COUNT = 150
VECTORS_PER_COLLECTION = 3
EMBEDDING_DIM = 8
# chroma sizes its cache as soft limit // 5; below ~500 its runtime aborts.
TEST_SOFT_FD_LIMIT = 1024

WRITE_STORE = """
import sys
import chromadb
path, count, per, dim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
client = chromadb.PersistentClient(path=path)
for index in range(count):
    collection = client.create_collection(f"paper{index:04d}", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[f"{index}-{n}" for n in range(per)],
        embeddings=[[0.01 * n + 0.02 * index + 0.5] * (dim - 1) + [1.0] for n in range(per)],
        documents=[f"chunk {n} of paper {index}" for n in range(per)],
        metadatas=[{"paper_id": f"paper{index:04d}", "chunk_index": n} for n in range(per)],
    )
"""


def _name(index: int) -> str:
    return f"paper{index:04d}"


def _query_vector(index: int) -> list[float]:
    return [0.02 * index + 0.5] * (EMBEDDING_DIM - 1) + [1.0]


@pytest.fixture
def written_store(tmp_path):
    """A store of many small collections, written by another process."""
    path = str((tmp_path / "kb").resolve())
    subprocess.run(
        [
            sys.executable,
            "-c",
            WRITE_STORE,
            path,
            str(COLLECTION_COUNT),
            str(VECTORS_PER_COLLECTION),
            str(EMBEDDING_DIM),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )
    return path


@pytest.fixture
def shrunken_budget(monkeypatch):
    """Shrink the descriptor budget so indices are lost within the test."""
    monkeypatch.setattr(chroma_store, "CHROMA_HNSW_FD_BUDGET", TEST_SOFT_FD_LIMIT)
    chroma_store._budgeted_persist_dirs.clear()
    yield
    chroma_store._budgeted_persist_dirs.clear()


def _raw_query(store: ChromaVectorStore, index: int) -> list[str]:
    """Query through chroma alone, with no recovery."""
    collection = store.client.get_collection(name=_name(index))
    return collection.query(query_embeddings=[_query_vector(index)], n_results=2)["ids"][0]


def _lost_after_one_pass(store: ChromaVectorStore) -> list[int]:
    """Collections chroma can no longer query once each has been queried once."""
    for index in range(COLLECTION_COUNT):
        _raw_query(store, index)
    lost = []
    for index in range(COLLECTION_COUNT):
        try:
            _raw_query(store, index)
        except Exception as error:
            if not is_lost_index_error(error):
                raise
            lost.append(index)
    return lost


@pytest.mark.asyncio
async def test_search_answers_for_collections_chroma_lost(
    written_store, shrunken_budget, mock_embedding_provider
):
    """Every collection still answers a vector search after chroma lost some."""
    store = ChromaVectorStore(persist_dir=written_store, embedding_provider=mock_embedding_provider)
    lost = _lost_after_one_pass(store)
    if not lost:
        pytest.skip("chromadb lost no index in this run; nothing to recover from")

    for index in lost:
        hits = await store.search(_name(index), _query_vector(index), top_k=2)
        assert len(hits) == 2, f"{_name(index)} returned {len(hits)} hits after its index was lost"
        assert hits[0].chunk.metadata.paper_id == _name(index)

    assert chroma_store.client_rebuilds(store.persist_dir) >= 1


@pytest.mark.asyncio
async def test_two_stores_on_one_directory_both_recover(
    written_store, shrunken_budget, mock_embedding_provider
):
    """The web app and the MCP server each hold a store on the same directory."""
    first = ChromaVectorStore(persist_dir=written_store, embedding_provider=mock_embedding_provider)
    second = ChromaVectorStore(
        persist_dir=written_store, embedding_provider=mock_embedding_provider
    )
    lost = _lost_after_one_pass(first)
    if not lost:
        pytest.skip("chromadb lost no index in this run; nothing to recover from")

    assert len(await first.search(_name(lost[0]), _query_vector(lost[0]), top_k=2)) == 2
    assert first.client is second.client, (
        "a rebuilt client must replace the old one for both stores"
    )
    assert len(await second.search(_name(lost[-1]), _query_vector(lost[-1]), top_k=2)) == 2


def test_embedding_reads_recover_too(written_store, shrunken_budget, mock_embedding_provider):
    """Reading stored vectors needs the index as a query does."""
    store = ChromaVectorStore(persist_dir=written_store, embedding_provider=mock_embedding_provider)
    lost = _lost_after_one_pass(store)
    if not lost:
        pytest.skip("chromadb lost no index in this run; nothing to recover from")

    got = store.with_collection(
        _name(lost[0]), lambda collection: collection.get(limit=2, include=["embeddings"])
    )
    assert len(got["embeddings"]) == 2

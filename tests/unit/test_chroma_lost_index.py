"""The store rebuilds its chroma client when chroma reports a lost index, once.

The loss itself is reproduced against a real chroma store in
``tests/integration/test_chroma_evicted_index.py``. These tests pin the rule
around it with stub clients: which error triggers a rebuild, that the query is
asked again exactly once, and that nothing else is retried.
"""

import pytest

from perspicacite.retrieval import chroma_store
from perspicacite.retrieval.chroma_store import ChromaVectorStore, is_lost_index_error

LOST_INDEX = (
    "Error executing plan: Internal error: Error creating hnsw segment reader: "
    "Nothing found on disk"
)
HITS = {
    "ids": [["chunk-1"]],
    "documents": [["text of chunk 1"]],
    "metadatas": [[{"paper_id": "paper-1", "chunk_index": 0}]],
    "distances": [[0.1]],
}
QUERY_VECTOR = [0.1, 0.2, 0.3]


class _Collection:
    def __init__(self, outcomes):
        self._outcomes = outcomes

    def query(self, **_kwargs):
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _Client:
    """A chroma client whose collection answers from a script of outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.closed = False

    def get_collection(self, name):
        return _Collection(self.outcomes)

    def close(self):
        self.closed = True


@pytest.fixture
def store(tmp_path, mock_embedding_provider):
    return ChromaVectorStore(
        persist_dir=str(tmp_path / "kb"), embedding_provider=mock_embedding_provider
    )


@pytest.fixture
def healthy_replacement(monkeypatch):
    """Make every rebuilt client a stub that answers."""
    built = []

    def _build(_persist_dir):
        built.append(_Client([HITS]))
        return built[-1]

    monkeypatch.setattr(chroma_store, "_bounded_chroma_client", _build)
    return built


def test_the_lost_index_error_is_recognised():
    assert is_lost_index_error(RuntimeError(LOST_INDEX))
    assert not is_lost_index_error(RuntimeError("Collection [kb_x] does not exist"))
    assert not is_lost_index_error(RuntimeError("database is locked"))


@pytest.mark.asyncio
async def test_a_lost_index_rebuilds_the_client_and_asks_again(store, healthy_replacement):
    failing = _Client([RuntimeError(LOST_INDEX)])
    chroma_store._clients[store.persist_dir] = failing

    hits = await store.search("kb_paper", QUERY_VECTOR, top_k=1)

    assert [hit.chunk.id for hit in hits] == ["chunk-1"]
    assert len(healthy_replacement) == 1, "one rebuild for one lost index"
    assert failing.closed, "the client that lost the index is closed"
    assert store.client is healthy_replacement[0]


@pytest.mark.asyncio
async def test_another_error_is_not_retried(store, healthy_replacement):
    chroma_store._clients[store.persist_dir] = _Client([RuntimeError("database is locked")])

    with pytest.raises(RuntimeError, match="database is locked"):
        await store.search("kb_paper", QUERY_VECTOR, top_k=1)

    assert healthy_replacement == []


@pytest.mark.asyncio
async def test_a_second_loss_in_a_row_is_raised_not_looped(store, monkeypatch):
    built = []

    def _build(_persist_dir):
        built.append(_Client([RuntimeError(LOST_INDEX)]))
        return built[-1]

    monkeypatch.setattr(chroma_store, "_bounded_chroma_client", _build)
    chroma_store._clients[store.persist_dir] = _Client([RuntimeError(LOST_INDEX)])

    with pytest.raises(RuntimeError, match="hnsw segment reader"):
        await store.search("kb_paper", QUERY_VECTOR, top_k=1)

    assert len(built) == 1


def test_a_client_someone_already_replaced_is_not_rebuilt_again(store, healthy_replacement):
    """Two callers saw the same client fail; the second finds it replaced."""
    stale = _Client([])
    chroma_store._clients[store.persist_dir] = stale
    first = chroma_store.rebuild_chroma_client(store.persist_dir, lost=stale)

    second = chroma_store.rebuild_chroma_client(store.persist_dir, lost=stale)

    assert second is first
    assert len(healthy_replacement) == 1


def test_rebuilds_are_counted_per_directory(store, healthy_replacement):
    before = chroma_store.client_rebuilds(store.persist_dir)
    chroma_store.rebuild_chroma_client(store.persist_dir)
    assert chroma_store.client_rebuilds(store.persist_dir) == before + 1

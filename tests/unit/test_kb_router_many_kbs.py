"""Routing over a large registry must not read every collection."""

from types import SimpleNamespace

import pytest

from perspicacite.rag import kb_router
from perspicacite.rag.kb_router import MAX_KBS_WITH_TITLE_SAMPLE, auto_route_kbs


class _CountingStore:
    def __init__(self, titles_by_collection: dict[str, list[str]] | None = None) -> None:
        self.read: list[str] = []
        self._titles = titles_by_collection or {}

    async def list_paper_metadata(self, collection_name: str) -> list[dict]:
        self.read.append(collection_name)
        return [{"title": t} for t in self._titles.get(collection_name, [])]


def _kb(name: str, description: str = "") -> SimpleNamespace:
    return SimpleNamespace(name=name, description=description, collection_name=f"c_{name}")


@pytest.fixture(autouse=True)
def _clear_bm25_cache():
    kb_router._BM25_CACHE.clear()
    yield
    kb_router._BM25_CACHE.clear()


@pytest.mark.asyncio
async def test_large_registry_reads_only_the_preselected_collections():
    kbs = [_kb(f"run-{i:04d}", "imported from references.bib") for i in range(400)]
    kbs.append(_kb("nmr-structure-elucidation", "Structure elucidation of natural products"))
    store = _CountingStore(
        {"c_nmr-structure-elucidation": ["NMR shift prediction for elucidation"]}
    )

    hits = await auto_route_kbs(
        query="structure elucidation by NMR", kb_metas=kbs, vector_store=store, top_k=3
    )

    assert len(store.read) <= MAX_KBS_WITH_TITLE_SAMPLE
    assert "c_nmr-structure-elucidation" in store.read
    assert hits[0].kb_name == "nmr-structure-elucidation"
    assert any("name and description" in w for w in hits.warnings)


@pytest.mark.asyncio
async def test_large_registry_without_a_registry_match_reads_nothing():
    kbs = [_kb(f"run-{i:04d}") for i in range(400)]
    store = _CountingStore()

    hits = await auto_route_kbs(
        query="structure elucidation by NMR", kb_metas=kbs, vector_store=store, top_k=3
    )

    assert list(hits) == []
    assert store.read == []
    assert any("name and description" in w for w in hits.warnings)


@pytest.mark.asyncio
async def test_small_candidate_set_still_samples_every_collection():
    kbs = [_kb("alpha"), _kb("beta")]
    store = _CountingStore({"c_beta": ["Structure elucidation by NMR"]})

    hits = await auto_route_kbs(
        query="structure elucidation by NMR", kb_metas=kbs, vector_store=store, top_k=2
    )

    assert sorted(store.read) == ["c_alpha", "c_beta"]
    assert hits[0].kb_name == "beta"
    assert list(getattr(hits, "warnings", [])) == []


class _SamplingStore:
    def __init__(self) -> None:
        self.sampled: list[tuple[str, int]] = []

    async def sample_paper_titles(self, collection_name: str, limit: int) -> list[str]:
        self.sampled.append((collection_name, limit))
        return ["Structure elucidation by NMR"] if collection_name == "c_beta" else []

    async def list_paper_metadata(self, collection_name: str) -> list[dict]:
        raise AssertionError("the whole collection must not be read for a title sample")


@pytest.mark.asyncio
async def test_a_store_with_a_bounded_sample_is_not_asked_for_every_paper():
    store = _SamplingStore()

    hits = await auto_route_kbs(
        query="structure elucidation by NMR",
        kb_metas=[_kb("alpha"), _kb("beta")],
        vector_store=store,
        top_k=2,
    )

    assert [c for c, _ in store.sampled] == ["c_alpha", "c_beta"]
    assert hits[0].kb_name == "beta"


@pytest.mark.asyncio
async def test_chroma_title_sample_reads_a_bounded_slice():
    from perspicacite.retrieval.chroma_store import ChromaVectorStore

    asked: dict = {}

    class _Coll:
        def get(self, **kwargs):
            asked.update(kwargs)
            return {"metadatas": [{"title": "A"}, {"title": "A"}, None, {"title": "B"}, {}]}

    class _Client:
        def get_collection(self, name):
            return _Coll()

    store = ChromaVectorStore.__new__(ChromaVectorStore)
    store.client = _Client()

    assert await store.sample_paper_titles("c", limit=5) == ["A", "B"]
    assert asked["limit"] == 200
    assert asked["include"] == ["metadatas"]


class _SlowSamplingStore:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.started: list[str] = []

    async def sample_paper_titles(self, collection_name: str, limit: int) -> list[str]:
        import asyncio

        self.started.append(collection_name)
        await asyncio.sleep(self.seconds)
        return ["Structure elucidation by NMR"]


@pytest.mark.asyncio
async def test_title_sampling_stops_at_its_time_budget(monkeypatch):
    import time

    monkeypatch.setattr(kb_router, "TITLE_SAMPLE_BUDGET_S", 0.25)
    store = _SlowSamplingStore(seconds=0.1)
    kbs = [_kb(f"nmr-elucidation-{i}", "structure elucidation") for i in range(20)]

    started = time.monotonic()
    hits = await auto_route_kbs(
        query="structure elucidation by NMR", kb_metas=kbs, vector_store=store, top_k=20,
        score_threshold=0.0,
    )
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert 1 <= len(store.started) < 20
    assert len(hits) == 20
    assert any("ranked on name and description" in w for w in hits.warnings)

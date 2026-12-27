"""What a knowledge base holds after papers and files are added to it again.

The store is a real one. A second addition used to count everything twice, to embed everything
again, and to keep the former text of a document that had changed.
"""

from __future__ import annotations

import asyncio
import shutil
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from perspicacite.config.schema import Config
from perspicacite.integrations.local_docs import ingest_local_documents
from perspicacite.jobs.registry import JobRegistry
from perspicacite.mcp import server
from perspicacite.memory.session_store import SessionStore
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.models.papers import Paper, paper_id_forms
from perspicacite.pipeline import bibtex_kb
from perspicacite.pipeline.asb import collection_ingest
from perspicacite.pipeline.capsule_builder import row_of_paper
from perspicacite.rag.kb_compat import open_kb_to_add
from perspicacite.retrieval import chroma_store
from perspicacite.retrieval.chroma_store import ChromaVectorStore

if TYPE_CHECKING:
    from pathlib import Path

DOI = "10.1/x"
NAME = chroma_collection_name_for_kb("kb")


class Model:
    """An embedding model that keeps what it was asked."""

    model_name = "all-MiniLM-L6-v2"
    dimension = 3

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.asked.extend(texts)
        return [[1.0, float(len(text)), 1.0] for text in texts]


@pytest.fixture
def app(tmp_path: Path) -> Any:
    """The state of a server with one empty knowledge base, "kb"."""
    model = Model()
    state = SimpleNamespace(
        config=Config(),
        embedding_provider=model,
        vector_store=ChromaVectorStore(str(tmp_path / "chroma"), model),
        session_store=SessionStore(tmp_path / "sessions.db"),
        job_registry=JobRegistry(tmp_path / "sessions.db"),
        llm_client=None,
        pdf_parser=None,
    )
    state.config.capsule.auto_build_on_ingest = False

    async def _create() -> None:
        await state.session_store.init_db()
        await state.vector_store.create_collection(NAME)
        kb = KnowledgeBase(name="kb", collection_name=NAME, embedding_model=model.model_name)
        await state.session_store.save_kb_metadata(kb)

    asyncio.run(_create())
    return state


def _rows(app: Any) -> dict[str, str]:
    """The text that the collection holds under each id."""
    got = app.vector_store.client.get_collection(NAME).get(include=["documents"])
    return dict(zip(got["ids"], got["documents"], strict=True))


async def _numbers(app: Any) -> tuple[int, int]:
    kb = await app.session_store.get_kb_metadata("kb")
    return kb.paper_count, kb.chunk_count


async def _add(app: Any, **paper: Any) -> int:
    """Add a paper as every import does, and return the number of chunks written."""
    kb = await app.session_store.get_kb_metadata("kb")
    written = await open_kb_to_add(app, kb).add_papers([Paper(id=DOI, title="T", doi=DOI, **paper)])
    await app.session_store.save_kb_counts(kb, app.vector_store)
    return written


async def _ingest(app: Any, *files: Path) -> dict[str, Any]:
    job = await app.job_registry.create("local_docs", total=0)
    return await ingest_local_documents(
        kb_name="kb", paths=list(files), app_state=app, registry=app.job_registry, job_id=job
    )


async def test_the_same_paper_twice_is_one_paper_and_costs_nothing(app: Any) -> None:
    assert await _add(app, abstract="An abstract.", full_text="A text.") == 3
    app.embedding_provider.asked.clear()
    assert await _add(app, abstract="An abstract.", full_text="A text.") == 0
    assert app.embedding_provider.asked == []
    assert await _numbers(app) == (1, 3)


async def test_a_new_text_replaces_the_former_one(app: Any) -> None:
    long = " ".join(f"word{i}" for i in range(2500))
    await _add(app, abstract="An abstract.", full_text=long)
    assert len(_rows(app)) == 6
    await _add(app, full_text="A corrected text.")
    rows = _rows(app)
    assert [rows[f"{DOI}_chunk_0"], rows[f"{DOI}_abstract"]] == [
        "A corrected text.",
        "An abstract.",
    ]
    assert sorted(rows) == [f"{DOI}_abstract", f"{DOI}_chunk_0", f"{DOI}_metadata"]
    assert await _numbers(app) == (1, 3)


async def test_an_abstract_does_not_replace_the_text(app: Any) -> None:
    await _add(app, full_text="A text.")
    await _add(app, abstract="An abstract.")
    assert _rows(app)[f"{DOI}_chunk_0"] == "A text."


async def test_a_file_that_changed_is_read_again(app: Any, tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("# Extraction\n\nMethanol at 80 %.\n\n# Volume\n\n10 mL.\n")
    assert (await _ingest(app, note))["added_chunks"] == 2
    assert await _ingest(app, note) == {"added_chunks": 0, "files": 1, "unchanged": 1}
    note.write_text("# Extraction\n\nEthanol at 50 %.\n")
    assert await _ingest(app, note) == {"added_chunks": 1, "files": 1, "unchanged": 0}
    assert list(_rows(app).values()) == ["Ethanol at 50 %."]
    assert await _numbers(app) == (1, 1)


async def test_a_file_that_lost_its_end_has_changed(app: Any, tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("# Extraction\n\nMethanol.\n\n# Volume\n\n10 mL.\n")
    await _ingest(app, note)
    note.write_text("# Extraction\n\nMethanol.\n")
    assert await _ingest(app, note) == {"added_chunks": 1, "files": 1, "unchanged": 0}
    assert list(_rows(app).values()) == ["Methanol."]


async def test_a_paper_keeps_the_id_it_has_in_the_base(app: Any) -> None:
    """A base made from a BibTeX file before version 2.3 has ``doi:`` in its ids."""
    kb = await app.session_store.get_kb_metadata("kb")
    old = Paper(id=f"doi:{DOI}", title="T", abstract="An abstract.", full_text="A text.")
    await open_kb_to_add(app, kb).add_papers([old])
    await _add(app, full_text="A corrected text.")
    rows = _rows(app)
    assert sorted(rows) == [f"doi:{DOI}_{part}" for part in ("abstract", "chunk_0", "metadata")]
    assert rows[f"doi:{DOI}_chunk_0"] == "A corrected text."
    assert await _numbers(app) == (1, 3)


async def test_two_additions_at_the_same_time_leave_one_whole_text(app: Any) -> None:
    await _add(app, full_text=" ".join(f"old{i}" for i in range(1500)))
    texts = ["Short.", " ".join(f"new{i}" for i in range(1500))]
    await asyncio.gather(*(_add(app, full_text=text) for text in texts))
    held = [text for row, text in sorted(_rows(app).items()) if "_chunk_" in row]
    assert held == ["Short."] or [text.split()[0] for text in held] == ["new0", "new800"]


async def test_the_former_text_stays_when_the_model_fails(app: Any) -> None:
    await _add(app, full_text="A text.")

    async def fails(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("no more credit")

    app.embedding_provider.embed = fails
    with pytest.raises(Exception, match="no more credit"):
        await _add(app, full_text="Another text.")
    assert _rows(app)[f"{DOI}_chunk_0"] == "A text."


def _chunk(paper_id: str, number: int = 0) -> DocumentChunk:
    meta = ChunkMetadata(paper_id=paper_id, chunk_index=number, title=paper_id)
    return DocumentChunk(id=f"{paper_id}_chunk_{number}", text=f"Text {number}.", metadata=meta)


@pytest.mark.parametrize("held", ["10.1/X", "doi:10.1/X", "10.1/x", "doi:10.1/x"])
async def test_a_doi_finds_its_paper_in_every_form(app: Any, held: str) -> None:
    store = app.vector_store
    await store.add_documents(NAME, [_chunk(held)])
    for asked in ("10.1/X", "doi:10.1/X"):
        assert await store.paper_exists(NAME, asked)
        assert await store.holds_text_of(NAME, asked)
        assert len(await store.get_chunks_by_paper_ids(NAME, [asked])) == 1
        assert row_of_paper(await store.list_paper_metadata(NAME), asked)["paper_id"] == held
    assert not await store.paper_exists(NAME, "10.1/other")


def test_other_ids_have_one_form() -> None:
    assert paper_id_forms("local:Ab12") == ["local:Ab12"]


async def test_a_large_collection_is_read_page_by_page(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chroma fails on a read of more than 32,766 rows, and the KB looked empty."""
    monkeypatch.setattr(chroma_store, "_ROWS_PER_READ", 2)
    store = app.vector_store
    await store.add_documents(NAME, [_chunk(f"10.1/{i // 2}", i) for i in range(7)])
    stats = await store.get_collection_stats(NAME)
    assert (stats["count"], stats["unique_papers"]) == (7, 4)
    assert len(await store.list_paper_metadata(NAME)) == 4
    assert sum(n for _, _, n in await store.list_paper_ids_in_collection(NAME)) == 7
    assert sum(len(texts) for texts in (await store.list_paper_chunks(NAME)).values()) == 7
    papers = [f"10.1/{i}" for i in range(4)]
    assert len(await store.get_chunks_by_paper_ids(NAME, papers)) == 7


async def test_the_numbers_stay_when_the_collection_cannot_be_read(app: Any) -> None:
    kb = await app.session_store.get_kb_metadata("kb")
    kb.paper_count, kb.chunk_count = 3, 9

    async def unread(_: str) -> dict[str, Any]:
        return {"name": NAME, "count": 0}

    await app.session_store.save_kb_counts(kb, SimpleNamespace(get_collection_stats=unread))
    assert await _numbers(app) == (3, 9)


async def test_a_bibtex_file_added_twice(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bib = tmp_path / "refs.bib"
    bib.write_text("@article{a, title={T}, doi={10.1/x}, abstract={An abstract.}}")
    monkeypatch.setattr(
        "perspicacite.llm.embeddings.create_embedding_provider", lambda **_: app.embedding_provider
    )

    async def download(papers: list[Paper], **_: Any) -> dict[str, int]:
        downloads.extend(papers)
        for paper in papers:
            paper.full_text = "A text."
        return {}

    downloads: list[Paper] = []
    monkeypatch.setattr(bibtex_kb, "enrich_papers_with_pdf", download)
    results = [
        await bibtex_kb.add_bibtex_to_existing_kb(
            app.config,
            kb_name="kb",
            bib_path=bib,
            session_db=tmp_path / "sessions.db",
            chroma_dir=tmp_path / "chroma",
        )
        for _ in range(2)
    ]
    assert [(r["new_papers"], r["skipped"], r["total_papers"]) for r in results] == [
        (1, 0, 1),
        (0, 1, 1),
    ]
    assert [paper.id for paper in downloads] == [DOI]


async def test_a_bibtex_file_completes_a_paper_known_by_its_abstract(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _add(app, abstract="An abstract.")
    bib = tmp_path / "refs.bib"
    bib.write_text("@article{a, title={T}, doi={10.1/x}, abstract={An abstract.}}")
    monkeypatch.setattr(
        "perspicacite.llm.embeddings.create_embedding_provider", lambda **_: app.embedding_provider
    )

    async def download(papers: list[Paper], **_: Any) -> dict[str, int]:
        papers[0].full_text = "A text."
        return {}

    monkeypatch.setattr(bibtex_kb, "enrich_papers_with_pdf", download)
    result = await bibtex_kb.add_bibtex_to_existing_kb(
        app.config,
        kb_name="kb",
        bib_path=bib,
        session_db=tmp_path / "sessions.db",
        chroma_dir=tmp_path / "chroma",
    )
    assert (result["new_papers"], result["chunks_added"], result["total_papers"]) == (0, 1, 1)
    assert _rows(app)[f"{DOI}_chunk_0"] == "A text."


async def test_the_tool_skips_a_paper_whose_text_is_there(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "_require_state", lambda: app)
    add = getattr(server.add_papers_to_kb, "fn", server.add_papers_to_kb)
    paper = {"title": "T", "doi": DOI, "full_text": "A text."}
    assert '"added_papers": 1' in await add("kb", [paper])
    again = await add("kb", [{"title": "T", "doi": f"doi:{DOI}"}])
    assert '"added_papers": 0' in again
    assert '"skipped_duplicates": 1' in again
    await add("kb", [{**paper, "full_text": "A corrected text."}])
    assert _rows(app)[f"{DOI}_chunk_0"] == "A corrected text."


async def test_a_skill_collection_is_counted(app: Any, tmp_path: Path) -> None:
    source = __file__.replace("unit/test_kb_upkeep.py", "fixtures/asb/skill_collection_v1")
    target = shutil.copytree(source, tmp_path / "collection")
    await collection_ingest.ingest_asb_skill_collection(
        collection_dir=target, kb_name="kb", app_state=app, ingest_linked_papers=False
    )
    papers, chunks = await _numbers(app)
    assert papers > 0
    assert chunks == len(_rows(app))

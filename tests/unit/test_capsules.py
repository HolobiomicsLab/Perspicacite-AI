"""Capsules and the text of a paper in a knowledge base, on a real store.

``build_capsule`` stopped on an error for a paper of two paragraphs or more, and the capsules made
at each import were empty: nobody gave them the PDF nor the text.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from perspicacite.config.schema import Config
from perspicacite.integrations.capsule_reader import ingest_capsule
from perspicacite.jobs.registry import JobRegistry
from perspicacite.memory.session_store import SessionStore
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.models.papers import Paper
from perspicacite.pipeline import capsule_builder
from perspicacite.pipeline.capsule_builder import build_capsule
from perspicacite.pipeline.download.pdf_cache import store_pdf
from perspicacite.pipeline.parsers.figures import FigureRecord, RawFigure
from perspicacite.rag.kb_compat import open_kb_to_add
from perspicacite.retrieval.chroma_store import ChromaVectorStore

if TYPE_CHECKING:
    from pathlib import Path

DOI = "10.1/x"
NAME = chroma_collection_name_for_kb("kb")
TEXT = (
    "Methods. We measured the spectra, see Fig. 1.\n\n"
    "Results. They are at https://github.com/lab/code.\n\n"
    "Discussion. Nothing to add."
)
FIGURE = RawFigure(
    record=FigureRecord(
        source_pdf="paper.pdf",
        page=3,
        index=1,
        width_px=400,
        height_px=300,
        caption="Figure 1. Spectra.",
        filename="fig_003_i01.png",
        ext="png",
        figure_number="1",
    ),
    image_bytes=b"PNG",
)


class Model:
    model_name = "all-MiniLM-L6-v2"
    dimension = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(len(text))] for text in texts]


class Parser:
    async def parse(self, path: Path) -> Any:
        return SimpleNamespace(text=TEXT)


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The state of a server with one empty KB, and a PDF whose only figure is Figure 1."""
    config = Config()
    config.capsule.root = tmp_path / "capsules"
    config.pdf_download.cache_dir = str(tmp_path / "papers")
    state = SimpleNamespace(
        config=config,
        embedding_provider=Model(),
        vector_store=ChromaVectorStore(str(tmp_path / "chroma"), Model()),
        session_store=SessionStore(tmp_path / "sessions.db"),
        job_registry=JobRegistry(tmp_path / "sessions.db"),
        pdf_parser=Parser(),
        llm_client=None,
    )

    async def nothing(*_: Any, **__: Any) -> int:
        return 0

    async def _create() -> None:
        await state.session_store.init_db()
        await state.vector_store.create_collection(NAME)
        kb = KnowledgeBase(name="kb", collection_name=NAME, embedding_model=Model.model_name)
        await state.session_store.save_kb_metadata(kb)

    monkeypatch.setattr(capsule_builder, "_write_supplementary_manifest", nothing)
    monkeypatch.setattr(capsule_builder, "extract_figures", lambda path: [FIGURE])
    asyncio.run(_create())
    return state


async def _add(app: Any, **paper: Any) -> None:
    kb = await app.session_store.get_kb_metadata("kb")
    await open_kb_to_add(app, kb).add_papers([Paper(id=DOI, doi=DOI, title="T", **paper)])


async def _chunks(app: Any) -> list[Any]:
    return await app.vector_store.get_chunks_by_paper_ids(NAME, [DOI])


def _capsule(app: Any, name: str) -> Any:
    path = app.config.capsule.root / "10.1__x" / name
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_the_text_of_the_base_is_marked_and_not_added_again(app: Any) -> None:
    await _add(app, abstract="An abstract.", full_text=TEXT)
    before = {chunk.id: chunk.text for chunk in await _chunks(app)}
    store_pdf(DOI, b"%PDF-1.4" + b"0" * 20_000, app.config.pdf_download.cache_dir, source="test")
    result = await build_capsule(
        paper=Paper(id=DOI, doi=DOI, title="T"), kb_name="kb", app_state=app
    )
    after = await _chunks(app)
    assert {chunk.id: chunk.text for chunk in after} == before
    (text,) = [chunk for chunk in after if chunk.id.endswith("_chunk_0")]
    assert text.metadata.figure_refs == ["pdf_p3_i1"]
    assert text.metadata.resource_refs == ["github:lab/code"]
    assert text.metadata.title == "T"
    assert (result["status"], result["figures"], result["chunks"]) == ("built", 1, 1)


async def test_a_paper_known_by_its_abstract_gets_the_text_of_its_pdf(app: Any) -> None:
    """Each paragraph was numbered from 0, and Chroma refused the second one."""
    await _add(app, abstract="An abstract.")
    store_pdf(DOI, b"%PDF-1.4" + b"0" * 20_000, app.config.pdf_download.cache_dir, source="test")
    result = await build_capsule(
        paper=Paper(id=DOI, doi=DOI, title="T"), kb_name="kb", app_state=app
    )
    texts = [c for c in await _chunks(app) if not c.id.endswith(("_metadata", "_abstract"))]
    assert result["chunks"] == len(texts) == 3
    assert [chunk.metadata.chunk_index for chunk in texts] == [0, 1, 2]
    kb = await app.session_store.get_kb_metadata("kb")
    assert (kb.paper_count, kb.chunk_count) == (1, 5)


async def test_an_import_gives_its_text_to_the_capsule(app: Any) -> None:
    paper = Paper(id=DOI, doi=DOI, title="T", full_text=TEXT)
    built = await build_capsule(paper=paper, kb_name="kb", app_state=app, ingest_chunks=False)
    assert (built["blocks"], built["resources"], built["chunks"]) == (3, 1, 0)
    assert await _chunks(app) == []


async def test_an_empty_capsule_is_built_again_and_a_full_one_is_kept(app: Any) -> None:
    paper = Paper(id=DOI, doi=DOI, title="T")
    first = await build_capsule(paper=paper, kb_name="kb", app_state=app)
    assert (first["status"], first["blocks"]) == ("built", 0)
    await _add(app, full_text=TEXT)
    second = await build_capsule(paper=paper, kb_name="kb", app_state=app)
    assert (second["status"], second["blocks"]) == ("built", 1)
    third = await build_capsule(paper=paper, kb_name="kb", app_state=app)
    assert (third["status"], third["chunks"]) == ("skipped", 1)


async def test_a_capsule_built_again_takes_away_the_marks_that_no_longer_hold(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _add(app, full_text=TEXT)
    paper = Paper(id=DOI, doi=DOI, title="T")
    store_pdf(DOI, b"%PDF-1.4" + b"0" * 20_000, app.config.pdf_download.cache_dir, source="test")
    await build_capsule(paper=paper, kb_name="kb", app_state=app)
    monkeypatch.setattr(capsule_builder, "extract_figures", lambda path: [])
    await build_capsule(paper=paper, kb_name="kb", app_state=app, force=True)
    (text,) = [chunk for chunk in await _chunks(app) if chunk.id.endswith("_chunk_0")]
    assert (text.metadata.figure_refs, text.metadata.resource_refs) == ([], ["github:lab/code"])


async def test_a_damaged_capsule_is_built_again(app: Any) -> None:
    capsule = app.config.capsule.root / "10.1__x"
    (capsule / "text").mkdir(parents=True)
    (capsule / "text" / "blocks.jsonl").write_text("{}")
    paper = Paper(id=DOI, doi=DOI, title="T", full_text=TEXT)
    for damaged in ("[]", '{"capsule_version": null}', "not json"):
        (capsule / "metadata.json").write_text(damaged)
        assert (await build_capsule(paper=paper, kb_name="kb", app_state=app))["status"] == "built"


async def test_the_local_file_of_a_paper_is_its_pdf(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []
    pdf = tmp_path / "local.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    await _add(app, full_text=TEXT)
    chunks = await _chunks(app)
    for chunk in chunks:
        chunk.metadata = chunk.metadata.model_copy(update={"source_file_path": str(pdf)})
    await app.vector_store.update_metadata(NAME, chunks)
    monkeypatch.setattr(capsule_builder, "extract_figures", lambda path: seen.append(path) or [])
    await build_capsule(paper=Paper(id=DOI, title="T"), kb_name="kb", app_state=app)
    assert seen == [pdf]


async def test_a_capsule_of_several_sections_can_be_added(app: Any, tmp_path: Path) -> None:
    capsule = tmp_path / "capsule"
    (capsule / "text").mkdir(parents=True)
    (capsule / "metadata.json").write_text(json.dumps({"capsule_version": "0.1", "paper_id": DOI}))
    blocks = [
        {"section": section, "content": f"The {section} of the paper.", "figure_refs": []}
        for section in ("methods", "results")
    ]
    (capsule / "text" / "blocks.jsonl").write_text("\n".join(json.dumps(b) for b in blocks))
    job = await app.job_registry.create("local_docs", total=0)
    args = {"kb_name": "kb", "app_state": app, "registry": app.job_registry, "job_id": job}
    assert (await ingest_capsule(capsule_dir=capsule, **args))["added_chunks"] == 2
    assert (await ingest_capsule(capsule_dir=capsule, **args))["added_chunks"] == 0
    assert [c.metadata.source_section for c in await _chunks(app)] == ["methods", "results"]

"""A knowledge base keeps the embedding model it was indexed with, also for what is added later.

The server may use another model since. Its vectors in an older KB would be refused when their
size differs, and mixed in silence when it is the same.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import perspicacite
from perspicacite.config.schema import Config
from perspicacite.llm.embeddings import EmbeddingFailedError
from perspicacite.mcp import server
from perspicacite.memory.session_store import SessionStore
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.pipeline import download
from perspicacite.pipeline.download.base import PaperContent
from perspicacite.rag import kb_compat
from perspicacite.retrieval.chroma_store import ChromaVectorStore

COLLECTION = chroma_collection_name_for_kb("older")


class FakeModel:
    """Give every text the same vector, which tells the models apart."""

    dimension = 2

    def __init__(self, model_name: str, vector: list[float]) -> None:
        self.model_name, self.vector = model_name, vector

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.vector for _ in texts]

    embed_query = embed


@pytest.fixture
async def state(tmp_path, monkeypatch):
    """Serve ``new-model`` with a KB that was indexed with ``old-model``."""
    config = Config(local_docs={"allowed_roots": [str(tmp_path)]})
    config.capsule.auto_build_on_ingest = False
    sessions = SessionStore(tmp_path / "sessions.db")
    await sessions.init_db()
    kb = KnowledgeBase(name="older", collection_name=COLLECTION, embedding_model="old-model")
    await sessions.save_kb_metadata(kb)
    served, own = FakeModel("new-model", [0.0, 1.0]), FakeModel("old-model", [1.0, 0.0])
    monkeypatch.setattr(kb_compat, "_load_provider", lambda name: {"old-model": own}[name])
    state = server.MCPState()
    state.initialized, state.config, state.session_store = True, config, sessions
    state.embedding_provider, state.pdf_parser = served, None
    state.vector_store = ChromaVectorStore(str(tmp_path / "chroma"), served)
    await state.vector_store.create_collection(COLLECTION)
    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.chdir(tmp_path)
    return state


def _vectors(state) -> set[tuple[float, ...]]:
    stored = state.vector_store.client.get_collection(COLLECTION).get(include=["embeddings"])
    return {tuple(float(x) for x in vector) for vector in stored["embeddings"]}


async def _paper(doi: str, **_) -> PaperContent:
    return PaperContent(
        success=True, doi=doi, content_type="full_text", content_source="test",
        full_text="Ions of the same molecule are linked. " * 30, metadata={"title": "A paper"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "given"),
    [
        ("ingest_local_documents", {"paths": ["note.md"]}),
        ("add_local_papers_to_kb", {"papers": [{"file": "note.md", "title": "A note"}]}),
        ("add_papers_to_kb", {"papers": [{"title": "A record", "abstract": "Sponges."}]}),
        ("add_dois_to_kb", {"dois": ["10.1234/a"]}),
        ("ingest_urls_to_kb", {"urls": ["https://arxiv.org/abs/2401.00001"]}),
    ],
)
async def test_what_is_added_has_the_vectors_of_the_kb(state, tmp_path, monkeypatch, tool, given):
    note = tmp_path / "note.md"
    note.write_text("# Protocol\n\nThe centrifugation lasts ten minutes at 4 degrees.\n")
    given = json.loads(json.dumps(given).replace("note.md", str(note)))
    monkeypatch.setattr(download, "retrieve_paper_content", _paper)

    answer = await getattr(server, tool)(kb_name="older", **given)
    answer = json.loads(answer) if isinstance(answer, str) else answer

    assert answer["added_chunks"] > 0, answer
    assert _vectors(state) == {(1.0, 0.0)}


def _opens_a_kb_with_the_model_of_the_server(call: ast.Call) -> bool:
    given = [*call.args, *(k.value for k in call.keywords)]
    name = ast.unparse(call.func)
    if name.endswith("DynamicKnowledgeBase"):
        return any(ast.unparse(a).endswith("state.embedding_provider") for a in given)
    return name.endswith("state.embedding_provider.embed")


def test_no_other_place_opens_a_kb_with_the_model_of_the_server():
    """The web page, Zotero, capsules and the others follow the same rule."""
    root = Path(perspicacite.__file__).parent
    found = [
        f"{path.relative_to(root)}:{node.lineno}"
        for path in root.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and _opens_a_kb_with_the_model_of_the_server(node)
    ]
    assert found == []


@pytest.mark.asyncio
async def test_a_bibtex_file_added_by_the_command_line(tmp_path, monkeypatch):
    """The command opens the stores itself, from the paths of the configuration."""
    from perspicacite.llm import embeddings
    from perspicacite.pipeline import bibtex_kb

    own = FakeModel("old-model", [1.0, 0.0])
    monkeypatch.setattr(kb_compat, "_load_provider", lambda name: own)
    monkeypatch.setattr(
        embeddings, "create_embedding_provider", lambda **_: FakeModel("new-model", [0.0, 1.0])
    )

    async def no_download(papers, **_):
        return {}

    monkeypatch.setattr(bibtex_kb, "enrich_papers_with_pdf", no_download)
    sessions = SessionStore(tmp_path / "sessions.db")
    await sessions.init_db()
    kb = KnowledgeBase(name="older", collection_name=COLLECTION, embedding_model="old-model")
    await sessions.save_kb_metadata(kb)
    store = ChromaVectorStore(str(tmp_path / "chroma"), own)
    await store.create_collection(COLLECTION)
    bib = tmp_path / "one.bib"
    bib.write_text("@article{a, title={Ions}, abstract={Linked ions.}, doi={10.1234/a}}")

    await bibtex_kb.add_bibtex_to_existing_kb(
        Config(), kb_name="older", bib_path=bib,
        session_db=tmp_path / "sessions.db", chroma_dir=tmp_path / "chroma",
    )
    assert _vectors(SimpleNamespace(vector_store=store)) == {(1.0, 0.0)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "given"),
    [
        ("ingest_local_documents", {"paths": ["note.md"]}),
        ("add_papers_to_kb", {"papers": [{"title": "A record", "abstract": "Sponges."}]}),
    ],
)
async def test_a_model_that_does_not_answer_is_named(state, tmp_path, monkeypatch, tool, given):
    """The key of the older service is gone. The error did not say which model it was."""

    async def refuse(texts):
        raise RuntimeError("no key for this service")

    monkeypatch.setattr(kb_compat._load_provider("old-model"), "embed", refuse)
    (tmp_path / "note.md").write_text("Linked ions.")
    given = json.loads(json.dumps(given).replace("note.md", str(tmp_path / "note.md")))

    try:
        answer = str(await getattr(server, tool)(kb_name="older", **given))
    except EmbeddingFailedError as error:
        answer = str(error)

    assert "old-model" in answer, answer
    assert "no key for this service" in answer
    assert _vectors(state) == set()

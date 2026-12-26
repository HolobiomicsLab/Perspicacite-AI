"""What a BibTeX file says reaches the knowledge base, and what does not is named."""

from pathlib import Path
from typing import Any

import pytest

from perspicacite.config.schema import Config
from perspicacite.pipeline import bibtex_kb
from perspicacite.pipeline.bibtex_kb import doi_of_entry, read_bibtex_papers, read_entries
from perspicacite.pipeline.download.base import PaperContent
from perspicacite.pipeline.export_kb import export_kb
from perspicacite.retrieval.chroma_store import ChromaVectorStore

FILE = r"""
@string{jnp = {Journal of Natural Products}}
@article{full, title = {A {GNPS} paper}, author = {Nothias, Louis-F{\'e}lix and Petras, Daniel},
  journal = {Nature Methods}, year = {2020}, doi = {http://dx.doi.org/10.1/full}}
@article{closed, title = {R\&D of closed papers}, author = {Nothias, Louis-F{\'e}lix},
  journal = jnp, year = 2020, doi = {10.1/closed}}
@article{undefined, title = {An undefined name}, journal = JACS, year = {2001}, doi = {10.1/nothing}}
@online{page, title = {A page}, url = {https://example.org}, abstract = {It has an abstract.}}
@article{comma, title = {A comma is missing} year = {2020}}
@article{keyonly title = {No comma after the key}, year = {2020}}
@article{nodoi, title = {No {DOI} here}, author = {Doe, Jane}}
@misc{untitled, author = {Doe, Jane}}
"""


def test_every_type_is_read_and_an_undefined_name_stays_text() -> None:
    papers, left_out = read_bibtex_papers(FILE)
    assert [(p.title, p.journal, p.year, p.doi) for p in papers] == [
        ("A GNPS paper", "Nature Methods", 2020, "10.1/full"),
        ("R&D of closed papers", "Journal of Natural Products", 2020, "10.1/closed"),
        ("An undefined name", "JACS", 2001, "10.1/nothing"),
        ("A page", None, None, None),
        ("No DOI here", None, None, None),
    ]
    assert [(entry["key"], entry["reason"].split(":")[0]) for entry in left_out] == [
        ("comma", "not readable"),
        ("keyonly", "not readable"),
        ("untitled", "missing title"),
    ]


def test_the_id_of_a_paper_without_doi_does_not_depend_on_the_conversion() -> None:
    import hashlib

    written = "No {DOI} here"
    (paper,) = read_bibtex_papers("@misc{a, title = {" + written + "}}")[0]
    assert paper.id == f"generated:{hashlib.md5(written.encode()).hexdigest()[:12]}"


@pytest.mark.parametrize(
    ("fields", "doi"),
    [
        ({"doi": r"10.1002/a\_b"}, "10.1002/a_b"),
        ({"doi": "doi:10.1/X."}, "10.1/X"),
        ({"url": "https://doi.org/10.1021/acs.x"}, "10.1021/acs.x"),
        ({"eprint": "2305.14259", "archiveprefix": "arXiv"}, "10.48550/arXiv.2305.14259"),
        ({"journal": "arXiv preprint arXiv:2305.14259"}, "10.48550/arXiv.2305.14259"),
        ({"url": "http://arxiv.org/abs/cond-mat/0211034v1"}, "10.48550/arXiv.cond-mat/0211034"),
        ({"url": "https://example.org/2305.14259", "eprint": "PMC1234"}, None),
    ],
)
def test_doi_of_an_entry(fields: dict[str, str], doi: str | None) -> None:
    assert doi_of_entry(fields) == doi


async def _found(doi: str, **_: Any) -> PaperContent:
    if doi == "10.1/full":
        return PaperContent(True, doi, "full_text", full_text="networks " * 50, abstract="Nets.")
    if doi == "10.1/closed":
        return PaperContent(True, doi, "abstract", abstract="Only the abstract is open.")
    return PaperContent(False, doi, "none")


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    class Embedder:
        model_name = "test"
        dimension = 2

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr(bibtex_kb, "retrieve_paper_content", _found)
    monkeypatch.setattr(
        "perspicacite.llm.embeddings.create_embedding_provider", lambda **_: Embedder()
    )
    config = Config()
    config.database.path, config.database.chroma_path = tmp_path / "r.db", tmp_path / "chroma"
    config.pdf_download.cache_dir = tmp_path / "pdf"
    config.capsule.root = tmp_path / "capsules"
    return config


async def test_import_keeps_abstracts_and_names_what_is_left_out(
    config: Config, tmp_path: Path
) -> None:
    (tmp_path / "file.bib").write_text(FILE)
    report = await bibtex_kb.create_kb_from_bibtex(
        config,
        kb_name="kb",
        bib_path=tmp_path / "file.bib",
        description=None,
        session_db=config.database.path,
        chroma_dir=config.database.chroma_path,
    )
    store = ChromaVectorStore(str(config.database.chroma_path), embedding_provider=None)
    rows = await store.list_paper_metadata(report["collection_name"])
    assert {(row["title"], row["authors"], row["journal"]) for row in rows} == {
        ("A GNPS paper", "Louis-Félix Nothias, Daniel Petras", "Nature Methods"),
        ("R&D of closed papers", "Louis-Félix Nothias", "Journal of Natural Products"),
        ("A page", None, None),
    }
    assert report["papers"] == 3
    assert [entry["title"] or entry["key"] for entry in report["left_out"]] == [
        "comma",
        "keyonly",
        "untitled",
        "An undefined name",
        "No DOI here",
    ]

    from perspicacite.memory.session_store import SessionStore

    class App:
        session_store = SessionStore(config.database.path)
        vector_store = store

    App.config = config
    files = config.capsule.root / "10.1__full" / "supplementary" / "files"
    files.mkdir(parents=True)
    (files / "table.csv").write_text("a,b")
    done = await export_kb(
        app_state=App,
        kb_name="kb",
        out_dir=tmp_path / "out",
        with_supplementary=True,
        formats=["bibtex", "ris"],
    )
    assert done.supplementary_copied == 1
    again, unread = read_entries((tmp_path / "out" / "kb.bib").read_text())
    assert unread == [] and {entry["ID"] for entry in again} >= {"Nothias2020", "Nothias2020_2"}
    assert {
        paper.title for paper in read_bibtex_papers((tmp_path / "out" / "kb.bib").read_text())[0]
    } == {row["title"] for row in rows}
    ris = (tmp_path / "out" / "kb.ris").read_text().splitlines()
    assert "AU  - Nothias, Louis-Félix" in ris and "AU  - Petras, Daniel" in ris

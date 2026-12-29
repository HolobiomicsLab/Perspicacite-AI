"""Import BibTeX files into a persisted Chroma knowledge base."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from bibtexparser.bibdatabase import UndefinedString
from bibtexparser.bparser import BibTexParser

from perspicacite.config.credentials import download_kwargs
from perspicacite.llm.client import AsyncLLMClient
from perspicacite.logging import get_logger
from perspicacite.models.kb import ChunkConfig, KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.models.papers import Author, Paper
from perspicacite.pipeline.doi_backfill import backfill_missing_dois
from perspicacite.pipeline.download import retrieve_paper_content
from perspicacite.pipeline.download.article_xml import incomplete_texts
from perspicacite.pipeline.parsers.pdf import PDFParser
from perspicacite.rag.dynamic_kb import open_for_adding
from perspicacite.rag.kb_compat import provider_for_kb

if TYPE_CHECKING:
    from perspicacite.pipeline.download.base import PaperContent

logger = get_logger("perspicacite.pipeline.bibtex_kb")


def sanitize_kb_display_name(name: str) -> str:
    """Match KnowledgeBase name pattern ^[a-zA-Z0-9_-]+$."""
    s = name.strip().replace(" ", "_")
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        raise ValueError("Knowledge base name is empty after sanitization")
    return s


def normalize_bibtex_doi(doi: str | None) -> str | None:
    """Return a bare DOI from the ``doi`` field of an entry, which may hold an address or LaTeX."""
    bare = re.sub(r"[{}\\\s]", "", doi or "")
    bare = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)+", "", bare, flags=re.IGNORECASE)
    return bare.rstrip(".,;") or None


_ARXIV_NUMBER = r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})"


def doi_of_entry(entry: dict[str, Any]) -> str | None:
    """Return the DOI of an entry: its own, that of its address, or that of its arXiv number."""
    if doi := normalize_bibtex_doi(entry.get("doi")):
        return doi
    fields = ("url", "howpublished", "note", "journal")
    places = " ".join(str(entry.get(field) or "") for field in fields)
    if address := re.search(r"doi\.org/(10\.\d{4,9}/[^\s{}]+)", places):
        return normalize_bibtex_doi(address[1].rstrip(")"))
    eprint = str(entry.get("eprint") or "").strip()
    number = re.match(rf"(?:arxiv:)?{_ARXIV_NUMBER}", eprint, re.IGNORECASE) or re.search(
        rf"arxiv(?:\.org/(?:abs|pdf)/|:\s*){_ARXIV_NUMBER}", places, re.IGNORECASE
    )
    return f"10.48550/arXiv.{number[1]}" if number else None


def bibtexparser_entry_to_paper_dict(entry: dict[str, Any]) -> dict[str, Any]:
    """Map a bibtexparser entry to the flat dict expected by Paper.from_bibtex."""
    flat: dict[str, Any] = {}
    for k, v in entry.items():
        if k in ("ID", "ENTRYTYPE"):
            continue
        if v is None:
            continue
        flat[k.lower()] = v if isinstance(v, str) else str(v)

    if entry.get("ENTRYTYPE"):
        flat["entry_type"] = str(entry["ENTRYTYPE"]).lower()
    if "date" in flat and "year" not in flat:
        flat["year"] = flat["date"]
    if doi := doi_of_entry(flat):
        flat["doi"] = doi
    return flat


def read_entries(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the entries of a BibTeX text, of every type, and those that cannot be read.

    bibtexparser says nothing of an entry that lacks a comma or a brace, and stops at a name
    (``journal = JCIM``) that no ``@string`` defines. The first are reported, the second is text.
    """
    names: dict[str, str] = {}
    while True:
        parser = BibTexParser(ignore_nonstandard_types=False)
        parser.bib_database.strings.update(names)
        try:
            entries = parser.parse(text).entries
            break
        except UndefinedString as undefined:
            name = undefined.args[0]
            written = re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)
            names[name] = written[0] if written else name
    read = {entry["ID"] for entry in entries}
    listed = re.findall(
        r"^[ \t]*@(\w+)\s*[{(]\s*([^\s,{}()=]+)\s*(?:,|\s\w+\s*=)", text, re.MULTILINE
    )
    unread = [
        {"key": key, "title": None, "reason": "not readable: a comma, quote or brace is missing"}
        for kind, key in listed
        if key not in read and kind.lower() not in ("comment", "string", "preamble")
    ]
    return entries, unread


def read_bibtex_papers(text: str) -> tuple[list[Paper], list[dict[str, Any]]]:
    """Return the papers of a BibTeX text (metadata only), and the entries that give none.

    An entry that gives no paper is reported as ``{"key", "title", "reason"}``.
    """
    entries, left_out = read_entries(text)
    papers: list[Paper] = []
    for entry in entries:
        flat = bibtexparser_entry_to_paper_dict(entry)
        try:
            paper = Paper.from_bibtex(flat)
            reason = None if paper.title else "missing title"
        except Exception as ex:
            reason = f"parse error: {ex}"
        if reason:
            logger.warning("bibtex_skip_entry", entry_key=entry.get("ID"), error=reason)
            left_out.append(
                {"key": entry.get("ID"), "title": flat.get("title") or None, "reason": reason}
            )
            continue
        papers.append(paper)
    return papers, left_out


def take_content(paper: Paper, found: PaperContent) -> bool:
    """Put into a paper what its retrieval found. Return whether its text is part of it."""
    if not found.success:
        return False
    about = found.metadata or {}
    paper.title = paper.title or about.get("title") or ""
    paper.authors = paper.authors or [Author(name=name) for name in about.get("authors") or []]
    paper.abstract = paper.abstract or found.abstract
    paper.content_type = found.content_type
    paper.full_text = found.full_text or paper.full_text
    return bool(found.full_text)


async def _missing_dois(papers: list[Paper], *, look: bool) -> tuple[list[Paper], dict[str, str]]:
    """Give a DOI to the papers that have none, from their title. Return also title → DOI found."""
    if not look:
        return papers, {}
    complete, _ = await backfill_missing_dois(papers, budget=len(papers))
    found = {
        new.title: new.doi for old, new in zip(papers, complete, strict=True) if new.doi != old.doi
    }
    return complete, found


def without_content(papers: list[Paper]) -> list[dict[str, Any]]:
    """Report the papers that a knowledge base cannot hold: no text and no abstract was found."""
    return [
        {
            "key": paper.doi or paper.id,
            "title": paper.title,
            "reason": "no text and no abstract found"
            + ("" if paper.doi else ": the entry has no DOI"),
        }
        for paper in papers
        if not (paper.full_text or paper.abstract)
    ]


def _parse_local_file_field(file_value: str | None) -> Path | None:
    """Extract a local file path from a BibTeX ``file`` field.

    Handles Zotero format: ``{Description:/path/to/file.pdf:application/pdf}``
    Handles Mendeley format: ``{:C\\:\\Users\\...\\file.pdf:pdf}``
    Handles plain path: ``/path/to/file.pdf``
    """
    if not file_value:
        return None
    v = file_value.strip().strip("{}")
    # Zotero/Mendeley: colon-separated segments, path is middle one
    if ":" in v:
        parts = v.split(":")
        for part in parts:
            p = Path(part.strip())
            if p.suffix.lower() == ".pdf" and p.exists():
                return p
    # Plain path
    p = Path(v)
    if p.suffix.lower() == ".pdf" and p.exists():
        return p
    return None


async def enrich_papers_with_pdf(
    papers: list[Paper],
    *,
    http_client: httpx.AsyncClient,
    pdf_parser: PDFParser,
    unpaywall_email: str | None,
    alternative_endpoint: str | None = None,
    wiley_tdm_token: str | None = None,
    elsevier_api_key: str | None = None,
    aaas_api_key: str | None = None,
    rsc_api_key: str | None = None,
    springer_api_key: str | None = None,
    cookies_path: str | None = None,
    cookie_domains: list[str] | None = None,
    browser_pages_per_day: int = 0,
    pdf_cache_dir: str | None = None,
    enable_landing_capture: bool = False,
    abstract_only: bool = False,
) -> dict[str, int]:
    """Download content and set paper.full_text where possible.

    The download keyword args match ``retrieve_paper_content`` and are
    normally the output of ``credentials.download_kwargs(config)``.

    When ``abstract_only=True`` the PDF pipeline is bypassed: each paper
    with a DOI gets only the discovery-tier abstract (no PDF download,
    no structured XML fetch). Stats reflect PDF *attempts*, so the
    expected line in this mode is ``attempted=0`` plus a non-zero
    ``abstract_only_fetched`` count.
    """
    stats = {"attempted": 0, "success": 0, "failed": 0, "skipped_no_doi": 0, "local_pdf": 0}
    if abstract_only:
        stats["abstract_only_fetched"] = 0
        stats["abstract_only_failed"] = 0
        for paper in papers:
            if not paper.doi:
                stats["skipped_no_doi"] += 1
                continue
            try:
                result = await retrieve_paper_content(
                    paper.doi,
                    url=paper.url,
                    http_client=http_client,
                    pdf_parser=None,
                    unpaywall_email=unpaywall_email,
                    abstract_only=True,
                )
                if result.success and result.abstract:
                    if not paper.abstract:
                        paper.abstract = result.abstract
                    stats["abstract_only_fetched"] += 1
                else:
                    stats["abstract_only_failed"] += 1
            except Exception as ex:
                logger.warning("bibtex_abstract_only_failed", doi=paper.doi, error=str(ex))
                stats["abstract_only_failed"] += 1
        return stats
    for paper in papers:
        # Try local PDF first (BibTeX ``file`` field mapped to pdf_url)
        local_path = _parse_local_file_field(paper.pdf_url)
        if local_path:
            try:
                result = await pdf_parser.parse(local_path)
                if result.text:
                    paper.full_text = result.text
                    stats["local_pdf"] += 1
                    continue
            except Exception as ex:
                logger.warning("local_pdf_parse_failed", path=str(local_path), error=str(ex))

        if not paper.doi:
            stats["skipped_no_doi"] += 1
            continue
        stats["attempted"] += 1
        try:
            result = await retrieve_paper_content(
                paper.doi,
                url=paper.url,
                http_client=http_client,
                pdf_parser=pdf_parser,
                alternative_endpoint=alternative_endpoint,
                unpaywall_email=unpaywall_email,
                wiley_tdm_token=wiley_tdm_token,
                elsevier_api_key=elsevier_api_key,
                aaas_api_key=aaas_api_key,
                rsc_api_key=rsc_api_key,
                springer_api_key=springer_api_key,
                cookies_path=cookies_path,
                cookie_domains=cookie_domains,
                browser_pages_per_day=browser_pages_per_day,
                pdf_cache_dir=pdf_cache_dir,
                enable_landing_capture=enable_landing_capture,
            )
            stats["success" if take_content(paper, result) else "failed"] += 1
        except Exception as ex:
            logger.warning("bibtex_pdf_failed", doi=paper.doi, error=str(ex))
            stats["failed"] += 1
    return stats


async def create_kb_from_bibtex(
    config: Any,
    *,
    kb_name: str,
    bib_path: Path,
    description: str | None,
    session_db: Path,
    chroma_dir: Path,
    resolve_missing_dois: bool = False,
) -> dict[str, Any]:
    """
    Create a new KB, parse BibTeX, download PDFs, chunk+embed into Chroma, save metadata.

    Raises FileExistsError if a KB with the same sanitized name already exists.
    """
    from perspicacite.config.schema import Config
    from perspicacite.llm.embeddings import create_embedding_provider
    from perspicacite.memory.session_store import SessionStore
    from perspicacite.retrieval.chroma_store import ChromaVectorStore

    if not isinstance(config, Config):
        raise TypeError("config must be a Config instance")

    safe_name = sanitize_kb_display_name(kb_name)
    collection_name = chroma_collection_name_for_kb(safe_name)

    session_store = SessionStore(session_db)
    await session_store.init_db()

    if await session_store.get_kb_metadata(safe_name):
        raise FileExistsError(
            f"Knowledge base '{safe_name}' already exists. Add to it with 'perspicacite "
            "add-to-kb', or remove it with 'perspicacite delete-kb'."
        )

    papers, left_out = read_bibtex_papers(bib_path.read_text(encoding="utf-8", errors="replace"))
    if not papers:
        raise ValueError(f"No entry with a title in {bib_path}.")
    papers, dois_found = await _missing_dois(papers, look=resolve_missing_dois)

    # Without a local fallback: its shorter vectors would fill the new KB if the service failed.
    embedding_provider = create_embedding_provider(
        model=config.knowledge_base.embedding_model, use_local_fallback=False
    )
    chroma_dir.mkdir(parents=True, exist_ok=True)
    session_db.parent.mkdir(parents=True, exist_ok=True)

    vector_store = ChromaVectorStore(
        persist_dir=str(chroma_dir.expanduser().resolve()),
        embedding_provider=embedding_provider,
    )

    await vector_store.create_collection(collection_name)

    kb = KnowledgeBase(
        name=safe_name,
        description=description or f"Imported from {bib_path.name}",
        collection_name=collection_name,
        embedding_model=embedding_provider.model_name,
        chunk_config=ChunkConfig(
            chunk_size=config.knowledge_base.chunk_size,
            chunk_overlap=config.knowledge_base.chunk_overlap,
        ),
    )
    await session_store.save_kb_metadata(kb)

    # BibTeX ingest has always used the PDF cache, without landing capture.
    pdf_kwargs = download_kwargs(
        config, include_pdf_cache=True, include_publisher_pages=True
    )
    pdf_parser = PDFParser()
    from perspicacite.pipeline.download.cookies import build_authenticated_client
    async with build_authenticated_client(cookies_path=pdf_kwargs["cookies_path"]) as http_client:
        pdf_stats = await enrich_papers_with_pdf(
            papers,
            http_client=http_client,
            pdf_parser=pdf_parser,
            **pdf_kwargs,
            abstract_only=(config.knowledge_base.ingest_mode == "abstract_only"),
        )

    dkb = open_for_adding(
        vector_store, embedding_provider, collection_name, config, AsyncLLMClient(config.llm)
    )

    try:
        chunks_added = await dkb.add_papers(papers, include_full_text=True)
    except Exception:
        logger.exception("bibtex_kb_embed_failed", collection=collection_name)
        try:
            await vector_store.delete_collection(collection_name)
        except Exception:
            pass
        import aiosqlite

        async with aiosqlite.connect(session_store.db_path) as db:
            await db.execute("DELETE FROM kb_metadata WHERE name = ?", (safe_name,))
            await db.commit()
        raise

    await session_store.save_kb_counts(kb, vector_store)

    logger.info(
        "bibtex_kb_created",
        name=safe_name,
        collection=collection_name,
        papers=kb.paper_count,
        chunks=chunks_added,
        pdf=pdf_stats,
    )

    return {
        "name": safe_name,
        "collection_name": collection_name,
        "papers": kb.paper_count,
        "dois_found": dois_found,
        "left_out": [*left_out, *without_content(papers)],
        "incomplete_texts": incomplete_texts(papers),
        "chunks_added": chunks_added,
        "pdf_stats": pdf_stats,
        "bib_path": str(bib_path),
    }


async def add_bibtex_to_existing_kb(
    config: Any,
    *,
    kb_name: str,
    bib_path: Path,
    session_db: Path,
    chroma_dir: Path,
    resolve_missing_dois: bool = False,
) -> dict[str, Any]:
    """Add papers from a BibTeX file to an existing knowledge base.

    Raises FileNotFoundError if the KB doesn't exist.
    """
    from perspicacite.config.schema import Config
    from perspicacite.llm.embeddings import create_embedding_provider
    from perspicacite.memory.session_store import SessionStore
    from perspicacite.retrieval.chroma_store import ChromaVectorStore

    if not isinstance(config, Config):
        raise TypeError("config must be a Config instance")

    safe_name = sanitize_kb_display_name(kb_name)

    session_store = SessionStore(session_db)
    await session_store.init_db()

    kb = await session_store.get_kb_metadata(safe_name)
    if not kb:
        raise FileNotFoundError(f"Knowledge base '{kb_name}' not found. Create it first with 'perspicacite create-kb'.")

    collection_name = kb.collection_name

    # Parse bibtex
    papers, left_out = read_bibtex_papers(bib_path.read_text(encoding="utf-8", errors="replace"))
    papers, dois_found = await _missing_dois(papers, look=resolve_missing_dois)

    # Connect to existing KB collection
    served = create_embedding_provider(
        model=config.knowledge_base.embedding_model, use_local_fallback=False
    )
    embedding_provider = provider_for_kb(kb, served, config)
    vector_store = ChromaVectorStore(
        persist_dir=str(chroma_dir),
        embedding_provider=embedding_provider,
    )
    listed = len(papers)
    abstract_only = config.knowledge_base.ingest_mode == "abstract_only"
    # A paper known by its abstract alone is tried again: its text may have become available.
    is_there = vector_store.paper_exists if abstract_only else vector_store.holds_text_of
    papers = [p for p in papers if not await is_there(collection_name, p.id)]
    held_before = (await vector_store.get_collection_stats(collection_name)).get("unique_papers", 0)

    logger.info("add_bibtex_start", kb=safe_name, bib=str(bib_path), entries=len(papers))

    # Download PDFs
    # BibTeX ingest has always used the PDF cache, without landing capture.
    pdf_kwargs = download_kwargs(
        config, include_pdf_cache=True, include_publisher_pages=True
    )
    pdf_parser = PDFParser()
    from perspicacite.pipeline.download.cookies import build_authenticated_client
    async with build_authenticated_client(cookies_path=pdf_kwargs["cookies_path"]) as http_client:
        pdf_stats = await enrich_papers_with_pdf(
            papers,
            http_client=http_client,
            pdf_parser=pdf_parser,
            **pdf_kwargs,
            abstract_only=abstract_only,
        )

    dkb = open_for_adding(
        vector_store, embedding_provider, collection_name, config, AsyncLLMClient(config.llm)
    )

    chunks_added = await dkb.add_papers(papers, include_full_text=True)

    await session_store.save_kb_counts(kb, vector_store)

    logger.info(
        "add_bibtex_done",
        kb=safe_name,
        new_papers=kb.paper_count - held_before,
        new_chunks=chunks_added,
        total_papers=kb.paper_count,
        total_chunks=kb.chunk_count,
    )

    return {
        "name": safe_name,
        "new_papers": kb.paper_count - held_before,
        "skipped": listed - len(papers),
        "dois_found": dois_found,
        "left_out": [*left_out, *without_content(papers)],
        "chunks_added": chunks_added,
        "incomplete_texts": incomplete_texts(papers),
        "pdf_stats": pdf_stats,
        "total_papers": kb.paper_count,
        "total_chunks": kb.chunk_count,
        "bib_path": str(bib_path),
    }

"""Import BibTeX files into a persisted Chroma knowledge base."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import bibtexparser
import httpx

from perspicacite.config.credentials import download_kwargs
from perspicacite.logging import get_logger
from perspicacite.models.kb import ChunkConfig, KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.models.papers import Paper
from perspicacite.pipeline.download import retrieve_paper_content
from perspicacite.pipeline.download.article_xml import incomplete_texts
from perspicacite.pipeline.parsers.pdf import PDFParser
from perspicacite.rag.dynamic_kb import DynamicKnowledgeBase, KnowledgeBaseConfig
from perspicacite.rag.kb_compat import provider_for_kb

logger = get_logger("perspicacite.pipeline.bibtex_kb")

ALLOWED_ENTRY_TYPES = frozenset(
    {
        "article",
        "inproceedings",
        "misc",
        "book",
        "inbook",
        "phdthesis",
        "mastersthesis",
        "techreport",
    }
)


def sanitize_kb_display_name(name: str) -> str:
    """Match KnowledgeBase name pattern ^[a-zA-Z0-9_-]+$."""
    s = name.strip().replace(" ", "_")
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        raise ValueError("Knowledge base name is empty after sanitization")
    return s


def normalize_bibtex_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip().strip("{}")
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/"):
        if d.lower().startswith(prefix.lower()):
            d = d[len(prefix) :].strip()
    if d.lower().startswith("doi:"):
        d = d[4:].strip()
    return d or None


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
    if "journaltitle" in flat and "journal" not in flat:
        flat["journal"] = flat["journaltitle"]
    if "date" in flat and "year" not in flat:
        y = flat["date"][:4]
        if y.isdigit():
            flat["year"] = y
    if doi := flat.get("doi"):
        flat["doi"] = normalize_bibtex_doi(doi)
    return flat


def load_bibtex_entries(path: Path) -> list[dict[str, Any]]:
    """Parse a .bib file and return raw bibtexparser entries."""
    text = path.read_text(encoding="utf-8", errors="replace")
    db = bibtexparser.loads(text)
    return db.entries


def entries_to_papers(entries: list[dict[str, Any]]) -> list[Paper]:
    """Convert parsed BibTeX entries to Paper models (metadata only).

    Backwards-compatible wrapper around :func:`entries_to_papers_with_diagnostics`
    that drops the per-entry skip report. Callers wanting to surface dropped
    entries should use the diagnostic variant instead.
    """
    papers, _ = entries_to_papers_with_diagnostics(entries)
    return papers


def entries_to_papers_with_diagnostics(
    entries: list[dict[str, Any]],
) -> tuple[list[Paper], list[dict[str, Any]]]:
    """Like :func:`entries_to_papers` but also returns the list of dropped
    entries with a per-entry reason. Each dropped entry is reported as
    ``{"key": str | None, "title": str | None, "reason": str}``.
    """
    papers: list[Paper] = []
    dropped: list[dict[str, Any]] = []
    for e in entries:
        et = (e.get("ENTRYTYPE") or "").lower()
        if et not in ALLOWED_ENTRY_TYPES:
            dropped.append({
                "key": e.get("ID"),
                "title": (e.get("title") or "").strip() or None,
                "reason": f"unsupported entry type: {et or 'unknown'}",
            })
            continue
        flat = bibtexparser_entry_to_paper_dict(e)
        title = (flat.get("title") or "").strip()
        if not title:
            logger.warning("bibtex_skip_no_title", entry_key=e.get("ID"))
            dropped.append({
                "key": e.get("ID"),
                "title": None,
                "reason": "missing title",
            })
            continue
        try:
            papers.append(Paper.from_bibtex(flat))
        except Exception as ex:
            logger.warning(
                "bibtex_skip_entry",
                entry_key=e.get("ID"),
                error=str(ex),
            )
            dropped.append({
                "key": e.get("ID"),
                "title": title or None,
                "reason": f"parse error: {ex}",
            })
    return papers, dropped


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
                pdf_cache_dir=pdf_cache_dir,
                enable_landing_capture=enable_landing_capture,
            )
            if result.success and result.full_text:
                paper.full_text = result.full_text
                stats["success"] += 1
                continue
            stats["failed"] += 1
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
            f"Knowledge base '{safe_name}' already exists. Delete it in the UI or DB first."
        )

    entries = load_bibtex_entries(bib_path)
    papers = entries_to_papers(entries)
    if not papers:
        raise ValueError(
            f"No importable entries in {bib_path} (need title + supported @entry types)."
        )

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
    pdf_kwargs = download_kwargs(config, include_pdf_cache=True)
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

    dkb_config = KnowledgeBaseConfig(
        vector_size=embedding_provider.dimension,
        chunk_size=config.knowledge_base.chunk_size,
        chunk_overlap=config.knowledge_base.chunk_overlap,
        chunking_method=config.knowledge_base.chunking_method,
    )
    dkb = DynamicKnowledgeBase(
        vector_store,
        embedding_provider,
        config=dkb_config,
    )
    dkb.collection_name = collection_name
    dkb._initialized = True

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

    kb.paper_count = len(papers)
    kb.chunk_count = chunks_added
    await session_store.save_kb_metadata(kb)

    logger.info(
        "bibtex_kb_created",
        name=safe_name,
        collection=collection_name,
        papers=len(papers),
        chunks=chunks_added,
        pdf=pdf_stats,
    )

    return {
        "name": safe_name,
        "collection_name": collection_name,
        "papers": len(papers),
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
    entries = load_bibtex_entries(bib_path)
    papers = entries_to_papers(entries)
    if not papers:
        return {"name": safe_name, "papers": 0, "chunks_added": 0, "skipped": 0, "pdf_stats": {}}

    logger.info("add_bibtex_start", kb=safe_name, bib=str(bib_path), entries=len(papers))

    # Download PDFs
    # BibTeX ingest has always used the PDF cache, without landing capture.
    pdf_kwargs = download_kwargs(config, include_pdf_cache=True)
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

    # Connect to existing KB collection
    served = create_embedding_provider(
        model=config.knowledge_base.embedding_model, use_local_fallback=False
    )
    embedding_provider = provider_for_kb(kb, served, config)
    vector_store = ChromaVectorStore(
        persist_dir=str(chroma_dir),
        embedding_provider=embedding_provider,
    )

    dkb_config = KnowledgeBaseConfig(
        vector_size=embedding_provider.dimension,
        chunk_size=config.knowledge_base.chunk_size,
        chunk_overlap=config.knowledge_base.chunk_overlap,
        chunking_method=config.knowledge_base.chunking_method,
    )
    dkb = DynamicKnowledgeBase(
        vector_store,
        embedding_provider,
        config=dkb_config,
    )
    dkb.collection_name = collection_name
    dkb._initialized = True

    chunks_added = await dkb.add_papers(papers, include_full_text=True)

    # Update counts incrementally
    kb.paper_count = (kb.paper_count or 0) + len(papers)
    kb.chunk_count = (kb.chunk_count or 0) + chunks_added
    await session_store.save_kb_metadata(kb)

    logger.info(
        "add_bibtex_done",
        kb=safe_name,
        new_papers=len(papers),
        new_chunks=chunks_added,
        total_papers=kb.paper_count,
        total_chunks=kb.chunk_count,
    )

    return {
        "name": safe_name,
        "new_papers": len(papers),
        "chunks_added": chunks_added,
        "incomplete_texts": incomplete_texts(papers),
        "pdf_stats": pdf_stats,
        "total_papers": kb.paper_count,
        "total_chunks": kb.chunk_count,
        "bib_path": str(bib_path),
    }

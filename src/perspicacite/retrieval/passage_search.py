"""Passage-level semantic retrieval.

Unscoped search uses the supplied KB retriever. Scoped search verifies DOI
and artifact metadata on individual chunks before ranking or synthesis.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import urlsplit

from perspicacite.doi import normalize_source_doi

if TYPE_CHECKING:
    from perspicacite.llm.embeddings import EmbeddingProvider
    from perspicacite.models.documents import DocumentChunk
    from perspicacite.retrieval.chroma_store import ChromaVectorStore

MAX_TEXT_CHARS = 4000
MAX_K = 50

_SUPPLEMENTARY_LABEL = re.compile(
    r"^(?:si$|supplement(?:al|ary)?|supporting[ _-]+(?:information|data|materials?))"
    r"(?:$|[\s:_(-])",
    re.IGNORECASE,
)
_SUPPLEMENTARY_TYPES = frozenset(
    {
        "si",
        "supplement",
        "supplementary",
        "supplementary_information",
        "supplementary_material",
        "supplementary_materials",
        "supporting_information",
    }
)
_NON_EVIDENCE_TYPES = frozenset({"abstract", "abstract_only", "metadata", "metadata_only", "none"})
_PMC_APPEND_MARKER = re.compile(r"supplementary\s+information\s+\(pmc-oa\)", re.IGNORECASE)
_SUPPLEMENTARY_AVAILABILITY = re.compile(
    r"^(?:the\s+)?(?:supporting information|supplementary (?:information|data|materials?))"
    r"\s+(?:is|are)\s+(?:freely\s+)?available\b",
    re.IGNORECASE,
)


class _AsyncRetriever(Protocol):
    async def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class PassageSource:
    doi: str | None
    title: str | None
    authors: list[str] | None
    year: int | None
    bibkey: str | None
    source_url: str | None
    license_id: str | None
    section: str | None = None
    content_type: str | None = None


@dataclass(frozen=True)
class PassageMatch:
    chunk_id: str
    chunk_text: str
    score: float
    source: PassageSource
    kb_name: str | None


def _validate_text(text: str) -> None:
    if not text or not text.strip():
        raise ValueError("input text is empty")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            f"input text exceeds {MAX_TEXT_CHARS} chars "
            "(caller must chunk longer inputs)"
        )


def _coerce_metadata(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if hasattr(raw, "__dict__") and not isinstance(raw, dict):
        return dict(raw.__dict__)
    if isinstance(raw, dict):
        return dict(raw)
    return {}


def _to_match(raw: dict[str, Any]) -> PassageMatch:
    meta = _coerce_metadata(raw.get("metadata"))
    paper_id = raw.get("paper_id") or meta.get("paper_id") or meta.get("doi") or ""
    kb = raw.get("kb_name") or meta.get("kb_name")
    text_hash = hashlib.blake2b(
        (raw.get("text") or "").encode("utf-8"), digest_size=8
    ).hexdigest()
    chunk_id = raw.get("chunk_id") or f"{kb}:{paper_id}:{text_hash}"
    source = PassageSource(
        doi=meta.get("doi"),
        title=meta.get("title"),
        authors=meta.get("authors"),
        year=meta.get("year"),
        bibkey=meta.get("bibkey"),
        source_url=meta.get("source_url") or meta.get("url"),
        license_id=meta.get("license_id") or meta.get("license"),
        section=meta.get("section") or meta.get("source_section"),
        content_type=meta.get("content_type"),
    )
    return PassageMatch(
        chunk_id=str(chunk_id),
        chunk_text=str(raw.get("text", "")),
        score=float(raw.get("score") or 0.0),
        source=source,
        kb_name=kb,
    )


async def search_passages(
    retriever: _AsyncRetriever,
    *,
    text: str,
    k: int = 5,
    min_score: float | None = None,
) -> list[PassageMatch]:
    """Run a passage-level search against an already-constructed retriever.

    The retriever knows which KB(s) to query and how. This function only
    handles input validation, k-clamping, response normalisation, and the
    optional min_score filter.

    Note: when ``min_score`` is supplied, the returned list may contain
    fewer than ``k`` entries (or be empty) because the filter is applied
    after retrieval.
    """
    _validate_text(text)
    capped_k = min(max(k, 1), MAX_K)
    raw_results = await retriever.search(text, top_k=capped_k)
    matches = [_to_match(r) for r in raw_results]
    if min_score is not None:
        matches = [m for m in matches if m.score >= min_score]
    return matches


def _matches_doi(stored_doi: str | None, paper_id: str, expected_doi: str) -> bool:
    id_doi = normalize_source_doi(paper_id)
    if stored_doi:
        return normalize_source_doi(stored_doi) == expected_doi and id_doi in {
            None,
            expected_doi,
        }
    return id_doi == expected_doi


def _has_supplementary_locator(chunk: DocumentChunk, doi: str) -> bool:
    metadata = chunk.metadata
    if metadata.source_file_path and metadata.source_file_path.strip():
        return True
    if not metadata.url or normalize_source_doi(metadata.url) == doi:
        return False
    try:
        url = urlsplit(metadata.url)
    except ValueError:
        return False
    return url.scheme in {"http", "https"} and bool(url.netloc) and url.path not in {"", "/"}


def _matches_artifact(
    chunk: DocumentChunk,
    tier: Literal["paper", "si", "passages"],
    doi: str,
    ambiguous_artifact: bool,
) -> bool:
    metadata = chunk.metadata
    text = chunk.text.strip()
    if not text or metadata.is_external or metadata.parent_paper_id:
        return False

    sections = [metadata.section, metadata.source_section, *(metadata.heading_path or [])]
    labels = [label.lstrip("# ").strip().casefold() for label in sections if label]
    content_type = (metadata.content_type or "").casefold().replace("-", "_").replace(" ", "_")
    if (
        content_type in _NON_EVIDENCE_TYPES
        or any(label in _NON_EVIDENCE_TYPES for label in labels)
        or (metadata.abstract and " ".join(text.split()) in " ".join(metadata.abstract.split()))
    ):
        return False

    typed_supplementary = content_type in _SUPPLEMENTARY_TYPES
    if tier == "si":
        return (
            typed_supplementary
            and _has_supplementary_locator(chunk, doi)
            and not _SUPPLEMENTARY_AVAILABILITY.match(text)
        )

    # DOI-filtered search may surface untyped candidates. Grounding requires
    # positive evidence of article content before invoking a model.
    if tier == "paper":
        article = content_type in {"structured", "full_text", "article", "article_body"}
        section = any(
            re.fullmatch(
                r"(?:introduction|background|(?:materials and )?methods|results"
                r"|discussion|conclusions?|results and discussion)",
                label,
            )
            for label in labels
        )
        if not (article or (not content_type and section)):
            return False

    # Older PMC-OA ingests appended supplements before token chunking. If
    # their append marker survives, unlabelled chunks lack artifact provenance.
    return (
        not typed_supplementary
        and not any(_SUPPLEMENTARY_LABEL.match(label) for label in labels)
        and not _PMC_APPEND_MARKER.search(text)
        and (not ambiguous_artifact or any(label not in {"full", "_full"} for label in labels))
    )


async def search_scoped_passages(
    vector_store: ChromaVectorStore,
    embedding_service: EmbeddingProvider,
    collections: list[tuple[str, str]],
    *,
    text: str,
    doi: str,
    k: int,
    tier: Literal["paper", "si", "passages"] = "passages",
) -> list[PassageMatch]:
    """Rank verified passages from the exact DOI and artifact in named KBs."""
    _validate_text(text)
    capped_k = min(max(k, 1), MAX_K)
    query_embedding = None
    matches: list[PassageMatch] = []
    for kb_name, collection in dict.fromkeys(collections):
        rows = await vector_store.list_paper_metadata(collection)
        paper_ids = [
            row["paper_id"]
            for row in rows
            if row.get("paper_id") and _matches_doi(row.get("doi"), row["paper_id"], doi)
        ]
        if not paper_ids:
            continue
        chunks = await vector_store.get_chunks_by_paper_ids(collection, paper_ids)
        ambiguous_papers = {
            chunk.metadata.paper_id
            for chunk in chunks
            if _PMC_APPEND_MARKER.search(chunk.text)
        }
        eligible = {
            chunk.id: chunk
            for chunk in chunks
            if _matches_doi(chunk.metadata.doi, chunk.metadata.paper_id, doi)
            and _matches_artifact(chunk, tier, doi, chunk.metadata.paper_id in ambiguous_papers)
        }
        if not eligible:
            continue
        if query_embedding is None:
            query_embedding = (await embedding_service.embed_query([text]))[0]
        ranked = await vector_store.search(
            collection,
            query_embedding,
            top_k=min(capped_k, len(chunks)) if len(eligible) == len(chunks) else len(chunks),
            paper_ids=paper_ids,
        )
        for result in ranked:
            chunk = eligible.get(result.chunk.id)
            if chunk is None:
                continue
            matches.append(
                _to_match(
                    {
                        "chunk_id": chunk.id,
                        "text": chunk.text,
                        "score": result.score,
                        "kb_name": kb_name,
                        "metadata": chunk.metadata.model_copy(update={"doi": doi}),
                    }
                )
            )
    return sorted(matches, key=lambda match: match.score, reverse=True)[:capped_k]

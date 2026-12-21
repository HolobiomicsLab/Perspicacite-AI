"""Phase 1 — evidence_graded strategy.

Capability: ECO-quality-weighted answer composition. Top of the stack: uses
the full machinery from Phases 4 + 3 + 2.

Pipeline:
1. Retrieve claims by hybrid (vector → extracted claims; plus
   ``neighbors`` expansion from the claim graph).
2. Stratify by ECO tier (data > citation > knowledge > inference > speculation).
3. Compose answer with three sections; each tier annotated with ECO IRI label.
4. Sidecar JSON-LD; per-tier evidence summary.
"""

from __future__ import annotations

import datetime as _dt
import json
import pathlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

from perspicacite.indicium_layer import queries as indicium_queries
from perspicacite.indicium_layer.builder import (
    claim_iri,
    evidence_iri,
    paper_iri,
    passage_iri,
    run_iri,
)
from perspicacite.indicium_layer.queries import (
    ASB_NS,
    IRI_CLAIM,
    IRI_CONTEXT,
    IRI_CREATED,
    IRI_DERIVED_FROM_PASSAGE,
    IRI_EVIDENCE,
    IRI_EVIDENCE_PROP,
    IRI_OBJECT,
    IRI_QUALIFIER,
    IRI_RDF_TYPE,
    IRI_RELATION,
    IRI_SUBJECT,
    IRI_TEXT_CHUNK,
    IRI_WAS_DERIVED_FROM,
    IRI_WAS_GENERATED_BY,
    XSD_NS,
)
from perspicacite.indicium_layer.store import ClaimGraphStore
from perspicacite.logging import get_logger
from perspicacite.models.rag import RAGRequest, SourceReference, StreamEvent
from perspicacite.pipeline.claims import claims_to_graph, extract_claims
from perspicacite.rag.modes.base import BaseRAGMode

logger = get_logger("perspicacite.rag.modes.reasoning.evidence_graded")

# Optional indicium dependencies (graceful degradation if extra not installed)
try:
    from indicium import validate_graph as _validate_graph
    from indicium.adapters.kgmemory import claim_jsonld as _claim_jsonld

    _HAS_INDICIUM_VALIDATE = True
except ImportError:
    _validate_graph = None  # type: ignore[assignment]
    _claim_jsonld = None  # type: ignore[assignment]
    _HAS_INDICIUM_VALIDATE = False

RETRIEVAL_TOP_K = 30

_TIER_ORDER = ["data", "citation", "knowledge", "inference", "speculation"]
_TIER_HEADERS = {
    "data": "## What the data show     [ECO:0000006 data]",
    "citation": "## What the literature claims     [ECO:0000033 citation]",
    "knowledge": "## What is reported     [ECO:0000302 knowledge]",
    "inference": (
        "## What is inferred / speculated     [ECO:0000361 inference, ECO:0000034 speculation]"
    ),
    "speculation": (
        "## What is inferred / speculated     [ECO:0000361 inference, ECO:0000034 speculation]"
    ),
}

_COMPOSE_PROMPT = """You stratify an answer by ECO evidence tier.

Tiers (most to least authoritative): data > citation > knowledge > inference >
speculation. Group bullets by tier.

Return strict JSON:
{{
  "tiers": [
    {{"eco": "data|citation|knowledge|inference|speculation",
      "bullets": [
        {{"text": "<one sentence>", "papers": ["<doi>", ...]}}
      ]}}
  ]
}}

Question: {query}

Claims (each line carries its ECO tier):
{claims}
"""


def _open_store(kb_name: str) -> ClaimGraphStore:
    data_dir = pathlib.Path("data/claim_graphs") / kb_name
    try:
        return ClaimGraphStore(kb_name, data_dir=data_dir, backend="oxigraph")
    except Exception as exc:
        logger.warning("oxigraph_open_failed_fallback_memory", error=str(exc))
        return ClaimGraphStore(kb_name, backend="memory")


def _parse_json(raw: Any, default: dict) -> dict:
    s = (raw if isinstance(raw, str) else str(raw)).strip()
    if s.startswith("```"):
        s = s.split("```", 2)[-1].lstrip("json").strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    try:
        return json.loads(s)
    except Exception:
        return default


def _render_tiers_markdown(tiers: list[dict]) -> str:
    out: list[str] = []
    rendered_headers: set[str] = set()
    by_eco = {t.get("eco"): t for t in tiers}
    for eco in _TIER_ORDER:
        if eco not in by_eco:
            continue
        header = _TIER_HEADERS[eco]
        if header in rendered_headers:
            continue
        rendered_headers.add(header)
        out.append(header)
        bullets = by_eco[eco].get("bullets", []) or []
        if not bullets:
            out.append("- _(none)_")
            continue
        for b in bullets:
            papers = ", ".join(b.get("papers", []) or [])
            out.append(f"- {b.get('text', '')}" + (f" — papers: {papers}" if papers else ""))
    return "\n\n".join(out)


@dataclass(frozen=True)
class _Passage:
    text: str
    kb_name: str
    paper_id: str | None
    doi: str | None
    title: str | None
    year: int | None
    chunk_index: int | None


def _chunk_field(record: Any, name: str) -> Any:
    """Read a field from a retrieval dict or Pydantic model."""
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


def _retrieved_passage(ch: Any, kb_name: str) -> _Passage:
    meta = _chunk_field(ch, "metadata")
    text = _chunk_field(ch, "text")
    source_kb = _chunk_field(ch, "kb_name")
    doi = _chunk_field(meta, "doi")
    paper_id = _chunk_field(meta, "paper_id") or _chunk_field(ch, "paper_id") or doi
    chunk_index = _chunk_field(meta, "chunk_index")
    if chunk_index is None:
        chunk_index = _chunk_field(ch, "chunk_idx")
    return _Passage(
        text=text if isinstance(text, str) else "",
        kb_name=source_kb if isinstance(source_kb, str) and source_kb else kb_name,
        paper_id=paper_id if isinstance(paper_id, str) and paper_id.strip() else None,
        doi=doi if isinstance(doi, str) and doi.strip() else None,
        title=_chunk_field(meta, "title"),
        year=_chunk_field(meta, "year"),
        chunk_index=chunk_index if type(chunk_index) is int and chunk_index >= 0 else None,
    )


def _doi_key(doi: Any) -> str:
    if not isinstance(doi, str):
        return ""
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)\s*", "", doi.strip().casefold())


def _bound_passage(evidence: dict, by_text: dict[str, list[_Passage]]) -> _Passage | None:
    quote = evidence.get("quote")
    if not isinstance(quote, str) or not any(char.isalnum() for char in quote):
        return None

    # Indicium returns the first verified candidate. Check the remaining texts
    # separately so duplicate quotations cannot silently pick one source.
    texts = list(by_text)
    try:
        from indicium import verify_quote

        result = verify_quote(quote, texts, near_threshold=1.0)
        index = result.matched_index
        if result.status != "verified" or index is None or not 0 <= index < len(texts):
            return None
        original = texts.pop(index)
        if not result.quote_exact or result.quote_exact not in original:
            return None
        if texts and verify_quote(quote, texts, near_threshold=1.0).status == "verified":
            return None
    except Exception as exc:
        logger.warning("evidence_graded_quote_verification_failed", error_type=type(exc).__name__)
        return None

    matches = by_text[original]
    identities = {(p.kb_name, p.paper_id, p.chunk_index, _doi_key(p.doi)) for p in matches}
    if len(identities) != 1:
        return None
    passage = matches[0]
    claimed_doi = evidence.get("doi")
    claimed_doi_key = _doi_key(claimed_doi)
    if claimed_doi is not None and (
        not claimed_doi_key or claimed_doi_key != _doi_key(passage.doi)
    ):
        return None
    return passage


async def run_evidence_graded_stream(
    *,
    request: RAGRequest,
    llm: Any,
    vector_store: Any,
    embedding_provider: Any,
    config: Any,
    session_store: Any = None,
) -> AsyncIterator[StreamEvent]:
    # Minimal concrete subclass to access _build_kb_retriever (can be monkeypatched)
    class _MinimalMode(BaseRAGMode):
        async def execute(self, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
            raise NotImplementedError

        async def execute_stream(self, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
            raise NotImplementedError

    kb_name = (request.kb_names[0] if request.kb_names else request.kb_name) or "default"

    yield StreamEvent.status("Reasoning (evidence_graded): hybrid retrieval…")
    mode_obj = _MinimalMode(config)
    dkb = mode_obj._build_kb_retriever(request, vector_store, embedding_provider)
    chunks = await dkb.search(request.query, top_k=RETRIEVAL_TOP_K)

    if not chunks:
        yield StreamEvent.content("No relevant passages found for evidence-graded analysis.")
        yield StreamEvent.done(conversation_id="", tokens_used=0, mode="reasoning", iterations=1)
        return

    # Phase-4 substrate: extract + SHACL + upsert
    yield StreamEvent.status(
        f"Reasoning (evidence_graded): extracting claims from {len(chunks)} passage(s)…"
    )
    passages = [_retrieved_passage(ch, kb_name) for ch in chunks]
    passages_for_extract = [{"chunk_text": p.text, "source": {"doi": p.doi}} for p in passages]
    extracted = await extract_claims(
        llm_client=llm,
        passages=passages_for_extract,
        context=request.query,
        model=getattr(request, "model", None),
    )
    if not extracted:
        yield StreamEvent.content(
            "No structured claims could be extracted from the retrieved passages."
        )
        yield StreamEvent.done(conversation_id="", tokens_used=0, mode="reasoning", iterations=1)
        return

    by_text: dict[str, list[_Passage]] = {}
    for passage in passages:
        by_text.setdefault(passage.text, []).append(passage)

    store = None
    now = _dt.datetime.now(_dt.UTC)
    run = run_iri(kb_name, now.strftime("%Y%m%dT%H%M%SZ"), getattr(request, "model", None))
    valid_claims: list[dict] = []
    for claim in extracted:
        evidence_items = claim.get("evidence")
        if not isinstance(evidence_items, list) or not evidence_items:
            continue
        evidence = evidence_items[0]
        if not isinstance(evidence, dict):
            continue
        passage = _bound_passage(evidence, by_text)
        if passage is None or passage.paper_id is None or passage.chunk_index is None:
            continue
        if _HAS_INDICIUM_VALIDATE and _validate_graph is not None:
            conforms, report = _validate_graph(claims_to_graph([claim]))
            if not conforms:
                logger.warning("evidence_graded_shacl_invalid", preview=str(report)[:160])
                continue
        if store is None:
            store = _open_store(kb_name)
        p_iri = paper_iri(
            passage.kb_name,
            {"doi": passage.doi, "title": passage.title or passage.paper_id, "year": passage.year},
        )
        ps_iri = passage_iri(passage.kb_name, passage.paper_id, passage.chunk_index)
        ev_grade = evidence.get("evidence_type") or "knowledge"
        e_iri = evidence_iri(kb_name, ps_iri, ev_grade)
        c_iri = claim_iri(kb_name, claim)
        store.add(ps_iri, IRI_RDF_TYPE, IRI_TEXT_CHUNK)
        store.add(e_iri, IRI_RDF_TYPE, IRI_EVIDENCE)
        store.add(e_iri, IRI_DERIVED_FROM_PASSAGE, ps_iri)
        store.add(c_iri, IRI_RDF_TYPE, IRI_CLAIM)
        for slot, iri in (
            ("context", IRI_CONTEXT),
            ("subject", IRI_SUBJECT),
            ("qualifier", IRI_QUALIFIER),
            ("relation", IRI_RELATION),
            ("object", IRI_OBJECT),
        ):
            if claim.get(slot):
                store.add(c_iri, iri, ("literal", str(claim[slot]), None))
        store.add(c_iri, IRI_EVIDENCE_PROP, e_iri)
        store.add(c_iri, IRI_WAS_DERIVED_FROM, p_iri)
        store.add(c_iri, IRI_WAS_GENERATED_BY, run)
        store.add(c_iri, IRI_CREATED, ("literal", now.isoformat(), f"{XSD_NS}dateTime"))
        eco_table = indicium_queries._ECO_IRI_BY_TIER
        store.add(
            c_iri,
            f"{ASB_NS}evidenceTypeIri",
            eco_table.get(ev_grade, eco_table["knowledge"]),
        )
        rec = dict(claim)
        rec["_iri"] = c_iri
        rec["_paper_id"] = passage.paper_id
        rec["_paper_doi"] = passage.doi
        rec["_paper_title"] = passage.title
        rec["_paper_year"] = passage.year
        rec["_paper_kb"] = passage.kb_name
        rec["_evidence_grade"] = ev_grade
        rec["id"] = c_iri.rsplit("/", 1)[-1]
        valid_claims.append(rec)

    expanded_iris: set[str] = {c["_iri"] for c in valid_claims}
    if store is None:
        checked_dois = sorted({p.doi for p in passages if p.doi})
        checked = f" from {', '.join(checked_dois)}" if checked_dois else ""
        markdown = f"No extracted claim could be grounded in the retrieved passages{checked}.\n\n"
        markdown += _render_tiers_markdown([{"eco": tier} for tier in _TIER_ORDER])
    else:
        # Hybrid expansion: pull supporting claims + neighbours for each seed.
        try:
            yield StreamEvent.status(
                "Reasoning (evidence_graded): expanding via graph "
                f"({len(valid_claims)} seed claims)…"
            )
            for c in valid_claims:
                for n in indicium_queries.neighbors(store, kb_name, c["_iri"]):
                    if n.get("neighbor"):
                        expanded_iris.add(n["neighbor"])
        except Exception as exc:
            logger.warning("evidence_graded_graph_expand_failed", error=str(exc))
        finally:
            store.close()

        rendered = "\n".join(
            f"[{c['_evidence_grade']}] "
            f"{c.get('subject', '')} {c.get('qualifier', '')} {c.get('object', '')}"
            f" — paper: {c['_paper_doi'] or c['_paper_id']}"
            for c in valid_claims
        )
        try:
            raw = await llm.complete(
                messages=[
                    {
                        "role": "user",
                        "content": _COMPOSE_PROMPT.format(query=request.query, claims=rendered),
                    }
                ],
                stage="reasoning.evidence_graded.compose",
            )
        except Exception as exc:
            logger.warning("evidence_graded_compose_failed", error=str(exc))
            raw = "{}"
        composed = _parse_json(raw, {"tiers": []})
        markdown = _render_tiers_markdown(composed.get("tiers", []))
        if not markdown.strip():
            markdown = (
                "(Evidence-graded composition produced no tiered output. "
                f"Seeded with {len(valid_claims)} claims and "
                f"expanded to {len(expanded_iris)} via the claim graph.)"
            )
    yield StreamEvent.content(markdown)

    if _HAS_INDICIUM_VALIDATE and _claim_jsonld is not None:
        jsonld_entries = [_claim_jsonld(c) for c in valid_claims]
    else:
        jsonld_entries = [{"@type": ["urn:indicium:Claim"], "id": c["id"]} for c in valid_claims]

    yield StreamEvent.status_kind(
        "Reasoning (evidence_graded): JSON-LD sidecar attached.",
        kind="sidecar",
        format="jsonld",
        claims=jsonld_entries,
        tier_summary={
            tier: sum(1 for c in valid_claims if c["_evidence_grade"] == tier)
            for tier in _TIER_ORDER
        },
        expanded_claim_count=len(expanded_iris),
    )

    seen: set[tuple[str, str]] = set()
    for c in valid_claims:
        pid = c["_paper_id"]
        source_key = (c["_paper_kb"], pid)
        if source_key in seen:
            continue
        seen.add(source_key)
        yield StreamEvent.source(
            SourceReference(
                title=c.get("_paper_title") or pid,
                doi=c.get("_paper_doi"),
                year=c.get("_paper_year"),
                relevance_score=0.75,
                kb_name=c["_paper_kb"],
            )
        )

    yield StreamEvent.done(
        conversation_id="",
        tokens_used=0,
        mode="reasoning",
        iterations=1,
    )

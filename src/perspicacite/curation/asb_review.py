"""Private, read-only review of ASB criteria with a separate cited-paper comparison."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import yaml

from perspicacite.asb import assess_revision
from perspicacite.curation.cycle import Article, fingerprint
from perspicacite.curation.runner import _queue
from perspicacite.curation.scriptorium import receive_candidates
from perspicacite.doi import normalize_source_doi
from perspicacite.pipeline.asb.collection_parser import iter_v3_skills

if TYPE_CHECKING:
    from pathlib import Path


def review_criteria(
    collection: Path,
    items: list[tuple[str, int, Article, Article]],
    *,
    kg_python: Path | None = None,
) -> dict:
    """Bind the quotation to the *skill*, not to its cited paper or simulated revision."""
    from indicium import IndiciumDocument

    root = collection.resolve()
    citation = (root / "CITATION.cff").resolve()
    if not citation.is_relative_to(root):
        raise ValueError("Invalid collection citation path")
    meta = yaml.safe_load(citation.read_bytes())
    if not isinstance(meta, dict) or meta.get("license") != "CC-BY-4.0":
        raise ValueError("Expected a CC-BY-4.0 ASB release")
    doi = normalize_source_doi(meta.get("doi"))
    if not doi or not items:
        raise ValueError("Supply the version DOI and at least one check")
    skills = {s.slug: s for s in iter_v3_skills(root, slugs={q[0] for q in items})}
    at = datetime.now(UTC).isoformat()
    tasks = []
    checks = []
    claims = {}
    evidences = []
    sources = {}
    for slug, number, old, new in items:
        s = skills[slug]
        if s.license != "CC-BY-4.0" or s.license_tier != "open":
            raise ValueError("Open ASB content and open evidence are required for export")
        line = next((x for x in s.evaluation_signals if x.line == number), None)
        if not line:
            raise ValueError("Expected a specific evaluation criterion line")
        check = assess_revision(s, line, old, new)
        identity = fingerprint(doi, slug, s.sha256, number, old.doi, old.sha256, new.sha256)
        key = "urn:sha256:" + identity
        if key in claims:
            raise ValueError("Duplicate criterion and revision")
        source = dict(
            identifier="urn:sha256:" + fingerprint(doi, s.source_path, s.sha256),
            doi=doi,
            license_id=s.license,
        )
        sources[source["identifier"]] = source
        context = f"{slug} L{number} | {old.doi} | {old.version} -> {new.version} | {identity}"
        claims[key] = dict(
            id=key,
            context=context,
            subject=slug,
            relation="lists the evaluation criterion",
            object=line.text,
            claim_type="explicit",
            claim_status="draft",
            source_excerpt=f"{context} | {line.text}",
        )
        evidences.append(
            dict(
                for_claim=key,
                of_source=source,
                evidence_type="citation",
                source_type="text",
                quote_exact=line.text,
                quote_location=f"{s.source_path}#L{number}",
            )
        )
        tasks.append(
            dict(
                id="review-" + identity,
                target=key,
                action="review_revision",
                required=True,
                created_at=at,
                importance=1.0,
                access_frequency=0,
            )
        )
        checks.append(dict(check, claim_id=key))
    doc = IndiciumDocument.model_validate(
        dict(sources=list(sources.values()), claims=claims, evidences=evidences)
    )
    envelope = dict(
        producer="perspicacite",
        context="ASB criteria under review",
        document=doc.model_dump(mode="json", exclude_none=True),
        grounding={"status": "candidate"},
    )
    receipt = receive_candidates(envelope)
    if set(receipt["mapping"]) != set(claims) or any(
        c["validation_state"] != "Unverified" for c in receipt["candidates"]
    ):
        raise ValueError("Lost or promoted a criterion")
    return dict(
        schema=1,
        checks=checks,
        envelope=envelope,
        scriptorium=receipt,
        queue=_queue(tasks, at, kg_python) if kg_python else None,
    )

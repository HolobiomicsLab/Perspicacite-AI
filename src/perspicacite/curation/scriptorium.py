"""Receive licensed Indicium candidates in a local Scriptorium ledger."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from perspicacite.doi import normalize_source_doi
from perspicacite.pipeline.extraction import handle_quote_for_license

if TYPE_CHECKING:
    from indicium import Evidence, IndiciumDocument, Source
    from scriptorium.claims.store import Claim

_SourceVersion = tuple[str | None, str | None]


class _CandidateLedger:
    """Scriptorium ClaimStore backed by a fresh collection for each import."""

    backend = "memory"

    def __init__(self) -> None:
        self._claims: list[Claim] = []

    def list_claims(self) -> list[Claim]:
        return self._claims.copy()

    def ledger_form(self, claim: Claim) -> Claim:
        return claim

    def add_claim(self, claim: Claim) -> Claim:
        stored = replace(claim, uri=f"C{len(self._claims) + 1}", validation_state="Unverified")
        self._claims.append(stored)
        return stored

    def set_state(self, key: str, state: str) -> None:
        raise ValueError("the candidate ledger does not accept validation decisions")


def _read_document(envelope: dict[str, Any]) -> IndiciumDocument:
    from indicium import IndiciumDocument
    from scriptorium.claims.handoff import ProducerRun

    if not isinstance(envelope.get("document"), Mapping):
        raise ValueError("an Indicium document is required")
    try:
        return IndiciumDocument.model_validate(ProducerRun.from_envelope(envelope).document)
    except ValidationError:
        raise ValueError("invalid Indicium document") from None


def _registered_sources(sources: list[Source]) -> dict[str, _SourceVersion]:
    versions: dict[str, _SourceVersion] = {}
    for source in sources:
        if not source.identifier.strip():
            raise ValueError("a source version identifier is required")
        license_id = source.license_id.strip().casefold() if source.license_id else None
        version = (normalize_source_doi(source.doi), license_id)
        if versions.setdefault(source.identifier, version) != version:
            raise ValueError(f"ambiguous source version {source.identifier!r}")
    return versions


def _require_licensed_quote(evidence: Evidence, versions: dict[str, _SourceVersion]) -> None:
    claim_id = evidence.for_claim
    quote = evidence.quote_exact
    if not (quote and quote.strip()) or evidence.quote not in (None, quote):
        raise ValueError(f"missing or conflicting exact quote for {claim_id!r}")
    if not (evidence.quote_location or "").strip():
        raise ValueError(f"missing quote locator for {claim_id!r}")

    source = evidence.of_source
    if source is None or source.identifier not in versions:
        raise ValueError(f"unknown source reference for {claim_id!r}")
    doi, license_id = versions[source.identifier]
    if doi is None or doi != normalize_source_doi(source.doi):
        raise ValueError(f"missing or conflicting source DOI for {claim_id!r}")
    if source.license_id is not None and source.license_id.strip().casefold() != license_id:
        raise ValueError(f"conflicting source license for {claim_id!r}")
    if handle_quote_for_license(quote, license_id=license_id) is None:
        raise ValueError(f"source license does not permit the quote for {claim_id!r}")


def _validate_proof(document: IndiciumDocument) -> dict[str, set[str]]:
    versions = _registered_sources(document.sources or [])
    claims = document.claims or {}
    proof: dict[str, set[str]] = {}
    for evidence in document.evidences or []:
        claim_id = evidence.for_claim
        alias = evidence.supports_claim
        if claim_id is None or claim_id not in claims or alias not in (None, claim_id):
            raise ValueError("missing, unknown or conflicting evidence claim reference")
        _require_licensed_quote(evidence, versions)
        proof.setdefault(claim_id, set()).add(_proof_without_claim(evidence))
    for claim_id, claim in claims.items():
        if not claim_id.strip() or claim.id != claim_id:
            raise ValueError(f"claim ID does not match document key {claim_id!r}")
        if not (claim.source_excerpt or "").strip():
            raise ValueError(f"missing claim statement for {claim_id!r}")
        if claim_id not in proof:
            raise ValueError(f"no proof for claim {claim_id!r}")
    return proof


def _proof_without_claim(evidence: Evidence) -> str:
    """Compare proof independently of the producer's claim ID."""
    fields = evidence.model_dump(
        mode="json", exclude_none=True, exclude={"for_claim", "supports_claim"}
    )
    return json.dumps(fields, sort_keys=True)


def _index_candidates(candidates: dict[str, Claim], proof: dict[str, set[str]]) -> dict[str, str]:
    """Index the same assertion identity Scriptorium uses for deduplication."""
    from scriptorium.claims.indicium_bridge import content_hash

    digests: dict[str, str] = {}
    primary: dict[str, str] = {}
    for claim_id, candidate in candidates.items():
        digest = content_hash(candidate)
        first_id = primary.setdefault(digest, claim_id)
        if first_id != claim_id and (
            candidates[first_id] != candidate or proof[first_id] != proof[claim_id]
        ):
            raise ValueError(f"ambiguous ledger match for claims {first_id!r} and {claim_id!r}")
        digests[claim_id] = digest
    return digests


def receive_candidates(envelope: dict[str, Any]) -> dict[str, Any]:
    """Import one canonical envelope and return its local candidate receipt.

    The receipt maps canonical claim IDs to Scriptorium IDs scoped to this import.
    Scriptorium carries the first exact quote per claim. Keep the supplied Indicium
    document for the complete evidence and source lineage.
    """
    from scriptorium.claims.indicium_bridge import content_hash
    from scriptorium.claims.indicium_import import claims_from_document, import_claims

    document = _read_document(envelope)
    proof = _validate_proof(document)
    projection = document.model_dump(
        mode="json", include={"claims", "evidences"}, exclude_none=True
    )
    candidates = dict(zip(document.claims or {}, claims_from_document(projection), strict=True))
    digests = _index_candidates(candidates, proof)
    report = import_claims(candidates.values(), _CandidateLedger())
    local_ids = {content_hash(claim): claim.uri for claim in report.added}
    return {
        "mapping": {claim_id: local_ids[digest] for claim_id, digest in digests.items()},
        "added": len(report.added),
        "skipped": len(report.skipped),
        "candidates": [asdict(claim) for claim in report.added],
    }

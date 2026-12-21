"""Offline contract for receiving Indicium evidence as Scriptorium candidates."""

import json
from copy import deepcopy

import pytest

pytest.importorskip("scriptorium.claims.indicium_import")

from perspicacite.curation.scriptorium import receive_candidates


@pytest.fixture
def envelope():
    source = {
        "identifier": "pmc:example-v1",
        "doi": "10.1000/example",
        "license_id": "CC-BY-4.0",
    }
    return {
        "producer": "perspicacite",
        "context": "Repository mentions",
        "document": {
            "claims": {
                "mention-b": {
                    "id": "mention-b",
                    "context": "Article body",
                    "subject": source["doi"],
                    "relation": "mentions GitHub repository",
                    "object": "example/repo",
                    "source_excerpt": "The article mentions example/repo.",
                    "claim_status": "verified",
                },
            },
            "evidences": [
                {
                    "for_claim": "mention-b",
                    "of_source": deepcopy(source),
                    "evidence_type": "citation",
                    "quote_exact": "https://github.com/example/repo",
                    "quote_location": "body/p[1]",
                },
            ],
            "sources": [source],
        },
    }


def _copy_claim(document, claim_id, **claim_changes):
    document["claims"][claim_id] = (
        document["claims"]["mention-b"] | {"id": claim_id} | claim_changes
    )
    evidence = deepcopy(document["evidences"][0])
    evidence["for_claim"] = claim_id
    document["evidences"].append(evidence)
    return evidence


def test_import_mints_ordered_ids_and_keeps_canonical_evidence(envelope):
    document = envelope["document"]
    first = document["evidences"][0]
    document["evidences"].extend(
        [
            first | {"quote_location": "body/p[2]"},
            first | {"quote_exact": "example/repo"},
        ]
    )
    other = _copy_claim(document, "mention-a", object="example/other")
    other["quote_exact"] = "https://github.com/example/other"
    original = deepcopy(envelope)

    receipt = receive_candidates(envelope)

    assert receipt["mapping"] == {"mention-b": "C1", "mention-a": "C2"}
    assert receipt["added"] == 2
    assert receipt["skipped"] == 0
    assert [row["uri"] for row in receipt["candidates"]] == ["C1", "C2"]
    assert all(row["validation_state"] == "Unverified" for row in receipt["candidates"])
    assert receipt["candidates"][0]["source_excerpt"] == "https://github.com/example/repo"
    assert receipt["candidates"][0]["text"] == "The article mentions example/repo."
    assert json.loads(json.dumps(receipt)) == receipt
    assert envelope == original
    assert receive_candidates(envelope) == receipt


def test_identical_candidates_share_one_local_id(envelope):
    document = envelope["document"]
    document["evidences"].append(deepcopy(document["evidences"][0]))
    _copy_claim(document, "second-id")

    receipt = receive_candidates(envelope)

    assert receipt["mapping"] == {"mention-b": "C1", "second-id": "C1"}
    assert receipt["added"] == 1
    assert receipt["skipped"] == 1
    assert len(receipt["candidates"]) == 1


def test_same_assertion_with_different_proof_is_ambiguous(envelope):
    other = _copy_claim(envelope["document"], "second-id")
    other["quote_location"] = "body/p[2]"

    with pytest.raises(ValueError, match="ambiguous"):
        receive_candidates(envelope)


@pytest.mark.parametrize(
    ("path", "replacement", "error"),
    [
        (("claims", "mention-b", "id"), "wrong-id", "claim ID"),
        (("claims", "mention-b", "source_excerpt"), " ", "statement"),
        (("evidences",), [], "no proof"),
        (("evidences", 0, "for_claim"), "unknown", "claim reference"),
        (("evidences", 0, "supports_claim"), "unknown", "claim reference"),
        (("evidences", 0, "quote_exact"), "", "exact quote"),
        (("evidences", 0, "quote_location"), None, "locator"),
        (("evidences", 0, "quote"), "fabricated alternative", "exact quote"),
        (("evidences", 0, "of_source", "identifier"), "unlisted-source", "source reference"),
        (("evidences", 0, "of_source", "doi"), "10.1000/different", "source DOI"),
        (("evidences", 0, "of_source", "license_id"), "CC0-1.0", "license"),
    ],
)
def test_refuses_unbound_or_incomplete_proof(envelope, path, replacement, error):
    field = envelope["document"]
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = replacement

    with pytest.raises(ValueError, match=error):
        receive_candidates(envelope)


def test_conflicting_registered_source_version_is_ambiguous(envelope):
    sources = envelope["document"]["sources"]
    sources.append(sources[0] | {"doi": "10.1000/other"})

    with pytest.raises(ValueError, match="ambiguous source"):
        receive_candidates(envelope)


def test_license_policy_refuses_unlicensed_quotes(envelope):
    document = envelope["document"]
    document["sources"][0].pop("license_id")
    document["evidences"][0]["of_source"].pop("license_id")

    with pytest.raises(ValueError, match="license"):
        receive_candidates(envelope)


def test_empty_document_creates_empty_ledger():
    assert receive_candidates({"document": {}}) == {
        "mapping": {},
        "added": 0,
        "skipped": 0,
        "candidates": [],
    }


def test_missing_document_is_rejected():
    with pytest.raises(ValueError, match="document"):
        receive_candidates({})

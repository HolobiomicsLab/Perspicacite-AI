"""Evidence-graded reasoning pins graph evidence to the retrieved passage."""

import json

import pytest

from perspicacite.models.documents import ChunkMetadata
from perspicacite.models.rag import RAGMode, RAGRequest

pytest.importorskip("indicium")
pytest.importorskip("rdflib")

from perspicacite.indicium_layer.builder import claim_iri, evidence_iri, passage_iri
from perspicacite.indicium_layer.queries import (
    IRI_DERIVED_FROM_PASSAGE,
    IRI_EVIDENCE_PROP,
    IRI_WAS_DERIVED_FROM,
)
from perspicacite.indicium_layer.store import ClaimGraphStore
from perspicacite.rag.modes.reasoning import evidence_graded


def _chunk(paper_id, chunk_index, text, *, doi=None, kb_name="kb"):
    return {
        "text": text,
        "paper_id": paper_id,
        "metadata": ChunkMetadata(paper_id=paper_id, doi=doi, chunk_index=chunk_index),
        "kb_name": kb_name,
    }


def _claim(subject, *, quote=None, doi=None):
    return {
        "context": "in vitro",
        "subject": subject,
        "qualifier": "inhibits",
        "relation": "binds to",
        "object": "kinase activity",
        "quote": quote,
        "source_doi": doi,
        "evidence_type": "data",
        "source_type": "text",
    }


@pytest.fixture
def run_reasoning(monkeypatch, config):
    store = ClaimGraphStore("kb", backend="memory")
    close = store.close
    monkeypatch.setattr(store, "close", lambda: None)
    monkeypatch.setattr(evidence_graded, "_open_store", lambda kb_name: store)

    async def run(chunks, claims):
        class FakeRetriever:
            async def search(self, query, top_k):
                return chunks

        class FakeLLM:
            compose_calls = 0

            async def complete(self, *, messages, stage=None, **kwargs):
                if stage is None:
                    return json.dumps({"claims": claims})
                self.compose_calls += 1
                return '{"tiers": []}'

        monkeypatch.setattr(
            evidence_graded.BaseRAGMode,
            "_build_kb_retriever",
            lambda *args: FakeRetriever(),
        )
        llm = FakeLLM()
        request = RAGRequest(
            query="Which compounds inhibit activity?",
            mode=RAGMode.REASONING,
            reasoning_strategy="evidence_graded",
            kb_names=["kb", "second-kb"],
        )
        events = [
            event
            async for event in evidence_graded.run_evidence_graded_stream(
                request=request,
                llm=llm,
                vector_store=None,
                embedding_provider=None,
                config=config,
            )
        ]
        return store, events, llm.compose_calls

    yield run
    close()


def _evidence_edges(store):
    return store.select(
        f"SELECT ?claim ?paper ?evidence ?passage WHERE {{ "
        f"?claim <{IRI_EVIDENCE_PROP}> ?evidence ; <{IRI_WAS_DERIVED_FROM}> ?paper . "
        f"OPTIONAL {{ ?evidence <{IRI_DERIVED_FROM_PASSAGE}> ?passage . }} "
        f"}} ORDER BY ?claim"
    )


async def test_reordered_claims_and_two_claims_from_one_original_passage(run_reasoning):
    first = "10.1234/first"
    second = "10.1234/second"
    chunks = [
        _chunk("paper-a", 7, "The compound A suppresses kinase activity.", doi=first),
        _chunk(
            "paper-b",
            42,
            "The compound B suppresses\nkinase activity. The compound C inhibits the kinase.",
            doi=second,
            kb_name="second-kb",
        ),
    ]
    claims = [
        _claim(
            "B",
            quote="compound B suppresses kinase activity",
            doi="HTTPS://DOI.ORG/10.1234/SECOND",
        ),
        _claim("C", quote="compound C inhibits the kinase"),
        _claim("A", quote="compound A suppresses kinase activity", doi=first),
    ]
    store, events, compose_calls = await run_reasoning(chunks, claims)

    second_passage = passage_iri("second-kb", "paper-b", 42)
    first_passage = passage_iri("kb", "paper-a", 7)
    expected = [
        {
            "claim": claim_iri("kb", claim),
            "paper": f"doi:{doi}",
            "evidence": evidence_iri("kb", passage, "data"),
            "passage": passage,
        }
        for claim, doi, passage in zip(
            claims,
            [second, second, first],
            [second_passage, second_passage, first_passage],
            strict=True,
        )
    ]
    assert _evidence_edges(store) == sorted(expected, key=lambda row: row["claim"])
    sources = [json.loads(event.data) for event in events if event.event == "source"]
    assert [(source["doi"], source["kb_name"]) for source in sources] == [
        (second, "second-kb"),
        (first, "kb"),
    ]
    assert compose_calls == 1


async def test_duplicate_retrieval_of_same_passage_can_still_ground_a_claim(run_reasoning):
    doi = "10.1234/first"
    quote = "compound A suppresses kinase activity"
    duplicate = _chunk("paper-a", 7, f"The {quote}.", doi=doi)
    claim = _claim("A", quote=quote, doi=doi)
    store, _, _ = await run_reasoning([duplicate, duplicate.copy()], [claim])

    passage = passage_iri("kb", "paper-a", 7)
    assert _evidence_edges(store) == [
        {
            "claim": claim_iri("kb", claim),
            "paper": f"doi:{doi}",
            "evidence": evidence_iri("kb", passage, "data"),
            "passage": passage,
        }
    ]


@pytest.mark.parametrize(
    "failure", ["ambiguous", "missing", "invalid", "invented", "conflict", "near_match"]
)
async def test_unbound_claim_creates_no_graph_assertions(run_reasoning, failure):
    doi = "10.1234/first"
    another_doi = "10.1234/second"
    quote = "compound A suppresses the enzyme under standard assay conditions"
    chunks = [_chunk("paper-a", 7, f"The {quote}.", doi=doi)]
    if failure == "ambiguous":
        chunks.append(_chunk("paper-b", 3, f"The {quote}.", doi=another_doi))
    reported_quote = {
        "missing": None,
        "invalid": [quote],
        "invented": f"{quote} unless the buffer is acidic",
        "near_match": f"{quote} only",
    }.get(failure, quote)
    claim = _claim("A", quote=reported_quote, doi=another_doi if failure == "conflict" else doi)

    store, events, compose_calls = await run_reasoning(chunks, [claim])

    assert store.select("SELECT ?s WHERE { ?s ?p ?o } LIMIT 1") == []
    assert not [event for event in events if event.event == "source"]
    assert compose_calls == 0


async def test_doi_conflict_cannot_override_the_matching_passage(run_reasoning):
    first = "10.1234/first"
    second = "10.1234/second"
    exact_quote = "The synchronized infusion reached 250 microlitres per second."
    chunks = [
        _chunk("paper-a", 7, "The first experiment was inconclusive.", doi=first),
        _chunk("paper-b", 42, exact_quote, doi=second),
    ]
    wrong = _claim("wrong", quote=exact_quote, doi=first)
    right = _claim("right", quote=exact_quote, doi=second)

    store, _, _ = await run_reasoning(chunks, [wrong, right])

    passage = passage_iri("kb", "paper-b", 42)
    assert _evidence_edges(store) == [
        {
            "claim": claim_iri("kb", right),
            "paper": f"doi:{second}",
            "evidence": evidence_iri("kb", passage, "data"),
            "passage": passage,
        }
    ]

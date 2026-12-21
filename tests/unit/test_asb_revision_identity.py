"""Counterexamples with non-unique revision names and grouped counts."""

from perspicacite.asb import numbers
from perspicacite.curation.cycle import Article, build_snapshot
from perspicacite.curation.runner import append_wave
from perspicacite.curation.scriptorium import receive_candidates


def test_separated_counts_do_not_match_shared_prefixes():
    assert numbers("31,758 spectra") == {"31,758"}
    assert not numbers("31,758") & numbers("31,759")
    assert numbers("0.81, 31,758 and 83,843") == {"0.81", "31,758", "83,843"}


def test_per_article_versions_need_not_be_globally_unique():
    def article(key, version, wave, digest):
        return Article(
            case_id=key,
            doi="10.1000/" + key,
            version=version,
            sha256=digest * 64,
            wave=wave,
            license_id="CC-BY-4.0",
            passages={"p": "Written in Python."},
        )

    a = article("a", "v1", "T0", "a")
    b = article("b", "v2", "T0", "b")
    base = build_snapshot([a, b])
    merged = append_wave(
        base, build_snapshot([article("a", "v2", "T1", "c")]), revision_predecessors={"a": a.sha256}
    )
    assert len(receive_candidates(merged["envelope"])["mapping"]) == 3

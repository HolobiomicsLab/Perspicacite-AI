"""Which publisher's own API can serve a DOI.

A publisher API answers only for that publisher's papers: asking Elsevier
about a Wiley DOI costs a round trip and returns 404. A paper belongs to a
publisher when its DOI prefix is registered to that Crossref member, or
when discovery names that publisher as the paper's registered publisher (a
journal that changed hands keeps its old prefix).
"""

from __future__ import annotations

# Prefixes of Crossref member 78 (Elsevier BV), as listed by
# https://api.crossref.org/members/78 on 2026-12-04.
ELSEVIER_DOI_PREFIXES = frozenset({
    "10.1006", "10.1016", "10.1053", "10.1054", "10.1067", "10.1078",
    "10.1157", "10.1197", "10.1205", "10.1240", "10.1331", "10.1367",
    "10.1378", "10.1383", "10.14219", "10.1529", "10.1533", "10.1580",
    "10.1602", "10.2111", "10.2139", "10.21967", "10.2353", "10.25013",
    "10.3129", "10.3182", "10.3816", "10.3921", "10.4065", "10.7399",
    "10.7424", "10.7811",
})
# Prefixes of Crossref member 311 (Wiley), as listed by
# https://api.crossref.org/members/311 on 2026-12-04.
WILEY_DOI_PREFIXES = frozenset({
    "10.1002", "10.1034", "10.1046", "10.1096", "10.1100", "10.1111",
    "10.1112", "10.1113", "10.1118", "10.1155", "10.1196", "10.1256",
    "10.1301", "10.1348", "10.1359", "10.14814", "10.1506", "10.1516",
    "10.15200", "10.1526", "10.1576", "10.1581", "10.1592", "10.1634",
    "10.1889", "10.1890", "10.1892", "10.18934", "10.1897", "10.1901",
    "10.2134", "10.2135", "10.2136", "10.2164", "10.21815", "10.22541",
    "10.2746", "10.2755", "10.2903", "10.2966", "10.3162", "10.3170",
    "10.3322", "10.3401", "10.3405", "10.3814", "10.4004", "10.4061",
    "10.4195", "10.4218", "10.4284", "10.4319", "10.5054", "10.5402",
    "10.5694", "10.6064", "10.64286", "10.7167", "10.7217", "10.7863",
})
# Lowercased word every registered name of the publisher contains
# ("Elsevier BV", "John Wiley & Sons", "Wiley-Blackwell").
ELSEVIER_NAME_TOKEN = "elsevier"
WILEY_NAME_TOKEN = "wiley"


def _doi_prefix(doi: str) -> str:
    """The registrant prefix of `doi` ("10.1002"), lowercased."""
    return doi.strip().lower().split("/", 1)[0]


def is_elsevier_paper(doi: str, publisher: str | None = None) -> bool:
    """Whether Elsevier's API may hold `doi`.

    Inputs: the bare DOI and the registered publisher name discovery found,
    if any. True when either the prefix or the name is Elsevier's.
    """
    if _doi_prefix(doi) in ELSEVIER_DOI_PREFIXES:
        return True
    return ELSEVIER_NAME_TOKEN in (publisher or "").lower()


def is_wiley_paper(doi: str, publisher: str | None = None) -> bool:
    """Whether Wiley's routes may hold `doi`.

    Inputs: the bare DOI and the registered publisher name discovery found,
    if any. True when either the prefix or the name is Wiley's.
    """
    if _doi_prefix(doi) in WILEY_DOI_PREFIXES:
        return True
    return WILEY_NAME_TOKEN in (publisher or "").lower()


if __name__ == "__main__":
    assert is_elsevier_paper("10.1016/j.x.2020.1")
    assert not is_elsevier_paper("10.1002/rcm.1")
    assert is_wiley_paper("10.1111/tpj.1")
    assert is_wiley_paper("10.9999/x", "John Wiley & Sons")
    assert not is_wiley_paper("10.10021/x")
    print("publisher_routing.py smoke checks passed")

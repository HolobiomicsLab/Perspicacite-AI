"""PubMed deep-search adapter using Biopython Entrez (esearch → efetch)."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from perspicacite.config.credentials import is_placeholder_email
from perspicacite.logging import get_logger
from perspicacite.models.papers import Author, Paper, PaperSource
from perspicacite.search.article_types import PUBMED_FORMS

try:
    from Bio import Entrez
except Exception:
    Entrez = None  # type: ignore[assignment]

logger = get_logger(__name__)

class PubMedConfigError(RuntimeError):
    """Raised when PubMed adapter is misconfigured."""


def _parse_efetch(handle: Any) -> list[dict[str, Any]]:
    """Parse a PubMed efetch XML handle into plain dicts.

    Each dict contains: pmid, title, year, doi, abstract, journal, authors.
    Malformed records yield partial data rather than raising.
    """
    if Entrez is None:
        return []

    try:
        records = Entrez.read(handle)
    except Exception:
        logger.warning("pubmed_efetch_parse_failed")
        return []

    results: list[dict[str, Any]] = []

    for article in records.get("PubmedArticle", []):
        row: dict[str, Any] = {
            "pmid": None,
            "title": None,
            "year": None,
            "doi": None,
            "abstract": None,
            "journal": None,
            "authors": [],
            "publication_types": [],
        }

        # --- PMID ---
        try:
            medline = article["MedlineCitation"]
            row["pmid"] = str(medline["PMID"])
        except Exception:
            pass

        # --- Article fields ---
        try:
            art = article["MedlineCitation"]["Article"]
        except Exception:
            results.append(row)
            continue

        with contextlib.suppress(Exception):
            row["title"] = str(art["ArticleTitle"])

        try:
            abstract_texts = art["Abstract"]["AbstractText"]
            if isinstance(abstract_texts, list):
                row["abstract"] = " ".join(str(t) for t in abstract_texts)
            else:
                row["abstract"] = str(abstract_texts)
        except Exception:
            pass

        with contextlib.suppress(Exception):
            row["journal"] = str(art["Journal"]["Title"])

        with contextlib.suppress(Exception):
            row["publication_types"] = [str(kind) for kind in art["PublicationTypeList"]]

        try:
            pub_date = art["Journal"]["JournalIssue"]["PubDate"]
            year_str = str(pub_date.get("Year", "") or pub_date.get("MedlineDate", ""))
            if year_str:
                import re

                m = re.search(r"\b(19|20)\d{2}\b", year_str)
                if m:
                    row["year"] = int(m.group())
        except Exception:
            pass

        try:
            authors: list[str] = []
            for auth in art.get("AuthorList", []):
                try:
                    fore = auth.get("ForeName", "") or ""
                    last = auth.get("LastName", "") or ""
                    name = f"{fore} {last}".strip() if fore or last else None
                    if name:
                        authors.append(name)
                except Exception:
                    pass
            row["authors"] = authors
        except Exception:
            pass

        # --- DOI from PubmedData ---
        try:
            for id_entry in article["PubmedData"]["ArticleIdList"]:
                if id_entry.attributes.get("IdType") == "doi":
                    row["doi"] = str(id_entry)
                    break
        except Exception:
            pass

        results.append(row)

    return results


class PubMedSearchAdapter:
    """Search PubMed via NCBI Entrez (esearch → efetch), returning Paper models."""

    name = "pubmed"
    description = "Direct NCBI PubMed search via Biopython Entrez (esearch → efetch)"
    # PubMed indexes biomedical literature but the boundary with adjacent
    # fields (chemistry, ML-in-medicine, public health) is fuzzy, and the
    # domain classifier returns "general" for many biomedical-leaning chatty
    # queries (e.g. "statins heart attack risk last 5 years"). Adding
    # "general" lets PubMed serve as the baseline biomedical fallback for
    # those queries too; it just returns 0 hits for genuinely non-biomedical
    # queries (CS/ML), which the aggregator merges harmlessly with the
    # other providers.
    domains: list[str] = ["general", "biomedical"]
    tier: str = "reliable"
    retry: int = 0

    def __init__(
        self,
        email: str,
        api_key: str | None = None,
        rate_limit_per_sec: float | None = None,
    ) -> None:
        if Entrez is None:
            raise PubMedConfigError(
                "Biopython is not installed. Install it with: pip install biopython"
            )
        # One placeholder rule for every caller: the registry's. Registry
        # callers already get None for a placeholder from contact_email();
        # an explicit argument is judged here by the same predicate.
        email = (email or "").strip()
        if not email or is_placeholder_email(email):
            raise PubMedConfigError(
                "PubMed search requires a real NCBI email"
                + (" (got a placeholder address)" if email else "")
                + ". Set keys.contact_email (or PERSPICACITE_CONTACT_EMAIL) "
                "to your address."
            )
        self.email = email
        self.api_key = api_key or None
        # Bio.Entrez.email / Entrez.api_key are process globals shared by every
        # adapter. They are never written here: each Entrez call carries this
        # adapter's email and api_key, which take precedence over the globals.
        logger.debug("pubmed_api_key_configured", configured=bool(self.api_key))

        # Rate-limit metadata: 10 req/s with key, 3 req/s without (NCBI guidelines)
        self._min_interval = 1.0 / (rate_limit_per_sec or (10.0 if self.api_key else 3.0))

    def _identity(self) -> dict[str, str | None]:
        """Per-call Entrez parameters naming this adapter's caller.

        ``api_key=None`` is passed explicitly: Biopython drops None values
        after applying its defaults, so an unkeyed adapter never inherits a
        key another component left in the ``Entrez.api_key`` global.
        """
        return {"email": self.email, "api_key": self.api_key}

    async def search(
        self,
        query: str,
        max_results: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        article_type: str | None = None,
        **_: Any,
    ) -> list[Paper]:
        """Search PubMed and return a list of Paper objects.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.
            year_min: Restrict to papers published on or after this year.
            year_max: Restrict to papers published on or before this year.
            article_type: Restrict to "review", "article" or "preprint".

        Returns:
            List of Paper objects ordered by relevance (PubMed default).
        """
        term = PUBMED_FORMS.get(article_type or "", "{}").format(query)
        if year_min or year_max:
            term += f" AND ({year_min or 1800}:{year_max or 2100}[dp])"

        def _run() -> list[dict[str, Any]]:
            h = Entrez.esearch(
                db="pubmed",
                term=term,
                retmax=max_results,
                sort="relevance",
                **self._identity(),
            )
            ids = Entrez.read(h).get("IdList", [])
            if not ids:
                return []
            fh = Entrez.efetch(
                db="pubmed",
                id=",".join(ids),
                rettype="xml",
                retmode="xml",
                **self._identity(),
            )
            return _parse_efetch(fh)

        raw_records: list[dict[str, Any]] = await asyncio.to_thread(_run)

        papers: list[Paper] = []
        for r in raw_records:
            doi = r.get("doi")
            pmid = r.get("pmid")
            paper_id = doi or (f"pmid:{pmid}" if pmid else "pmid:unknown")
            papers.append(
                Paper(
                    id=paper_id,
                    title=r.get("title") or "",
                    authors=[Author(name=a) for a in r.get("authors", [])],
                    year=r.get("year"),
                    doi=doi,
                    abstract=r.get("abstract"),
                    journal=r.get("journal"),
                    source=PaperSource.PUBMED,
                    metadata={
                        "pmid": pmid,
                        "publication_types": r.get("publication_types") or [],
                    },
                )
            )

        logger.info("pubmed_search", query=query, results=len(papers))
        return papers

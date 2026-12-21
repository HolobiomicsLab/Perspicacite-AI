"""Build and compare immutable curation snapshots. No external services."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from perspicacite.curation.observations import FIELDS, find, repositories
from perspicacite.doi import normalize_source_doi
from perspicacite.pipeline.extraction import Passage, annotate_anchor_status


def fingerprint(*values: object) -> str:
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


class Article(BaseModel):
    """One local representation. Never serialize its text to the case ledger."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    case_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    doi: str
    source_doi: str | None = None
    wave: Literal["T0", "T1"]
    version: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    license_id: str | None = None
    passages: dict[str, str] = Field(min_length=1)
    resource: str = ""
    cites: list[str] = Field(default_factory=list)
    year_v1: int | None = None

    @property
    def evidence_doi(self) -> str:
        """DOI of the source actually read. The requested DOI can be different."""
        return self.source_doi or self.doi

    @model_validator(mode="after")
    def check_provenance(self):
        if not self.doi or normalize_source_doi(self.doi) != self.doi:
            raise ValueError("A canonical DOI is required")
        if any(not k.strip() or not v.strip() for k, v in self.passages.items()):
            raise ValueError("Missing locator or passage")
        if self.source_doi is not None and (
            not self.source_doi or normalize_source_doi(self.source_doi) != self.source_doi
        ):
            raise ValueError("A canonical evidence DOI is required")
        if self.version.startswith("kb:"):
            body = " ".join(self.passages.values()).lower()
            if "jshelter" in body or "cachebuster" in body or "verify you are human" in body:
                raise ValueError("Access challenge in indexed text")
            if "not certified by peer review" in body:
                ids = set(re.findall(r"10\.1101/\d{4}\.\d\d\.\d\d\.\d+", body))
                if self.evidence_doi not in ids:
                    raise ValueError("Preprint source DOI is missing or inconsistent")
        if self.version.startswith("kb:") and self.license_id:
            raise ValueError("Indexed text is internal only")
        return self


def _scan(article: Article):
    """Generate typed values and check their exact original position through P0."""
    named = False
    for locator, text in article.passages.items():
        found = list(find(text, article.resource if not named else ""))
        if not found:
            continue
        p = Passage(text, article.evidence_doi, article.license_id, chunk_id=locator)
        checks = annotate_anchor_status(
            [{"source_doi": article.evidence_doi, "source_quote": item.literal} for item in found],
            [p],
        )
        for item, anchor in zip(found, checks, strict=True):
            if (
                anchor["anchor_status"] != "verified"
                or anchor["quote_exact"] != item.literal
                or anchor.get("source_chunk_id") != locator
                or not text.startswith(item.literal, item.start)
            ):
                raise ValueError(f"Unverified evidence in {article.case_id} at {locator}")
            if item.field == "named_resource":
                named = True
            # Keep readings distinct even when numbers repeat under different conditions.
            identity = [
                article.evidence_doi,
                article.version,
                article.sha256,
                item.field,
                item.value,
                item.metric,
                item.condition,
                item.denominator,
            ]
            if item.field == "evaluation_metric":
                identity.extend([locator, item.start])
            canonical = "urn:sha256:" + fingerprint(*identity)
            row = dict(
                id=canonical,
                case_id=article.case_id,
                doi=article.evidence_doi,
                target_doi=article.doi,
                version=article.version,
                wave=article.wave,
                sha256=article.sha256,
                locator=locator,
                start=item.start,
                end=item.start + len(item.literal),
                field=item.field,
                value=item.value,
                metric=item.metric,
                condition=item.condition,
                denominator=item.denominator,
                paragraph_sha256=hashlib.sha256(text.encode()).hexdigest(),
                anchor_status="verified",
                review="pending",
            )
            yield row, item.literal


def _add_evidence(doc, article, row, literal):
    claim_id = row["id"]
    source = dict(
        identifier=(
            article.version
            if re.fullmatch(r"PMC[0-9]+\.[0-9]+", article.version)
            else "urn:sha256:" + fingerprint(article.evidence_doi, article.version, article.sha256)
        ),
        doi=article.evidence_doi,
        license_id=article.license_id,
    )
    if source not in doc["sources"]:
        doc["sources"].append(source)
    context = " | ".join(
        str(x) for x in [article.version, row["metric"], row["condition"], row["denominator"]] if x
    )
    if row["field"] == "evaluation_metric":
        context += f" | {row['locator']}@{row['start']}"
    relation = "mentions " + row["field"].replace("_", " ")
    doc["claims"][claim_id] = dict(
        id=claim_id,
        context=context,
        subject=article.evidence_doi,
        relation=relation,
        object=row["value"],
        claim_type="explicit",
        claim_status="draft",
        source_excerpt=f"{article.evidence_doi} {relation} {row['value']} ({context}).",
    )
    doc["evidences"].append(
        dict(
            for_claim=claim_id,
            of_source=source,
            evidence_type="citation",
            source_type="text",
            quote_exact=literal,
            quote_location=f"{row['locator']}@{row['start']}:{row['end']}",
        )
    )


def build_snapshot(articles: list[Article], *, project_metrics: bool = True) -> dict:
    """Prepare internal fields plus a separate Indicium projection for CC BY articles."""
    from indicium import IndiciumDocument

    if (
        not articles
        or len({a.case_id for a in articles}) != len(articles)
        or len({a.doi for a in articles}) != len(articles)
    ):
        raise ValueError("Expected distinct documents and stable case identifiers")
    doc = {"claims": {}, "sources": [], "evidences": []}
    cases = {}
    observations = []
    cells = []
    for a in sorted(articles, key=lambda x: (x.wave, x.case_id)):
        groups = defaultdict(set)
        repos = set()
        for row, literal in _scan(a):
            groups[row["field"]].add(row["id"])
            if row["field"] == "reported_repository":
                repos.update(name for name, _, _ in repositories(literal))
            observations.append(row)
            if a.license_id == "CC-BY-4.0" and (
                project_metrics or row["field"] != "evaluation_metric"
            ):
                _add_evidence(doc, a, row, literal)
        for field in FIELDS:
            keys = sorted(groups[field])
            cells.append(
                dict(
                    case_id=a.case_id,
                    wave=a.wave,
                    doi=a.doi,
                    field=field,
                    ids=keys,
                    status="no_candidate"
                    if not keys
                    else "candidate"
                    if len(keys) == 1
                    else "multiple",
                    review="pending",
                )
            )
        cases[a.case_id] = dict(
            doi=a.doi,
            source_doi=a.evidence_doi,
            wave=a.wave,
            version=a.version,
            sha256=a.sha256,
            input_hash=fingerprint(a.model_dump()),
            license_id=a.license_id,
            repositories=sorted(repos),
            cites=sorted(set(a.cites)),
        )
    model = IndiciumDocument.model_validate(doc)
    envelope = dict(
        producer="perspicacite",
        context="Software curation, review required",
        document=model.model_dump(mode="json", exclude_none=True),
        grounding={"status": "candidate"},
    )
    return dict(schema=1, cases=cases, observations=observations, cells=cells, envelope=envelope)


def changes(before: dict, after: dict) -> dict:
    """Detect dependencies even where a previously unanswered field had no evidence."""
    old = before["cases"]
    new = after["cases"]
    if old.keys() - new.keys():
        raise ValueError("Removal requires a separate review")
    added = sorted(new.keys() - old.keys())
    direct = set()
    history = after.get("revision_history", [])
    event = history[-1] if len(history) > len(before.get("revision_history", [])) else None
    revisions = event["reviews"] if event else {}
    revisit = defaultdict(set)
    edges = []
    for key in old:
        prev, now = old[key], new[key]
        if key in revisions:
            review = revisions[key]
            if (
                event["previous"][key]["case"] != prev
                or (review["new_version"], review["new_sha256"]) != (now["version"], now["sha256"])
                or prev["source_doi"] != now["source_doi"]
            ):
                raise ValueError("Revision does not link the expected versions")
        if prev["doi"] != now["doi"] or (prev["wave"] != now["wave"] and key not in revisions):
            raise ValueError("Case identity changed")
        if prev["input_hash"] != now["input_hash"]:
            if (prev["version"], prev["sha256"]) == (now["version"], now["sha256"]):
                raise ValueError("Source or selector changed without a new version")
            revisit[key].add("source_version")
            direct.add(key)
    for newer in sorted(set(added) | direct):
        record = new[newer]
        for key in sorted(old):
            if key == newer:
                continue
            reasons = []
            # Compare the two endpoints in each snapshot. A cross-time join
            # would invent links when a repository moves between papers.
            graphs = [new, old] if newer in revisions else [new]
            matches = set()
            for graph in graphs:
                matches.update(set(graph[newer]["repositories"]) & set(graph[key]["repositories"]))
            if newer in revisions and any(
                {record["doi"], record["source_doi"]}.intersection(graph[key]["cites"])
                for graph in graphs
            ):
                reasons.append("cites_revised_source")
            if matches:
                reasons.append("repository")
            if any(
                {graph[key]["doi"], graph[key]["source_doi"]}.intersection(graph[newer]["cites"])
                for graph in graphs
            ):
                reasons.append("citation")
            if reasons:
                revisit[key].update(reasons)
                edges.append(
                    dict(
                        previous=key, incoming=newer, reasons=reasons, repositories=sorted(matches)
                    )
                )
    return dict(
        **({"revisions": revisions} if revisions else {}),
        added=added,
        revisit={k: sorted(v) for k, v in sorted(revisit.items())},
        unchanged=sorted(old.keys() - revisit.keys()),
        links=edges,
    )

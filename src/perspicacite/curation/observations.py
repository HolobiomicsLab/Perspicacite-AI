"""Deterministic candidate suggestions for a software literature review.

A match describes text in a source. The role of the software and applicability
of each measurement require review. No catalogue lookup or model is involved.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
from dataclasses import dataclass

FIELDS = ("named_resource", "reported_repository", "language", "version", "evaluation_metric")
_REPO = re.compile(
    r"(?<![.\w/-])(?:https?://)?(?:www\.)?"
    r"(?P<url>(?:github\.com|bitbucket\.org)/[a-z0-9][a-z0-9-]{0,38}/[a-z0-9_.-]+"
    r"|gitlab\.com/[a-z0-9_.-]+(?:/[a-z0-9_.-]+)+"
    r"|cran\.r-project\.org/package=[a-z0-9_.-]+"
    r"|bioconductor\.org/packages/(?:release/bioc/html/)?[a-z0-9_.-]+)",
    re.I,
)
_LANG = (
    r"(?:Python|JavaScript|TypeScript|Julia|Java|MATLAB|Scala|Perl|C\+\+|C#|Rust|Fortran|PHP|R|C)"
)
_LANGUAGE = re.compile(
    r"(?:\b(?:written|implemented|developed|programmed|coded|built) "
    r"(?:entirely |primarily |mainly )?(?:in|using|with)|\bprogramming languages?\s*[:=])\s*"
    rf"(?P<impl>{_LANG})(?![\w+#])"
    rf"|(?<![\w+#/])(?P<package>{_LANG})(?=[ -](?:packages?|library|toolbox|"
    r"programming language|scripts?|modules?|implementation|bindings?)\b)",
    re.I,
)
_VER = re.compile(
    r"(?<![\w.])(?:version\s*[:=]?\s*|v\.?\s*)(?P<version>\d{1,4}\.\d{1,4}"
    r"(?:\.\d{1,4}){0,2}(?:-\d+)?(?: or (?:later|higher|above|newer))?)(?![.\d]*\d)",
    re.I,
)
# Percentages require either an explicit metric or a named comparison format.
_RATIO = re.compile(
    r"(?P<value>\d+(?:\.\d+)?\s*%)\s+of\s+(?:the\s+)?(?P<denom>[a-zA-Z0-9_-]+)\s+format\b", re.I
)
_DATASET = re.compile(
    r"\b(?:PXD\d+|MTBLS\d+|MSV\d+|(?<=dataset from )[\w-]+|"
    r"(?!(?:the|a|an)\b)[\w-]+(?=\s+test dataset\b))\b",
    re.I,
)
_METRIC = re.compile(
    r"\b(?P<metric>accuracy|precision|recall|sensitivity|specificity|"
    r"F1[ -]score|AUROC|ROC[ -]AUC|AUC|RMSE|MAE)"
    r"(?:\s+(?:was|is|of|equal to|reached|achieved|equals|=|:)){0,2}\s*[:=]?\s*"
    r"(?P<value>(?:100|\d{1,2})(?:\.\d+)?\s*%|[01]\.\d{2,6})(?![\d%])"
    r"(?!\s*(?:min|minutes?|seconds?|ppm|ms|Da|s)\b)",
    re.I,
)


@dataclass(frozen=True)
class Finding:
    field: str
    value: str
    literal: str
    start: int
    condition: str = ""
    denominator: str = ""
    metric: str = ""


def repositories(text: str) -> Iterator[tuple[str, str, int]]:
    for match in _REPO.finditer(text):
        path = match["url"].rstrip(".,")
        if path.endswith("-") or path.split("/")[1].lower() in {
            "features",
            "topics",
            "orgs",
            "settings",
            "marketplace",
            "search",
            "sponsors",
        }:
            continue
        path = path.split("/-/")[0]
        literal = text[match.start() : match.start("url") + len(path)]
        yield path.lower().removesuffix(".git"), literal, match.start()


def find(text: str, resource: str) -> Iterator[Finding]:
    if resource:
        pattern = rf"(?<![\w-]){re.escape(resource)}(?![\w-])"
        match = re.search(pattern, text, 0 if len(resource) < 4 else re.I)
        if match:
            yield Finding("named_resource", match[0], match[0], match.start())
    for _, url, start in repositories(text):
        yield Finding("reported_repository", url, url, start)
    for m in _LANGUAGE.finditer(text):
        value = m["impl"] or m["package"]
        if len(value) == 1 and value.islower():
            continue
        yield Finding("language", value, m[0], m.start())
    for m in _VER.finditer(text):
        yield Finding("version", m["version"], m[0], m.start())
    for regex in (_RATIO, _METRIC):
        for m in regex.finditer(text):
            preceding = text[: m.start()]
            start = max(preceding.rfind(". "), preceding.rfind("; ")) + 2
            start = 0 if start == 1 else start
            datasets = list(_DATASET.finditer(preceding[start:]))
            condition = datasets[-1][0] if datasets else ""
            metric = m.groupdict().get("metric", "relative_file_size")
            denominator = m.groupdict().get("denom", "")
            yield Finding(
                "evaluation_metric", m["value"], m[0], m.start(), condition, denominator, metric
            )

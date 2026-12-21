"""Read-only, local ASB v3 search and review. Neither ranks nor alerts grant approval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import click

from perspicacite.doi import normalize_source_doi

if TYPE_CHECKING:
    from collections.abc import Iterable

    from perspicacite.pipeline.asb.collection_parser import ParsedCollectionSkill, SkillLine

_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "each",
        "for",
        "from",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
    ]
)
_WORD = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|[^\W_]+(?:\.\d+)?", re.UNICODE)
_NUMBER = re.compile(r"(?<![\w.])[\u2212+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?!\w)")


def tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.casefold()) if t not in _STOP]


def numbers(text: str) -> set[str]:
    """Literal candidates. Do not equate scaled values or infer a unit."""
    return {m.group().replace("\u2212", "-") for m in _NUMBER.finditer(text)}


def read_predecessors(path: Path) -> dict[str, str]:
    def unique(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise ValueError("Duplicate case ID")
        return row

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if (
        not isinstance(data, dict)
        or not data
        or not all(
            re.fullmatch(r"[a-zA-Z0-9_-]+", k)
            and isinstance(v, str)
            and re.fullmatch("[0-9a-f]{64}", v)
            for k, v in data.items()
        )
    ):
        raise ValueError("Expected {case_id: predecessor_source_sha256}")
    return data


def load_questions(path: Path) -> dict[str, str]:
    """Local competency questions. Never pass answers, DOI hints or assessment notes to ranker."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Expected a list of competency questions")
    out = {}
    seen = set()
    for r in records:
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("id"), str)
            or not r["id"].strip()
            or r["id"] in seen
        ):
            raise ValueError("Missing or repeated question ID")
        seen.add(r["id"])
        if (
            r.get("status") != "validated_by_astra"
            or r.get("control", False)
            or r.get("expert_decision") is not None
        ):
            continue
        if not isinstance(r.get("question"), str) or not r["question"].strip():
            raise ValueError("Missing question")
        out[r["id"]] = r["question"]
    return out


class SkillSearch:
    """One lexical BM25 ranking over skill descriptions and evaluation criteria."""

    def __init__(self, skills: Iterable[ParsedCollectionSkill]):
        self.skills = {}
        self.lengths = {}
        self.postings = defaultdict(list)
        for skill in skills:
            if skill.slug in self.skills:
                raise ValueError("Duplicate skill")
            self.skills[skill.slug] = skill
            terms = tokens(
                " ".join(
                    [
                        skill.slug,
                        skill.description,
                        *skill.tool_names,
                        *(s.text for s in skill.evaluation_signals if not s.withheld),
                    ]
                )
            )
            self.lengths[skill.slug] = len(terms)
            for word, n in Counter(terms).items():
                self.postings[word].append((skill.slug, n))
        self.avg = sum(self.lengths.values()) / max(len(self.skills), 1) or 1.0

    def search(self, question: str, *, limit: int = 5, doi: str | None = None) -> list[dict]:
        if limit < 1:
            raise ValueError("Positive limit required")
        key = normalize_source_doi(doi)
        if doi is not None and key is None:
            raise ValueError("Invalid DOI")
        words = sorted(set(tokens(question)))
        scores = defaultdict(float)
        weights = {}
        for word in words:
            hits = self.postings.get(word, ())
            idf = math.log((len(self.skills) + 1) / (len(hits) + 0.5))
            weights[word] = idf
            for slug, n in hits:
                if key and key not in self.skills[slug].derived_from_dois:
                    continue
                scores[slug] += (
                    idf * n * 2.2 / (n + 1.2 * (0.25 + 0.75 * self.lengths[slug] / self.avg))
                )
        out = []
        for slug in sorted(scores, key=lambda s: (-scores[s], s))[:limit]:
            s = self.skills[slug]
            candidates = []
            for line in s.evaluation_signals:
                if line.withheld:
                    continue
                weight = sum(weights.get(t, 0.0) for t in sorted(set(tokens(line.text))))
                if weight > 0:
                    candidates.append((weight, line))
            best = max(candidates, key=lambda x: x[0])[1] if candidates else None
            out.append(
                dict(
                    slug=slug,
                    score=round(scores[slug], 6),
                    dois=s.derived_from_dois,
                    source_task_ids=s.source_task_ids,
                    license=s.license,
                    license_tier=s.license_tier,
                    path=s.source_path,
                    sha256=s.sha256,
                    criterion=asdict(best) if best else None,
                    state="Unverified",
                )
            )
        return out


def _overlap(query: str, text: str) -> tuple[float, list[str], list[str]]:
    words = set(tokens(query))
    shared = sorted(words.intersection(tokens(text)))
    digits = sorted(numbers(query) & numbers(text))
    return (len(shared) + 2 * len(digits)) / max(1, len(words)), shared, digits


def supports(query: str, passages: dict[str, str], limit: int = 3) -> list[dict]:
    """Return exact source anchors, including alternatives. Similarity is not entailment."""
    out = []
    for loc, text in passages.items():
        score, shared, values = _overlap(query, text)
        if score:
            out.append(
                dict(locator=loc, text=text, score=round(score, 6), shared=shared, values=values)
            )
    return sorted(out, key=lambda a: (-a["score"], a["locator"]))[:limit]


def assess_revision(skill: ParsedCollectionSkill, line: SkillLine, old, new) -> dict:
    """Scope an alert to a criterion. Only explicitly open evidence may be displayed."""
    if (
        line not in skill.evaluation_signals
        or line.sha256 != skill.sha256
        or line.path != skill.source_path
        or line.withheld
    ):
        raise ValueError("Criterion is not bound to this skill")
    if (
        old.case_id != new.case_id
        or old.doi != new.doi
        or old.evidence_doi != new.evidence_doi
        or old.doi != old.evidence_doi
        or old.doi not in skill.derived_from_dois
        or old.version == new.version
        or old.sha256 == new.sha256
    ):
        raise ValueError("Expected distinct versions of the same cited article")
    if any(v.license_id != "CC-BY-4.0" for v in (old, new)):
        raise ValueError("The open review view requires explicit CC-BY-4.0")
    previous = supports(line.text, old.passages)
    current = supports(line.text, new.passages)

    def norm(s):
        return " ".join(s.split())

    changed = sorted(
        k
        for k in old.passages.keys() | new.passages.keys()
        if norm(old.passages.get(k, "")) != norm(new.passages.get(k, ""))
    )
    # An alert is narrow when a changed span carried a literal number or
    # several terms shared with the criterion. Other evidence stays visible.
    alerts = []
    for k in changed:
        before = old.passages.get(k, "")
        after = new.passages.get(k, "")
        lost = sorted((numbers(before) - numbers(after)) & numbers(line.text))
        gained = sorted((numbers(after) - numbers(before)) & numbers(line.text))
        ranks = [
            idx
            for group in (previous, current)
            for idx, anchor in enumerate(group, 1)
            if anchor["locator"] == k and len(anchor["shared"]) >= 2
        ]
        if ranks or lost or gained:
            alerts.append(dict(locator=k, lost=lost, gained=gained, rank=min(ranks, default=None)))
    if not changed:
        decision = "no_material_change"
    elif any(a["rank"] == 1 or (a["rank"] and a["lost"]) for a in alerts):
        decision = "review"
    elif alerts or not previous:
        decision = "abstain"
    else:
        decision = "not_linked"
    return dict(
        doi=old.doi,
        slug=skill.slug,
        criterion=asdict(line),
        old_version=old.version,
        new_version=new.version,
        old_sha256=old.sha256,
        new_sha256=new.sha256,
        previous=previous,
        current=current,
        changed=changed,
        alerts=alerts,
        suggestion=decision,
        state="Unverified",
    )


def create_asb(group_class=click.Group):
    """Use the host CLI's data-home handling when registered under perspicacite."""

    @click.group(cls=group_class)
    def asb():
        """Search a local ASB v3 release or review a criterion after a source revision."""

    @asb.command("search")
    @click.argument("collection", type=click.Path(exists=True, file_okay=False, path_type=Path))
    @click.argument("question", required=False)
    @click.option("--questions", type=click.Path(exists=True, dir_okay=False, path_type=Path))
    @click.option("--id", "question_id", help="Local competency question ID. No DOI hints.")
    @click.option("--doi", help="Restrict a free-text query to a source DOI.")
    @click.option("--limit", type=click.IntRange(1, 100), default=5, show_default=True)
    def search_command(collection, question, questions, question_id, doi, limit):
        """Rank the original QUESTION or read a question from an adjudication file."""
        from perspicacite.pipeline.asb.collection_parser import iter_v3_skills

        try:
            if questions is not None or question_id is not None:
                if question is not None or doi or not question_id or not questions:
                    raise click.UsageError("Use --questions with --id alone, without query or DOI")
                question = load_questions(questions).get(question_id)
            if not question or not question.strip():
                raise click.UsageError("Missing or unavailable question")
            hits = SkillSearch(iter_v3_skills(collection)).search(question, doi=doi, limit=limit)
            click.echo(json.dumps(dict(question_id=question_id, hits=hits), ensure_ascii=False))
        except (ValueError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc

    @asb.command("review")
    @click.argument("collection", type=click.Path(exists=True, file_okay=False, path_type=Path))
    @click.argument("slug")
    @click.argument("line", type=click.IntRange(min=1))
    @click.option(
        "--before", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
    )
    @click.option(
        "--after", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
    )
    @click.option(
        "--output",
        required=True,
        type=click.Path(path_type=Path),
        help="New private result directory.",
    )
    @click.option(
        "--kg-python",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="Trusted KGmemory interpreter for local protected reminders.",
    )
    def review_command(collection, slug, line, before, after, output, kg_python):
        """Make an unverified criterion draft for two pinned Article JSON files."""
        from perspicacite.curation.asb_review import review_criteria
        from perspicacite.curation.cycle import Article
        from perspicacite.curation.runner import save_run

        try:
            old, new = (Article.model_validate_json(p.read_bytes()) for p in (before, after))
            bundle = review_criteria(collection, [(slug, line, old, new)], kg_python=kg_python)
            save_run(output, bundle)
            click.echo(
                json.dumps(dict(state="Unverified", suggestion=bundle["checks"][0]["suggestion"]))
            )
        except (ValueError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc

    return asb


asb = create_asb()


if __name__ == "__main__":
    asb()

"""Contract for ASB v3 leaf provenance and line-based retrieval, without a live KB."""

import hashlib
import json
from pathlib import Path

import pytest

from perspicacite.pipeline.asb import collection_parser as parser

SLUG = "peak-check--23abcd"
DOI = "10.1234/peaks.1"
IRI = "https://example.org/collections/testing/v3"
LEAF = """---
name: peak-check
description: "Check peaks --- avoid applying it to blanks."
provenance:
  source_papers:
  - doi: https://doi.org/10.1234/PEAKS.1
  source_content_hash: sha256:upstream
metadata:
  license_tier: restricted
  tools: [Example]
  edam_topics: [http://edamontology.org/topic_0091]
license: CC-BY-4.0
---
# peak-check
## Summary
Validate counts.
## How to apply
Use the full run.
## Related tools
- Example
## Examples
```md
## Evaluation signals
- This is a quoted example.
```
## Evaluation signals
- Match 17 entries in the report.
- Contrôler les unités.
## Limitations
- Exclude blanks.
## Evidence
- [results] Count: "17 peaks"
- [methods] Description: [evidence span withheld — anchor status: not_found]
"""


@pytest.fixture
def v3(tmp_path: Path) -> Path:
    root = tmp_path / "v3"
    slugs = [SLUG, "other"]
    for slug in slugs:
        dst = root / "leaves" / slug / "SKILL.md"
        dst.parent.mkdir(parents=True)
        dst.write_bytes(
            LEAF.replace("in the report.", "in the report.  ").replace("\n", "\r\n").encode()
        )
    (root / "collection.yaml").write_text(
        f"version: 3\n'@id': {IRI}\ntitle: Public collection\nskills: [{SLUG}, other]\n"
    )
    rows = [
        {"slug": slug, "name": "peak-check", "dois": [DOI], "license_tier": "restricted"}
        for slug in reversed(slugs)
    ]
    (root / "skills_index.json").write_text(json.dumps(rows))
    return root


def test_v3_auto_detects_string_manifest_retains_order_and_skips_router(v3: Path):
    result = parser.parse_skill_collection(v3)
    assert result.name == "Public collection"
    assert result.collection_iri == IRI
    assert [s.slug for s in result.skills] == [SLUG, "other"]
    assert {row["slug"] for row in result.catalogue_entries} == {SLUG, "other"}
    skill = result.skills[0]
    assert skill.name == "peak-check"
    assert skill.collection_iri == IRI
    assert skill.description == "Check peaks --- avoid applying it to blanks."
    assert skill.derived_from_dois == [DOI]
    assert skill.license == "CC-BY-4.0"
    assert skill.license_tier == "restricted"
    assert skill.edam_topics == ["http://edamontology.org/topic_0091"]
    assert "Validate counts." in skill.overview_chunk
    assert "Use the full run." in skill.procedure_chunk
    assert "Example" in skill.tools_chunk
    assert not (v3 / "kb_metadata").exists()


def test_v3_exact_anchors_hash_file_bytes_and_preserve_withheld_markers(v3: Path):
    skill = parser.parse_v3_skill(v3, SLUG)
    raw = (v3 / "leaves" / SLUG / "SKILL.md").read_bytes()
    assert skill.source_path == f"leaves/{SLUG}/SKILL.md"
    assert skill.sha256 == hashlib.sha256(raw).hexdigest()
    assert [s.text for s in skill.evaluation_signals] == [
        "- Match 17 entries in the report.  ",
        "- Contrôler les unités.",
    ]
    assert [e.withheld for e in skill.evidence] == [False, True]
    for anchor in [*skill.evaluation_signals, *skill.evidence]:
        assert anchor.path == skill.source_path
        assert anchor.sha256 == skill.sha256
        assert raw.decode().splitlines()[anchor.line - 1] == anchor.text


def test_v3_subset_reads_only_requested_leaves_and_rechecks_edits(v3: Path):
    (v3 / "leaves" / "other" / "SKILL.md").unlink()
    (first,) = parser.iter_v3_skills(v3, [SLUG])
    assert list(parser.iter_v3_skills(v3, [])) == []
    path = v3 / first.source_path
    path.write_text(LEAF.split("## Evidence")[0].replace("17 entries", "18 entries"))
    second = parser.parse_v3_skill(v3, SLUG)
    assert second.sha256 != first.sha256
    assert "18 entries" in second.evaluation_signals[0].text
    assert second.evidence == []
    with pytest.raises(FileNotFoundError):
        list(parser.iter_v3_skills(v3))


@pytest.mark.parametrize("damage", ["duplicate", "absent", "doi", "tier"])
def test_v3_refuses_conflicting_sources(v3: Path, damage: str):
    index = v3 / "skills_index.json"
    rows = json.loads(index.read_text())
    if damage == "duplicate":
        rows.append(rows[-1])
    elif damage == "absent":
        rows.pop()
    elif damage == "doi":
        rows[-1]["dois"] = ["10.1234/other"]
    else:
        rows[-1]["license_tier"] = "open"
    index.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        parser.parse_v3_skill(v3, SLUG)


def test_v3_refuses_unknown_slug_or_symlink_escape(v3: Path):
    for slug in ["other-name", "../other", "/tmp"]:
        with pytest.raises(ValueError):
            parser.parse_v3_skill(v3, slug)
    target = v3 / "leaves" / SLUG / "SKILL.md"
    outside = v3.parent / "another-collection.md"
    target.rename(outside)
    target.symlink_to(outside)
    with pytest.raises(ValueError):
        parser.parse_v3_skill(v3, SLUG)


def test_v3_rejects_malformed_frontmatter(v3: Path):
    (v3 / "leaves" / SLUG / "SKILL.md").write_text("---\nname: [broken\n---\n## Summary")
    with pytest.raises(ValueError):
        parser.parse_v3_skill(v3, SLUG)

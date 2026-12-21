"""Restrictions apply to the entire ASB evidence item, including wrapped fragments."""

import hashlib

from perspicacite.pipeline.asb.collection_parser import parse_v3_skill


def test_withheld_marker_after_quoted_description_covers_only_its_item(tmp_path):
    (tmp_path / "collection.yaml").write_text("version: 3\nskills: [example]\n")
    (tmp_path / "skills_index.json").write_text('[{"slug":"example","dois":["10.1234/abc"]}]')
    relative = "leaves/example/SKILL.md"
    leaf = tmp_path / relative
    leaf.parent.mkdir(parents=True)
    raw = """---
name: example
provenance:
  source_papers: [{doi: 10.1234/abc}]
---
## Evidence
- [intro] Public description: "before"
- [results] The description uses "source text"
  [evidence span withheld — anchor status: not_found]
  Another fragment of the restricted item.
- [methods] Public description: "after"
## Limitations
- Exclude blanks.
""".encode()
    leaf.write_bytes(raw)

    evidence = parse_v3_skill(tmp_path, "example").evidence
    assert [line.withheld for line in evidence] == [False, True, True, True, False]
    assert [line.line for line in evidence] == [7, 8, 9, 10, 11]
    for line in evidence:
        assert line.path == relative
        assert line.sha256 == hashlib.sha256(raw).hexdigest()
        assert line.text == raw.decode().splitlines()[line.line - 1]

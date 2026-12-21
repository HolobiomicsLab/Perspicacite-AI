"""Regression cases for Markdown embedded inside generated ASB records."""

from pathlib import Path

from perspicacite.pipeline.asb.collection_parser import parse_v3_skill


def _leaf(root: Path, body: str):
    (root / "collection.yaml").write_text("version: 3\nskills: [example]\n")
    (root / "skills_index.json").write_text('[{"slug":"example","dois":["10.1234/abc"]}]')
    leaf = root / "leaves" / "example" / "SKILL.md"
    leaf.parent.mkdir(parents=True)
    leaf.write_text(
        "---\nname: example\nprovenance:\n  source_papers: [{doi: 10.1234/abc}]\n---\n" + body
    )
    return parse_v3_skill(root, "example")


def test_nested_fences_in_wrapped_examples_end_before_evaluation(tmp_path):
    skill = _leaf(
        tmp_path,
        """## Examples
```
```python
## Evaluation signals
- Example only
```
```

## Evaluation signals
- Count matches.
## Limitations
- Exclude blanks.
""",
    )
    assert [line.text for line in skill.evaluation_signals] == ["- Count matches."]


def test_multiline_evidence_can_quote_fences_and_markdown_headings(tmp_path):
    skill = _leaf(
        tmp_path,
        """## Evidence
- [readme] Documentation: "Example
## Evaluation signals
```sh
echo 42
```"
- [methods] Other evidence: [evidence span withheld — anchor status: not_found]
""",
    )
    assert skill.evaluation_signals == []
    assert [line.line for line in skill.evidence] == list(range(7, 13))
    assert skill.evidence[-1].withheld

"""Public search must support offline use. The optional handoff remains a draft."""

import json

import pytest
from click.testing import CliRunner

from perspicacite.asb import asb
from perspicacite.curation.asb_review import review_criteria
from perspicacite.curation.cycle import Article


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "v3"
    d = root / "leaves" / "filter"
    d.mkdir(parents=True)
    (root / "collection.yaml").write_text("version: 3\nskills: [filter]\n")
    (root / "CITATION.cff").write_text("doi: 10.5281/zenodo.111\nlicense: CC-BY-4.0\n")
    (root / "skills_index.json").write_text(
        json.dumps([{"slug": "filter", "name": "filter", "dois": ["10.1000/a"]}])
    )
    (d / "SKILL.md").write_text(
        "---\nname: filter\ndescription: Check filter precision\nlicense: CC-BY-4.0\nprovenance:\n  source_papers:\n  - doi: 10.1000/a\nmetadata:\n  license_tier: open\n---\n## Evaluation signals\n- Precision 0.81 on test spectra\n"
    )
    return root


def test_cli_source_and_question(tree, tmp_path):
    cq = tmp_path / "qs.json"
    cq.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "status": "validated_by_astra",
                    "question": "precision",
                    "answer": "SECRET",
                }
            ]
        )
    )
    args = ["search", str(tree), "--questions", str(cq), "--id", "q1"]
    result = CliRunner().invoke(asb, args)
    assert result.exit_code == 0, result.exception
    assert "SECRET" not in result.output
    assert json.loads(result.output)["hits"][0]["criterion"]["line"] == 12
    assert CliRunner().invoke(asb, args[:-1] + ["x"]).exit_code != 0
    assert CliRunner().invoke(asb, args + ["--doi", "10.1000/a"]).exit_code != 0


def test_draft_binds_criterion_to_collection_not_cited_article(tree):
    pytest.importorskip("indicium")
    pytest.importorskip("scriptorium")
    a = Article(
        case_id="id",
        doi="10.1000/a",
        wave="T0",
        version="v1",
        sha256="a" * 64,
        license_id="CC-BY-4.0",
        passages={"p": "Precision 0.81 on test spectra"},
    )
    b = a.model_copy(
        update={
            "version": "v2",
            "sha256": "b" * 64,
            "wave": "T1",
            "passages": {"p": "Precision 0.18 on test spectra"},
        }
    )
    item = ("filter", 12, a, b)
    result = review_criteria(tree, [item])
    doc = result["envelope"]["document"]
    assert doc["evidences"][0]["of_source"]["doi"] == "10.5281/zenodo.111"
    assert result["checks"][0]["doi"] == "10.1000/a"
    assert result["scriptorium"]["candidates"][0]["validation_state"] == "Unverified"
    with pytest.raises(ValueError):
        review_criteria(tree, [item, item])
    with pytest.raises(ValueError):
        review_criteria(tree, [("filter", 13, a, b)])

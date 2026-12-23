"""Do not introduce a reference-number mismatch at punctuation boundaries."""

from perspicacite.rag.agentic.orchestrator import AgenticOrchestrator


def test_adjacent_sources_and_colon_remain_numbered():
    answer = "As reported [2][3]: result [4]: 15 ppm."
    papers = [{"title": str(i)} for i in range(1, 5)]
    cleaned, index = AgenticOrchestrator._verify_citations(answer, papers)
    cited = {row["index"] for row in index["cited"]}
    assert cited == {2, 3, 4}
    text, _ = AgenticOrchestrator._compact_citations(cleaned, papers, cited)
    assert text == "As reported [1][2]: result [3]: 15 ppm."


def test_invalid_marker_does_not_change_table_alignment_or_code():
    text = "Data [99] are given in [1].\n\n    a    b\n    2    5\n\nUse `x[42]  +  y`."
    cleaned, _ = AgenticOrchestrator._verify_citations(text, [{"title": "Experiment"}])
    assert cleaned == text.replace(" [99]", "")

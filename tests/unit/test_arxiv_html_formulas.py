"""An arXiv HTML formula is read once, as LaTeX."""

import httpx
import pytest

from perspicacite.pipeline.download import arxiv

PAGE = (
    "<html><head><title>T</title></head><body><article><h2>1 Results</h2><p>Recall is modest: by "
    '<math alttext="k=5"><semantics><mrow><mi>k</mi><mo>=</mo><mn>5</mn></mrow>'
    '<annotation encoding="application/x-tex">k=5</annotation></semantics></math>'
    ", we recover 60% of the papers.</p><p>" + "More text. " * 100 + "</p></article></body></html>"
)


@pytest.mark.asyncio
async def test_a_formula_is_not_repeated():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=PAGE))
    async with httpx.AsyncClient(transport=transport) as client:
        text, sections, _ = await arxiv.fetch_arxiv_html("2401.00001", http_client=client)
    assert "".join(text.split()).count("k=5") == 1
    assert "\n".join(sections.values()).count("k=5") == 1

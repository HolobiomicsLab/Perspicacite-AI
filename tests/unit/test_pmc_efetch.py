"""PMC efetch JATS fallback for PMCIDs outside the OA bulk subset.

Author manuscripts and other "restricted-by pmc" articles are in PMC but not
in the OA Open Data S3 bucket, so the S3 XML/text URLs 404. NCBI efetch still
serves the full JATS for individual retrieval; the pipeline must fall back to
it before giving up.
"""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from perspicacite.pipeline.download import pmc

# Minimal JATS that the existing extractors can parse: an abstract, one body
# section with >200 chars of text, and one reference.
_EFETCH_JATS = (
    b'<?xml version="1.0"?><pmc-articleset><article>'
    b"<front><article-meta><abstract><p>Short abstract.</p></abstract>"
    b"</article-meta></front>"
    b"<body><sec><title>Introduction</title><p>" + (b"content " * 60) + b"</p></sec></body>"
    b"<back><ref-list><ref id=\"R1\"><mixed-citation>"
    b"Doe J. A cited work. Journal 2020.</mixed-citation></ref></ref-list></back>"
    b"</article></pmc-articleset>"
)


@pytest.mark.asyncio
async def test_efetch_fallback_used_when_s3_oa_misses(tmp_path, monkeypatch):
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    s3_xml_miss = Mock(status_code=404, content=b"", text="")
    s3_txt_miss = Mock(status_code=404, content=b"", text="")
    efetch_hit = Mock(status_code=200, content=_EFETCH_JATS, text=_EFETCH_JATS.decode())

    client = AsyncMock()
    client.get = AsyncMock(side_effect=[s3_xml_miss, s3_txt_miss, efetch_hit])

    with patch.object(pmc, "_resolve_pmcid", AsyncMock(return_value="PMC11042918")):
        text, _sections = await pmc.get_fulltext_from_pmc("10.1038/x", http_client=client)

    assert text is not None and len(text) > 200
    assert client.get.call_count == 3
    efetch_url = client.get.call_args_list[2].args[0]
    assert "efetch.fcgi" in efetch_url
    assert "id=11042918" in efetch_url


@pytest.mark.asyncio
async def test_efetch_not_called_when_s3_xml_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    s3_xml_hit = Mock(status_code=200, content=_EFETCH_JATS, text=_EFETCH_JATS.decode())

    client = AsyncMock()
    client.get = AsyncMock(side_effect=[s3_xml_hit])

    with patch.object(pmc, "_resolve_pmcid", AsyncMock(return_value="PMC11042918")):
        text, _ = await pmc.get_fulltext_from_pmc("10.1038/x", http_client=client)

    assert text is not None and len(text) > 200
    # S3 XML hit on first call: no S3-txt, no efetch.
    assert client.get.call_count == 1


@pytest.mark.asyncio
async def test_pmc_route_runs_when_discovery_finds_no_pmcid(tmp_path):
    """Regression: the structured PMC route must run even when discovery
    (OpenAlex/Unpaywall) returns pmcid=None. get_fulltext_from_pmc resolves
    its own PMCID via Europe PMC, so gating on discovery's PMCID silently
    skipped papers that are in PMC but unindexed by OpenAlex (e.g. the CRISPRi
    paper 10.1038/s41587-022-01531-8 → PMC11042918).
    """
    from unittest.mock import patch

    from perspicacite.pipeline.download import unified
    from perspicacite.pipeline.download.base import PaperDiscovery

    disc = PaperDiscovery(doi="10.1038/x", title="T", pmcid=None, is_oa=True)
    pmc_text = "Full text resolved via PMC self-resolution. " * 20

    with (
        patch(
            "perspicacite.pipeline.download.unified.discover_paper_sources",
            new_callable=AsyncMock,
            return_value=disc,
        ),
        patch(
            "perspicacite.pipeline.download.unified.get_fulltext_from_pmc",
            new_callable=AsyncMock,
            return_value=(pmc_text, {"Introduction": "intro"}),
        ) as mock_pmc,
        patch("perspicacite.pipeline.download.discovery._CACHE_DIR", tmp_path),
    ):
        result = await unified.retrieve_paper_content("10.1038/x", http_client=AsyncMock())

    mock_pmc.assert_awaited_once()
    assert result.success is True
    assert result.content_source == "pmc"


# ── records without the article ───────────────────────────────────────────

_NOTICE_BODY = b"<body><sec><title>Full Text Availability</title><p>Not archived here.</p></sec></body>"
_PLAIN_RECORD = "\nJOURNAL INFORMATION\n====\nmedRxiv\n\n====\nAbstract\n\n" + "abstract " * 80


def _front_only_jats(body: bytes) -> bytes:
    """JATS of a record that holds the abstract and, at most, a notice."""
    abstract = b"<abstract><p>" + b"abstract " * 80 + b"</p></abstract>"
    return (
        b"<article><front><article-meta>" + abstract + b"</article-meta></front>" + body
        + b"</article>"
    )


def _reply(status: int, content: bytes = b"") -> Mock:
    return Mock(status_code=status, content=content, text=content.decode())


async def _fetch(client: AsyncMock) -> tuple[str | None, dict[str, str] | None]:
    with patch.object(pmc, "_resolve_pmcid", AsyncMock(return_value="PMC13640821")):
        return await pmc.get_fulltext_from_pmc("10.64898/x", http_client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"", _NOTICE_BODY], ids=["no-body", "notice-only"])
async def test_a_record_with_only_the_abstract_is_not_a_full_text(tmp_path, monkeypatch, body):
    """PMC keeps only the abstract of many preprints; its plain text is no article."""
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    record = _front_only_jats(body)

    def answer(url: str, **_: object) -> Mock:
        return _reply(200, _PLAIN_RECORD.encode() if url.endswith(".txt") else record)

    client = AsyncMock()
    client.get = AsyncMock(side_effect=answer)

    assert await _fetch(client) == (None, None)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_a_later_version_with_the_article_is_still_found(tmp_path, monkeypatch):
    """The first version holds the abstract; efetch serves the current one."""
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    client = AsyncMock()
    client.get = AsyncMock(
        side_effect=[_reply(200, _front_only_jats(_NOTICE_BODY)), _reply(200, _EFETCH_JATS)]
    )

    text, _ = await _fetch(client)

    assert text is not None and text.count("content") == 60


@pytest.mark.asyncio
async def test_plain_text_still_serves_when_the_xml_is_out_of_reach(tmp_path, monkeypatch):
    """Without the XML nothing says the article is missing, and nothing is cached."""
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    client = AsyncMock()
    client.get = AsyncMock(side_effect=[_reply(404), _reply(200, _PLAIN_RECORD.encode())])

    text, sections = await _fetch(client)

    assert text is not None and sections is None
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_plain_text_cached_by_an_earlier_version_is_checked_again(tmp_path, monkeypatch):
    """An abstract stored as an article must not come back from the cache."""
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    (tmp_path / "PMC13640821.txt").write_text(_PLAIN_RECORD, encoding="utf-8")
    client = AsyncMock()
    client.get = AsyncMock(side_effect=[_reply(200, _EFETCH_JATS)])

    text, _ = await _fetch(client)

    assert text is not None and "JOURNAL INFORMATION" not in text


@pytest.mark.asyncio
async def test_the_cache_keeps_the_xml_and_ignores_the_text_of_earlier_versions(
    tmp_path, monkeypatch
):
    """Text kept on disk outlives the fault that glued its tables; the XML does not carry it."""
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    glued = tmp_path / "PMC13640821.txt"
    glued.write_text("glued 1234 " * 60, encoding="utf-8")
    client = AsyncMock()
    client.get = AsyncMock(side_effect=[_reply(200, _EFETCH_JATS)])

    first = await _fetch(client)
    second = await _fetch(client)

    assert first == second and first[0].count("content") == 60
    assert client.get.call_count == 1
    assert glued.exists(), "files of earlier versions are left alone"


@pytest.mark.asyncio
async def test_a_damaged_cache_file_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    (tmp_path / "PMC13640821.xml.gz").write_bytes(b"not a gzip file")
    client = AsyncMock()
    client.get = AsyncMock(side_effect=[_reply(200, _EFETCH_JATS)])

    text, _ = await _fetch(client)

    assert text is not None
    assert pmc._read_cache("PMC13640821")[0] == text


def test_titles_and_table_cells_are_not_glued_to_what_follows():
    from perspicacite.pipeline.download import pmc

    xml = (
        "<article><body><sec><label>2</label><title>Annotation</title><p>The number of analytes was "
        "similar.</p><table-wrap><label>Table 1</label><caption><title>Rates</title><p>By lab.</p>"
        "</caption><table><tr><th>Lab</th><th>Found</th><th>Missed</th></tr><tr><td>A</td><td>12</td>"
        "<td>34</td></tr></table></table-wrap><p>" + "More text here. " * 20 + "</p></sec></body></article>"
    )
    text = pmc._extract_text_from_xml(xml.encode())
    assert "Annotation\n\nThe number of analytes" in text
    assert "Rates\n\nBy lab." in text
    assert "Lab | Found | Missed ||\nA | 12 | 34 ||" in text
    assert "1234" not in text and "2 Annotation" in text

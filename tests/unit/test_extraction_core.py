"""Tests for src/perspicacite/pipeline/extraction.py."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from perspicacite.pipeline.extraction import (
    Passage,
    UnreadableAnswerError,
    classify_license_tier,
    extract_structured,
    handle_quote_for_license,
)


def _llm(json_str: str):
    client = AsyncMock()
    client.complete = AsyncMock(return_value=json_str)
    return client


def test_classify_license_tier():
    assert classify_license_tier("CC-BY") == "A"
    assert classify_license_tier("MIT") == "A"
    assert classify_license_tier("CC0") == "A"
    assert classify_license_tier("CC-BY-NC") == "B"
    assert classify_license_tier("CC-BY-ND") == "B"
    assert classify_license_tier("all rights reserved") == "C"
    assert classify_license_tier(None) == "C"
    assert classify_license_tier("") == "C"


def test_handle_quote_for_license_tier_a_keeps_verbatim():
    out = handle_quote_for_license("hello world", license_id="CC-BY")
    assert out == "hello world"


def test_handle_quote_for_license_tier_b_short_keeps():
    short = "x" * 250
    out = handle_quote_for_license(short, license_id="CC-BY-NC")
    assert out == short


def test_handle_quote_for_license_tier_b_long_paraphrases():
    long = "y" * 350
    out = handle_quote_for_license(
        long, license_id="CC-BY-NC",
        paraphraser=lambda s: f"PARAPHRASED:{s[:5]}",
    )
    assert out == "PARAPHRASED:yyyyy"


def test_handle_quote_for_license_tier_c_paraphrases():
    out = handle_quote_for_license(
        "secret text", license_id=None,
        paraphraser=lambda s: f"P:{s}",
    )
    assert out == "P:secret text"


def test_handle_quote_for_license_tier_c_no_paraphraser_drops():
    out = handle_quote_for_license("secret", license_id=None, paraphraser=None)
    assert out is None


async def test_extract_structured_happy_path():
    llm = _llm('[{"name":"temp","typical":"37","units":"C"}]')
    schema = {"type": "array"}
    passages = [Passage(text="grew at 37 C", source_doi="10/a", license_id="CC-BY")]

    out = await extract_structured(
        llm_client=llm,
        passages=passages,
        prompt_template="Extract {what}",
        schema=schema,
        what="parameters",
        dedup_key=lambda r: (r.get("name"), r.get("units")),
    )

    assert out == [{"name": "temp", "typical": "37", "units": "C"}]
    llm.complete.assert_awaited_once()


async def test_extract_structured_dedups():
    llm = _llm(
        '[{"name":"temp","units":"C"},{"name":"temp","units":"C"},{"name":"pH","units":""}]'
    )
    out = await extract_structured(
        llm_client=llm,
        passages=[Passage(text="x", source_doi="d", license_id="CC-BY")],
        prompt_template="x",
        schema={},
        what="p",
        dedup_key=lambda r: (r.get("name"), r.get("units")),
    )
    assert [r["name"] for r in out] == ["temp", "pH"]


async def test_extract_structured_invalid_json_returns_empty_with_warning():
    llm = _llm("not json at all {{{")
    out = await extract_structured(
        llm_client=llm,
        passages=[Passage(text="x", source_doi="d", license_id="CC-BY")],
        prompt_template="x",
        schema={},
        what="p",
        dedup_key=lambda r: tuple(r.items()),
    )
    assert out == []


async def test_extract_structured_empty_passages_returns_empty():
    llm = AsyncMock()
    llm.complete = AsyncMock()
    out = await extract_structured(
        llm_client=llm,
        passages=[],
        prompt_template="x",
        schema={},
        what="p",
        dedup_key=lambda r: tuple(r.items()),
    )
    assert out == []
    llm.complete.assert_not_awaited()


async def test_the_records_before_a_cut_are_kept():
    llm = _llm('Here is the list: [{"name":"temp","units":"C"},{"name":"pH","uni')
    out = await _extract(llm, n_passages=1)
    assert out == [{"name": "temp", "units": "C"}]
    assert out.failures == []


@pytest.mark.parametrize("answer", ["", "I found no parameter.", '{"name": "temp"}'])
async def test_an_answer_without_a_list_is_a_failure(answer):
    out = await _extract(_llm(answer), n_passages=1)
    assert out == []
    assert [type(e) for e in out.failures] == [UnreadableAnswerError]


async def test_an_empty_list_is_an_answer():
    out = await _extract(_llm("[]"), n_passages=1)
    assert (out, out.failures, out.successful_batches) == ([], [], 1)


async def test_passages_are_read_in_small_groups_and_a_failed_group_hides_no_other():
    """Eight passages in one call gave a list longer than the answer limit."""

    async def complete(messages, **options):
        text = messages[0]["content"]
        if "passage 3" in text:
            raise RuntimeError("refused")
        return '[{"name": "%s"}]' % ("first" if "passage 0" in text else "last")

    out = await _extract(SimpleNamespace(complete=complete), n_passages=7)
    assert [r["name"] for r in out] == ["first", "last"]
    assert (out.batch_count, out.successful_batches, len(out.failures)) == (3, 2, 1)


async def test_what_is_read_before_the_time_limit_is_kept():
    """A fifth group waits for the first four. The limit ended all of them, with their records."""

    async def complete(messages, **options):
        slow = "passage 0" not in messages[0]["content"]
        await asyncio.sleep(30 if slow else 0)
        return '[{"name": "first"}]'

    out = await _extract(SimpleNamespace(complete=complete), n_passages=15, time_limit_s=0.2)
    assert out == [{"name": "first"}]
    assert (out.batch_count, out.successful_batches) == (5, 1)
    assert [type(e) for e in out.failures] == [TimeoutError] * 4


async def _extract(llm, n_passages, **options):
    return await extract_structured(
        llm_client=llm,
        passages=[Passage(text=f"passage {i}", source_doi="d") for i in range(n_passages)],
        prompt_template="x",
        schema={},
        what="p",
        dedup_key=lambda r: r.get("name"),
        **options,
    )

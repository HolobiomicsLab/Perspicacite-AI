"""The article on its publisher's page, opened in Chrome with the reader's cookies."""

import asyncio
import json
import time

import httpx
import pytest

from perspicacite.browser import BrowserUnavailableError
from perspicacite.pipeline.download import publisher_page, unified
from perspicacite.pipeline.download.base import has_full_text
from perspicacite.pipeline.download.cookies import BROWSER_LINE
from perspicacite.pipeline.download.publisher_page import article_text
from tests.unit.browser_harness import browser_showing
from tests.unit.paper_pipeline_harness import full_discovery, install_offline_routes

DOI = "10.1126/science.test1"
OTHER_DOI = "10.1126/science.test2"
SENTENCES = "The film was grown in vacuum. Its thickness was read twice. "
PARAGRAPH = f"<p>{SENTENCES * 10}</p>"
REFERENCES = "<h2>References and Notes</h2>" + f"<p>{SENTENCES * 60}</p>" * 5
AROUND = "<nav>Sign in</nav><h2>We value your privacy</h2>" + f"<p>{SENTENCES * 60}</p>" * 5
ABSTRACT_PAGE = f"""<html><body>{AROUND}<main><h1>A title</h1><h2>Abstract</h2>{PARAGRAPH}
    {REFERENCES}<h2>Information &amp; Authors</h2><h3>Affiliations</h3>{PARAGRAPH * 20}
    </main></body></html>"""
ARTICLE_PAGE = f"""<html><body>{AROUND}<main><p>Share</p>
    <div id="article"><h2>Abstract</h2>{PARAGRAPH}<h2>Results</h2>{PARAGRAPH * 20}{REFERENCES}</div>
    <h2>Recommended articles</h2>{PARAGRAPH}</main></body></html>"""
WALL = "<html><head><script src='/cdn-cgi/challenge-platform/x.js'></script></head></html>"
OLD_BROWSER = "Mozilla/5.0 (Macintosh) Chrome/158.0.0.0 Safari/537.36"
A_YEAR_S = 365 * 86_400
real_sleep = asyncio.sleep


@pytest.fixture
def cookie_file(tmp_path):
    """Live cookies of Science and ScienceDirect, one expired, and one of another site."""
    live, past = int(time.time()) + A_YEAR_S, int(time.time()) - A_YEAR_S
    rows = [
        (".science.org", "TRUE", "/", "TRUE", live, "session", "science-session"),
        (".science.org", "TRUE", "/", "TRUE", past, "old", "expired"),
        ("www.sciencedirect.com", "FALSE", "/", "TRUE", live, "sd", "sd-session"),
        (".bank.test", "TRUE", "/", "TRUE", live, "bank", "not-for-publishers"),
    ]
    path = tmp_path / "cookies.txt"
    path.write_text(
        "# Netscape HTTP Cookie File\n"
        + "".join("\t".join(map(str, row)) + "\n" for row in rows)
        + f"{BROWSER_LINE}{OLD_BROWSER}\n"
    )
    return path


@pytest.fixture
def read(monkeypatch, tmp_path, cookie_file):
    """Retrieve a paper that no other route gives; returns the function that does it."""
    waits = []

    async def _no_wait(seconds):
        waits.append(seconds)

    async def _redirect(_client, url, **_kwargs):
        doi = url.removeprefix("https://doi.org/")
        address = f"https://www.science.org/doi/{doi}"
        if doi.startswith("10.1016/"):
            address = "https://linkinghub.elsevier.com/retrieve/pii/S0031942223002479"
        return httpx.Response(302, headers={"location": address})

    async def _read(doi=DOI, *, pages=5, cookies=cookie_file, **options):
        install_offline_routes(monkeypatch, tmp_path, full_discovery(doi))
        return await unified.retrieve_paper_content(
            doi,
            http_client=object(),
            cookies_path=cookies and str(cookies),
            browser_pages_per_day=pages,
            **options,
        )

    monkeypatch.setattr(publisher_page.asyncio, "sleep", _no_wait)
    monkeypatch.setattr(publisher_page, "polite_get", _redirect)
    monkeypatch.setattr(publisher_page, "_last_articles", {})
    _read.waits = waits
    return _read


@pytest.fixture
def chrome(monkeypatch):
    """Install a browser that shows the given page; returns what it was asked."""

    def show(html=ARTICLE_PAGE, status=200):
        browser = browser_showing(html, status)
        monkeypatch.setattr(publisher_page, "open_browser", browser)
        return browser

    return show


def outcome(result):
    """What the attempts say of the publisher's page, without its address."""
    return [
        {key: value for key, value in attempt.items() if key not in ("source", "url")}
        for attempt in result.attempts
        if attempt["source"] == "publisher_page"
    ]


class TestArticleText:
    def test_the_article_without_what_surrounds_it(self):
        text = article_text(ARTICLE_PAGE)
        assert text.startswith("Abstract\n\nThe film was grown in vacuum.")
        assert "Results" in text and "References and Notes" in text
        for around in ("Sign in", "privacy", "Share", "Recommended"):
            assert around not in text

    def test_a_page_with_long_lists_but_no_article(self):
        """Science shows the references and the authors, 23,000 characters, to every visitor."""
        assert len(ABSTRACT_PAGE) > 40_000
        assert article_text(ABSTRACT_PAGE) is None

    def test_an_empty_page(self):
        assert article_text("") is None


async def test_the_page_gives_the_full_text(read, chrome):
    browser = chrome()
    result = await read()
    assert result.success and has_full_text(result.content_type)
    assert result.content_source == "publisher_page"
    assert result.full_text == article_text(ARTICLE_PAGE)
    assert browser.visited == [f"https://www.science.org/doi/{DOI}"]


@pytest.mark.parametrize("settings", [{"pages": 0}, {"cookies": None}])
async def test_no_page_is_opened_without_the_setting_and_the_cookies(read, chrome, settings):
    browser = chrome()
    result = await read(**settings)
    assert result.content_type == "abstract"
    assert browser.visited == [] and outcome(result) == []


async def test_the_browser_gets_the_cookies_of_that_publisher_only(read, chrome):
    browser = chrome()
    await read()
    assert [cookie["value"] for cookie in browser.cookies] == ["science-session"]
    assert browser.user_agents == [OLD_BROWSER]
    assert browser.installed_only == [True]


async def test_an_elsevier_article_is_read_on_sciencedirect(read, chrome):
    browser = chrome()
    result = await read("10.1016/j.test.2023.1")
    assert result.content_source == "publisher_page"
    assert browser.visited == [
        "https://www.sciencedirect.com/science/article/pii/S0031942223002479"
    ]
    assert [cookie["name"] for cookie in browser.cookies] == ["sd"]


async def test_a_publisher_out_of_the_allowed_domains_is_left_alone(read, chrome):
    browser = chrome()
    result = await read(cookie_domains=["wiley.com"])
    assert browser.visited == []
    assert outcome(result) == [{"status": "skip", "reason": "no_cookies"}]
    assert (await read(cookie_domains=["science.org"])).content_source == "publisher_page"


async def test_a_page_without_the_article_leaves_the_abstract(read, chrome):
    chrome(ABSTRACT_PAGE)
    result = await read()
    assert result.content_type == "abstract"
    assert outcome(result) == [{"status": "miss"}]


@pytest.mark.parametrize(
    ("page", "status", "seen"),
    [
        (ARTICLE_PAGE, 403, {"status": "blocked", "http_status": 403}),
        (WALL, 200, {"status": "blocked", "marker": "cloudflare_challenge"}),
    ],
)
async def test_a_refusal_closes_the_publisher_until_new_cookies(
    read, chrome, cookie_file, page, status, seen
):
    refusing = chrome(page, status)
    assert outcome(await read()) == [seen]
    result = await read(OTHER_DOI)
    assert outcome(result) == [{"status": "skip", "reason": "refused_recently"}]
    assert len(refusing.visited) == 1

    cookie_file.write_text(cookie_file.read_text())
    cookie_file.touch()
    chrome()
    assert (await read(OTHER_DOI)).content_source == "publisher_page"


async def test_the_daily_allowance_is_for_each_publisher(read, chrome, tmp_path):
    browser = chrome()
    assert (await read(pages=1)).content_source == "publisher_page"
    result = await read(OTHER_DOI, pages=1)
    assert outcome(result) == [{"status": "skip", "reason": "daily_limit"}]
    assert (await read("10.1016/j.test.2023.1", pages=1)).content_source == "publisher_page"
    assert len(browser.visited) == 2

    # The count is in a file, so a restart keeps it; a day later the page is free again.
    count = tmp_path / "publisher_pages.json"
    visits = json.loads(count.read_text())
    visits["science.org"]["opened"] = [time.time() - 86_401]
    count.write_text(json.dumps(visits))
    assert (await read(OTHER_DOI, pages=1)).content_source == "publisher_page"


async def test_the_same_article_again_opens_no_page(read, chrome):
    browser = chrome()
    first = await read(pages=1)
    second = await read(pages=1)
    assert second.full_text == first.full_text
    assert len(browser.visited) == 1


async def test_one_page_at_a_time_and_far_apart(read, chrome, monkeypatch):
    chrome()
    open_now, most = 0, 0
    read_page = publisher_page._read_page

    async def _counting(*args):
        nonlocal open_now, most
        open_now += 1
        most = max(most, open_now)
        await real_sleep(0.01)
        result = await read_page(*args)
        open_now -= 1
        return result

    monkeypatch.setattr(publisher_page, "_read_page", _counting)
    await asyncio.gather(read(DOI), read(OTHER_DOI), read("10.1016/j.test.2023.1"))
    assert most == 1
    assert [round(wait) for wait in read.waits if wait > 10] == [20, 20]


async def test_without_a_browser_the_abstract_remains_and_no_page_counts(
    read, monkeypatch, tmp_path
):
    def _missing(**_):
        raise BrowserUnavailableError("there is no browser\nlong log")

    monkeypatch.setattr(publisher_page, "open_browser", _missing)
    result = await read()
    assert result.content_type == "abstract"
    assert outcome(result) == [{"status": "error", "error": "there is no browser"}]
    assert not (tmp_path / "publisher_pages.json").exists()

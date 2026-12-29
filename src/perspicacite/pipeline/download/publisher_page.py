"""Read a subscriber's article on its own page, in the installed Google Chrome.

Some publishers answer a program with a page that stops robots, and a browser that carries the
reader's cookies with the article. When no other route gave the full text, this one opens that
page. It never tries to pass a wall, and it keeps the pace of a reader, because mass downloading
can cost an institution its access: one page at a time, so many a day for each publisher, and none
from a publisher that refused, until its cookies are renewed or a day has passed.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit
from weakref import WeakKeyDictionary

import httpx
from bs4 import BeautifulSoup

from perspicacite.browser import open_browser
from perspicacite.logging import get_logger

from . import discovery
from .cookies import build_cookie_jar, chrome_name
from .interstitial import interstitial_marker
from .rate_limit import RateLimited, host_key_for_url, polite_get

if TYPE_CHECKING:
    from collections.abc import Iterator, MutableMapping
    from http.cookiejar import CookieJar

    from bs4 import Tag

logger = get_logger("perspicacite.pipeline.download.publisher_page")

ROUTE_PUBLISHER_PAGE = "publisher_page"

_DAY_S = 86_400.0
_SECONDS_BETWEEN_PAGES = 20.0
_OPENING_TIMEOUT_MS = 30_000
# A page that builds itself by script is read again after each wait, until its text stays the same.
_READING_WAITS_S = (1.0, 1.0, 1.0, 2.0, 3.0)
_REFUSALS = frozenset({401, 403, 429})
_LAST_ARTICLES_KEPT = 50

# Elsevier registers its DOIs at a relay, which opens the site of the journal by script.
_ELSEVIER_RELAY = re.compile(r"^https?://linkinghub\.elsevier\.com/retrieve/pii/", re.IGNORECASE)
_SCIENCEDIRECT_ARTICLE = "https://www.sciencedirect.com/science/article/pii/"

_HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
_BLOCKS = [
    *_HEADINGS, "p", "div", "section", "article", "main", "header", "form", "ul", "ol", "li",
    "dl", "dt", "dd", "table", "tr", "td", "th", "caption", "figure", "figcaption",
    "blockquote", "pre",
]  # fmt: skip
_AROUND_THE_ARTICLE = ["script", "style", "noscript", "template", "nav", "aside", "footer"]
_PARAGRAPH_CHARS = 300
_NEW_SENTENCE = re.compile(r"[a-z0-9)\]%]\. [A-Z]")
# On the pages measured on 2026-12-29, the paragraphs of the article made 24,000 characters or
# more with access to it, and 2,100 at most without.
_ARTICLE_CHARS = 8_000
# Headings of what a page shows to every visitor, at length: it says nothing of the access.
_SHOWN_TO_ALL = re.compile(
    r"references|bibliography|literature cited|^notes|authors?\b|affiliations?|information"
    r"|supplement|supporting|acknowledg|funding|extended data|^figures?$|snippets|cited by"
    r"|citing|recommended|related|similar|letters|comments|metrics|permissions"
    r"|cookie|consent|privacy",
    re.IGNORECASE,
)

# A lock belongs to an event loop, so each loop has its own.
_turns: MutableMapping[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
# The last articles read, so that a second question about one of them opens no page.
_last_articles: dict[str, str] = {}


def _blocks(element: Tag) -> Iterator[tuple[Tag, str]]:
    """The innermost blocks of `element` that hold text, in reading order."""
    for block in element.find_all(_BLOCKS):
        text = "" if block.find(_BLOCKS) else " ".join(block.get_text(" ").split())
        if text:
            yield block, text


def _article_paragraphs(page: Tag) -> list[tuple[Tag, str]]:
    """The long paragraphs of `page`, without those that a publisher shows to every visitor."""
    paragraphs: list[tuple[Tag, str]] = []
    above: list[tuple[int, str]] = []  # the headings that the block sits under
    for block, text in _blocks(page):
        if block.name in _HEADINGS:
            level = int(block.name[1])
            above = [*((n, title) for n, title in above if n < level), (level, text)]
        elif (
            len(text) >= _PARAGRAPH_CHARS
            and _NEW_SENTENCE.search(text)
            and not any(_SHOWN_TO_ALL.search(title) for _, title in above)
        ):
            paragraphs.append((block, text))
    return paragraphs


def article_text(html: str) -> str | None:
    """The text of an article page, a blank line between blocks, or None without the article.

    The article is there when its paragraphs are long enough together. The text is that of the
    smallest part of the page that holds them all, which leaves the menus out.
    """
    page = BeautifulSoup(html, "lxml")
    for part in page(_AROUND_THE_ARTICLE):
        part.decompose()
    paragraphs = _article_paragraphs(page)
    if sum(len(text) for _, text in paragraphs) < _ARTICLE_CHARS:
        return None
    around_the_last = {id(element) for element in paragraphs[-1][0].parents}
    article = next(part for part in paragraphs[0][0].parents if id(part) in around_the_last)
    return "\n\n".join(text for _, text in _blocks(article))


def _visits_path() -> Path:
    """File of the pages opened and the refusals met, beside the discovery cache.

    A restart of the program must not start the count of the day again.
    """
    return discovery._CACHE_DIR / "publisher_pages.json"


def _read_visits() -> dict[str, dict[str, Any]]:
    """What is known of each site, or {} when there is no readable file."""
    try:
        visits = json.loads(_visits_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return visits if isinstance(visits, dict) else {}


def _write_visits(visits: dict[str, dict[str, Any]]) -> None:
    """Replace the file in one step, so that a parallel reader never sees half of it."""
    path = _visits_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps(visits), encoding="utf-8")
    partial.replace(path)


def _opened_today(visit: dict[str, Any]) -> list[float]:
    """When the pages of the last 24 hours were opened."""
    return [at for at in visit.get("opened", []) if at > time.time() - _DAY_S]


def _obstacle(site: str, cookies_date: float, pages_per_day: int) -> str | None:
    """Why no page of `site` may be opened now, or None."""
    visit = _read_visits().get(site, {})
    refused_at = visit.get("refused_at", 0.0)
    if visit.get("refused_cookies") == cookies_date and refused_at > time.time() - _DAY_S:
        return "refused_recently"
    return "daily_limit" if len(_opened_today(visit)) >= pages_per_day else None


def _note_opening(site: str) -> None:
    """Count one page of `site`."""
    visits = _read_visits()
    visit = visits.setdefault(site, {})
    visit["opened"] = [*_opened_today(visit), time.time()]
    _write_visits(visits)


def _note_refusal(site: str, cookies_date: float) -> None:
    """Leave `site` alone for a day, or until a cookie file of another date."""
    visits = _read_visits()
    visits.setdefault(site, {}).update(refused_at=time.time(), refused_cookies=cookies_date)
    _write_visits(visits)


def _seconds_to_wait() -> float:
    """How long to wait before a page, whatever the publisher of the last one."""
    last = max((at for visit in _read_visits().values() for at in _opened_today(visit)), default=0)
    return min(_SECONDS_BETWEEN_PAGES, max(0.0, last + _SECONDS_BETWEEN_PAGES - time.time()))


def _remember(doi: str, text: str) -> None:
    """Keep the text of `doi`, and forget the oldest one kept when they are too many."""
    _last_articles[doi] = text
    if len(_last_articles) > _LAST_ARTICLES_KEPT:
        del _last_articles[next(iter(_last_articles))]


async def _article_url(doi: str, client: httpx.AsyncClient) -> str | None:
    """Where doi.org sends `doi`, asked without visiting the publisher."""
    try:
        answer = await polite_get(
            client, f"https://doi.org/{quote(doi, safe='/')}", follow_redirects=False
        )
    except (httpx.HTTPError, RateLimited):
        return None
    return _ELSEVIER_RELAY.sub(_SCIENCEDIRECT_ARTICLE, answer.headers.get("location", "")) or None


def _cookies_for(site: str, jar: CookieJar) -> list[dict[str, Any]]:
    """The live cookies of `site`, as Playwright takes them."""
    now = time.time()
    return [
        {
            "name": cookie.name,
            "value": cookie.value or "",
            "domain": cookie.domain,
            "path": cookie.path,
            "secure": bool(cookie.secure),
            "httpOnly": cookie.has_nonstandard_attr("HTTPOnly"),
            "expires": cookie.expires or -1,
        }
        for cookie in jar
        if host_key_for_url(f"https://{cookie.domain.lstrip('.')}") == site
        and (not cookie.expires or cookie.expires > now)
    ]


async def _read_page(
    browser: Any, url: str, cookies: list[dict[str, Any]], browser_name: str | None
) -> tuple[str | None, dict[str, Any]]:
    """Open `url` once. Returns the article, or None and what the page answered instead."""
    context = await browser.new_context(user_agent=browser_name or chrome_name(browser.version))
    await context.add_cookies(cookies)
    page = await context.new_page()
    answer = await page.goto(url, wait_until="domcontentloaded", timeout=_OPENING_TIMEOUT_MS)
    if answer is not None and answer.status >= httpx.codes.BAD_REQUEST:
        status = "blocked" if answer.status in _REFUSALS else "miss"
        return None, {"status": status, "http_status": answer.status}
    text = None
    for wait_s in _READING_WAITS_S:
        await asyncio.sleep(wait_s)
        html = await page.content()
        latest = await asyncio.to_thread(article_text, html)
        if latest and latest == text:
            break
        text = latest
        marker = None if text else interstitial_marker(page.url, "text/html", html.encode())
        if marker:
            return None, {"status": "blocked", "marker": marker}
    return (text, {}) if text else (None, {"status": "miss"})


async def _visit(
    url: str, jar: Any, cookies_date: float, pages_per_day: int
) -> tuple[str | None, dict[str, Any]]:
    """Open `url` when its turn comes, unless its publisher must be left alone."""
    site = host_key_for_url(url)
    cookies = _cookies_for(site, jar)
    if not cookies:
        return None, {"status": "skip", "reason": "no_cookies"}
    async with _turns.setdefault(asyncio.get_running_loop(), asyncio.Lock()):
        if reason := _obstacle(site, cookies_date, pages_per_day):
            return None, {"status": "skip", "reason": reason}
        await asyncio.sleep(_seconds_to_wait())
        async with open_browser(installed_only=True) as browser:
            _note_opening(site)
            text, trouble = await _read_page(browser, url, cookies, jar.browser_name)
        if trouble.get("status") == "blocked":
            _note_refusal(site, cookies_date)
    logger.info("publisher_page_opened", url=url, full_text=bool(text), **trouble)
    return text, {**trouble, "url": url} if trouble else {}


async def _find_and_visit(
    doi: str,
    client: httpx.AsyncClient,
    cookies_path: str,
    cookie_domains: list[str] | None,
    pages_per_day: int,
) -> tuple[str | None, dict[str, Any]]:
    """Find the page of `doi` and open it, when the cookies are for its publisher."""
    jar = build_cookie_jar(cookies_path)
    if jar is None:
        return None, {"status": "skip", "reason": "no_cookies"}
    url = await _article_url(doi, client)
    if url is None:
        return None, {"status": "skip", "reason": "no_address"}
    host = (urlsplit(url).hostname or "").lower()
    if cookie_domains and not any(domain.lower() in host for domain in cookie_domains):
        return None, {"status": "skip", "reason": "no_cookies"}
    cookies_date = Path(cookies_path).expanduser().stat().st_mtime
    return await _visit(url, jar, cookies_date, pages_per_day)


async def read_publisher_page(
    doi: str,
    *,
    client: httpx.AsyncClient,
    cookies_path: str,
    cookie_domains: list[str] | None,
    pages_per_day: int,
    attempts: list[dict[str, Any]],
) -> str | None:
    """The full text of `doi`, read on the page of its publisher with the reader's cookies.

    Nothing is opened unless the file at `cookies_path` holds live cookies of that publisher.
    `cookie_domains` limits the publishers, unless it is empty. Returns None without the article;
    what happened is then added to `attempts`.
    """
    if doi in _last_articles:
        return _last_articles[doi]
    try:
        text, trouble = await _find_and_visit(
            doi, client, cookies_path, cookie_domains, pages_per_day
        )
    except Exception as exc:
        text, trouble = None, {"status": "error", "error": str(exc).partition("\n")[0]}
    if text:
        _remember(doi, text)
    if trouble:
        attempts.append({"source": ROUTE_PUBLISHER_PAGE, **trouble})
    return text

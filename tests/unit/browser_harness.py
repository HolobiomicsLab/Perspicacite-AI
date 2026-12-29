"""A browser that shows one given page, so that the selectors of a provider meet real HTML."""

import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

from bs4 import BeautifulSoup


class _Element:
    """The Playwright calls that the providers make on an element."""

    def __init__(self, node):
        self._node = node

    async def query_selector_all(self, selector):
        return [_Element(node) for node in self._node.select(selector)]

    async def query_selector(self, selector):
        node = self._node.select_one(selector)
        return None if node is None else _Element(node)

    async def inner_text(self):
        return self._node.get_text()

    async def get_attribute(self, name):
        return self._node.get(name)


class _Page(_Element):
    def __init__(self, html, status, visited):
        super().__init__(BeautifulSoup(html, "lxml"))
        self._status = status
        self._visited = visited
        self.url = "about:blank"

    async def goto(self, url, **_):
        self.url = url
        self._visited.append(url)
        return SimpleNamespace(status=self._status, ok=200 <= self._status < 300)

    async def content(self):
        return str(self._node)


def browser_showing(html, status=200):
    """Stand in for ``open_browser``: whatever the address, the page is ``html``.

    It keeps what it was given: ``visited`` (addresses), ``cookies``, ``user_agents``, and
    ``installed_only``, one entry for each time it was opened.
    """
    visited, cookies, user_agents, installed = [], [], [], []

    async def new_context(*, user_agent=None, **_):
        user_agents.append(user_agent)
        return SimpleNamespace(
            new_page=AsyncMock(side_effect=lambda: _Page(html, status, visited)),
            add_cookies=AsyncMock(side_effect=cookies.extend),
        )

    @contextlib.asynccontextmanager
    async def open_browser(*, headless=True, installed_only=False):
        installed.append(installed_only)
        yield SimpleNamespace(new_context=new_context, version="159.0.8154.113")

    open_browser.visited = visited
    open_browser.cookies = cookies
    open_browser.user_agents = user_agents
    open_browser.installed_only = installed
    return open_browser

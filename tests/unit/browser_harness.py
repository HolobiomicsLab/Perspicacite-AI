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
    def __init__(self, html, status):
        super().__init__(BeautifulSoup(html, "lxml"))
        self._status = status

    async def goto(self, url, **_):
        return SimpleNamespace(status=self._status, ok=200 <= self._status < 300)

    async def content(self):
        return str(self._node)


def browser_showing(html, status=200):
    """Stand in for ``open_browser``: whatever the address, the page is ``html``."""
    context = SimpleNamespace(new_page=AsyncMock(return_value=_Page(html, status)))
    browser = SimpleNamespace(new_context=AsyncMock(return_value=context))

    @contextlib.asynccontextmanager
    async def open_browser(*, headless=True):
        yield browser

    return open_browser

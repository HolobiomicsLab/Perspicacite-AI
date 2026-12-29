"""Which browser is used: the one of the settings, else Google Chrome, else Chromium."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from perspicacite.browser import BrowserUnavailableError, open_browser
from perspicacite.config.credentials import set_active_config
from perspicacite.config.schema import Config

ADDRESS = "ws://127.0.0.1:9222/?token=test-browser-secret"


class FakeChromium:
    """Playwright's ``chromium``: notes how a browser was asked for, and gives itself."""

    def __init__(self, missing, is_reachable):
        self.missing = missing
        self.is_reachable = is_reachable
        self.asked = []
        self.is_closed = False

    async def launch(self, *, channel, headless):
        self.asked.append((channel, headless))
        if channel in self.missing:
            raise RuntimeError(f"Executable doesn't exist for {channel}\nRun playwright install")
        return self

    async def connect_over_cdp(self, address):
        self.asked.append(address)
        if not self.is_reachable:
            raise RuntimeError(f"connect ECONNREFUSED {address}")
        return self

    async def close(self):
        self.is_closed = True


@pytest.fixture
def playwright(monkeypatch):
    def install(missing=(), is_reachable=True):
        chromium = FakeChromium(missing, is_reachable)

        class Session:
            async def __aenter__(self):
                return SimpleNamespace(chromium=chromium)

            async def __aexit__(self, *_):
                return None

        module = ModuleType("playwright.async_api")
        module.async_playwright = Session
        monkeypatch.setitem(sys.modules, "playwright", ModuleType("playwright"))
        monkeypatch.setitem(sys.modules, "playwright.async_api", module)
        return chromium

    return install


async def test_the_installed_chrome_comes_first(playwright):
    chromium = playwright()
    async with open_browser(headless=False) as browser:
        assert browser is chromium
        assert not chromium.is_closed
    assert chromium.asked == [("chrome", False)]
    assert chromium.is_closed


async def test_chromium_replaces_a_missing_chrome(playwright):
    chromium = playwright(missing=["chrome"])
    async with open_browser():
        pass
    assert chromium.asked == [("chrome", True), ("chromium", True)]


async def test_without_any_browser_the_error_says_what_to_install(playwright):
    playwright(missing=["chrome", "chromium"])
    with pytest.raises(
        BrowserUnavailableError, match=r"Google Chrome.*playwright install chromium"
    ):
        async with open_browser():
            pass


async def test_without_playwright_the_error_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)
    with pytest.raises(BrowserUnavailableError, match="uv sync --extra browser"):
        async with open_browser():
            pass


@pytest.mark.parametrize("place", ["environment", "config.yml"])
async def test_the_browser_of_the_settings_replaces_chrome(playwright, monkeypatch, place):
    chromium = playwright()
    if place == "environment":
        monkeypatch.setenv("PERSPICACITE_BROWSER_ENDPOINT", ADDRESS)
    else:
        set_active_config(Config(keys={"browser_endpoint": ADDRESS}))
    async with open_browser():
        pass
    assert chromium.asked == [ADDRESS]
    assert chromium.is_closed


async def test_pages_opened_with_cookies_stay_in_the_installed_browser(playwright, monkeypatch):
    chromium = playwright()
    monkeypatch.setenv("PERSPICACITE_BROWSER_ENDPOINT", ADDRESS)
    async with open_browser(installed_only=True):
        pass
    assert chromium.asked == [("chrome", True)]


async def test_a_browser_of_the_settings_that_is_down_is_an_error(playwright, monkeypatch):
    """Chrome does not step in unseen, and the token of the address stays out of the message."""
    chromium = playwright(is_reachable=False)
    monkeypatch.setenv("PERSPICACITE_BROWSER_ENDPOINT", ADDRESS)
    with pytest.raises(BrowserUnavailableError, match=r"keys\.browser_endpoint") as raised:
        async with open_browser():
            pass
    assert chromium.asked == [ADDRESS]
    assert "test-browser-secret" not in str(raised.value)


async def test_the_browser_is_closed_when_the_search_fails(playwright):
    chromium = playwright()
    with pytest.raises(ValueError, match="unreadable"):
        async with open_browser():
            raise ValueError("unreadable page")
    assert chromium.is_closed

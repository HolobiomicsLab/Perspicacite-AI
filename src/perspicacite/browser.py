"""The browser behind the web search, Google Scholar, the title -> DOI lookup and article pages.

``keys.browser_endpoint`` names a browser that already runs, reached over the
Chrome DevTools Protocol. Without it, Google Chrome is started, or Playwright's
Chromium where Chrome is not installed.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from perspicacite.config.credentials import get_credential
from perspicacite.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = get_logger("perspicacite.browser")

# "chromium" is the full build. The light one that Playwright starts when no
# channel is given calls itself HeadlessChrome, and DuckDuckGo refuses it.
_CHANNELS = ("chrome", "chromium")
_INSTALL_BROWSER = "install Google Chrome or run `uv run playwright install chromium`"


class BrowserUnavailableError(RuntimeError):
    """There is no browser to use; the message says what to do."""


@contextlib.asynccontextmanager
async def open_browser(
    *, headless: bool = True, installed_only: bool = False
) -> AsyncIterator[Any]:
    """Give a Playwright browser for the length of the block, then close it.

    Args:
        headless: False shows the window, when the browser is started here.
        installed_only: True ignores ``keys.browser_endpoint``. For a page opened with the
            reader's cookies, which must not go to another program.

    Raises:
        BrowserUnavailableError: Playwright or the browser is missing, or the
            browser of the settings does not answer.
    """
    try:
        from playwright.async_api import async_playwright  # type: ignore[import-not-found]
    except ImportError:
        raise BrowserUnavailableError(
            "there is no browser on the server. "
            f"Run `uv sync --extra browser`, then {_INSTALL_BROWSER}"
        ) from None

    async with async_playwright() as playwright:
        endpoint = None if installed_only else get_credential("browser_endpoint")
        if endpoint:
            browser = await _connect(playwright.chromium, endpoint)
        else:
            browser = await _launch(playwright.chromium, headless)
        try:
            yield browser
        finally:
            with contextlib.suppress(Exception):
                await browser.close()


async def _connect(chromium: Any, endpoint: str) -> Any:
    """Reach the browser of the settings; Chrome never replaces it unseen."""
    try:
        return await chromium.connect_over_cdp(endpoint)
    except Exception as exc:
        logger.warning("browser_endpoint_unreachable", error=str(exc))
        raise BrowserUnavailableError(
            "the browser of keys.browser_endpoint does not answer. "
            "Start it, or empty the setting to use Google Chrome"
        ) from exc


async def _launch(chromium: Any, headless: bool) -> Any:
    """Start the first browser of ``_CHANNELS`` that is installed."""
    for channel in _CHANNELS:
        try:
            return await chromium.launch(channel=channel, headless=headless)
        except Exception as exc:
            logger.info("browser_not_started", channel=channel, error=str(exc))
    raise BrowserUnavailableError(f"no browser could be started: {_INSTALL_BROWSER}")

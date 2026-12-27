"""Read a web page, whichever name the site accepts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from perspicacite import __version__

if TYPE_CHECKING:
    import httpx

BROWSER_NAME = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
OWN_NAME = f"Perspicacite/{__version__} (+https://github.com/HolobiomicsLab/Perspicacite-AI)"
_REFUSED = frozenset({403, 429})


async def get_page(
    client: httpx.AsyncClient, url: str, *, accept: str = "*/*", **options: Any
) -> httpx.Response:
    """Ask for ``url`` as a browser, then under our own name when the site refuses.

    Publishers refuse a name they do not know, and Wikipedia a false browser. Raises
    ``httpx.HTTPStatusError`` when both are refused.
    """
    for name in (BROWSER_NAME, OWN_NAME):
        headers = {"User-Agent": name, "Accept": accept}
        response = await client.get(url, headers=headers, **options)
        if response.status_code not in _REFUSED:
            break
    response.raise_for_status()
    return response

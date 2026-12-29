"""The PDF of Wiley's site, asked with the reader's cookies."""

import time

import httpx
import pytest

from perspicacite.pipeline.download.cookies import BROWSER_LINE, build_cookie_jar
from perspicacite.pipeline.download.page_fetch import BROWSER_NAME
from perspicacite.pipeline.download.wiley import download_from_wiley_direct

PDF = b"%PDF-1.7 " + b"0" * 20_000
BROWSER = "Mozilla/5.0 (Macintosh) Chrome/159.0.0.0 Safari/537.36"


@pytest.mark.parametrize(
    ("line", "expected"), [(f"{BROWSER_LINE}{BROWSER}\n", BROWSER), ("", BROWSER_NAME)]
)
async def test_the_request_presents_the_browser_of_the_cookies(tmp_path, line, expected):
    """Wiley's bot check refuses its cookies from another browser; older files do not name it."""
    path = tmp_path / "cookies.txt"
    path.write_text(
        "# Netscape HTTP Cookie File\n"
        f".wiley.com\tTRUE\t/\tTRUE\t{int(time.time()) + 3_600}\tsession\tv\n{line}"
    )
    seen = []

    def answer(request):
        seen.append(request.headers)
        return httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(answer), cookies=build_cookie_jar(str(path))
    ) as client:
        assert await download_from_wiley_direct("10.1002/anie.1", client) == PDF
    assert seen[0]["user-agent"] == expected
    assert seen[0]["cookie"] == "session=v"

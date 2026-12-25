"""Elsevier ScienceDirect Article (Full Text) Retrieval API.

Official documentation:
https://dev.elsevier.com/documentation/ArticleRetrievalAPI.wadl

We call ``GET https://api.elsevier.com/content/article/doi/{doi}`` with
``X-ELS-APIKey`` and ``Accept: text/xml``. The API defaults to ``view=META``;
we pass ``view=FULL`` so responses include full-text XML when entitled.

Optional headers (not set here) from the same spec: ``Authorization`` (OAuth),
``X-ELS-Authtoken``, ``X-ELS-Insttoken`` for user/institution entitlements.

``Accept: application/pdf`` is also supported by Elsevier for direct PDF bytes.
"""

from xml.etree.ElementTree import Element

import httpx

from .article_xml import FLOATS_TITLE, find_gaps, local_name, render, with_coverage_note
from .base import ROUTE_TIMEOUT, ContentResult, logger
from .rate_limit import polite_get

ERROR_NOT_ENTITLED = "Not entitled to content"
ERROR_INVALID_DOI = "Invalid DOI"
ERROR_NO_CONTENT = "No content extracted from XML"
# Errors by which Elsevier answered "no", as opposed to not answering.
ELSEVIER_REFUSALS = frozenset({ERROR_NOT_ENTITLED, ERROR_INVALID_DOI, ERROR_NO_CONTENT})
# Start of the error text of any other 4xx answer ("HTTP 404").
HTTP_CLIENT_ERROR_PREFIX = "HTTP 4"
# Below this many body paragraphs the whole document is read instead.
MIN_BODY_PARAGRAPHS = 3
# Shorter paragraphs hold a lone figure or table reference.
MIN_PARAGRAPH_CHARS = 10
PARAGRAPH_BREAK = "\n\n"


def is_elsevier_refusal(result: ContentResult) -> bool:
    """Whether Elsevier answered and declined, rather than failed to answer.

    Input: the result of get_content_from_elsevier. A refusal (no
    entitlement, unknown DOI, any 4xx, nothing extractable) will repeat on
    the next call; a timeout or a 5xx may not.
    """
    error = result.error or ""
    return error in ELSEVIER_REFUSALS or error.startswith(HTTP_CLIENT_ERROR_PREFIX)


async def get_content_from_elsevier(
    doi: str,
    api_key: str,
    http_client: httpx.AsyncClient | None = None,
) -> ContentResult:
    """
    Get article content from Elsevier ScienceDirect API.

    Args:
        doi: DOI to lookup
        api_key: Elsevier API key
        http_client: Optional HTTP client

    Returns:
        ContentResult with extracted text
    """
    client = http_client or httpx.AsyncClient(timeout=30.0)
    should_close = http_client is None

    try:
        # view=FULL required for full article body; default view is META only.
        # See Article Retrieval API query param "view" (META | FULL | ...).
        url = f"https://api.elsevier.com/content/article/doi/{doi}?view=FULL"

        logger.info("elsevier_api_attempt", doi=doi, url=url)

        headers = {
            "X-ELS-APIKey": api_key,
            "User-Agent": "Perspicacite/2.0",
            "Accept": "text/xml",
        }

        response = await polite_get(client, url, headers=headers, timeout=ROUTE_TIMEOUT)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "").lower()

        if "xml" in content_type:
            return await _parse_elsevier_xml(response.text, doi)
        else:
            # Plain text response
            logger.info("elsevier_api_success_text", doi=doi)
            return ContentResult(
                success=True,
                content=response.text,
                content_type="text",
                source="elsevier_api",
            )

    except httpx.HTTPStatusError as e:
        error_msg = None
        if e.response.status_code == 403:
            error_msg = ERROR_NOT_ENTITLED
            logger.warning("elsevier_api_not_entitled", doi=doi)
        elif e.response.status_code == 400:
            error_msg = ERROR_INVALID_DOI
            logger.warning("elsevier_api_invalid_doi", doi=doi)
        else:
            error_msg = f"HTTP {e.response.status_code}"
            logger.error("elsevier_api_http_error", doi=doi, status=e.response.status_code)

        return ContentResult(
            success=False,
            content=None,
            content_type="text",
            source="elsevier_api",
            error=error_msg,
        )
    except Exception as e:
        logger.error("elsevier_api_error", doi=doi, error=str(e))
        return ContentResult(
            success=False,
            content=None,
            content_type="text",
            source="elsevier_api",
            error=str(e),
        )
    finally:
        if should_close:
            await client.aclose()


def _outermost_paragraphs(parent: Element, skipped: Element | None = None) -> list[str]:
    """Return the text of each paragraph under an element, in reading order.

    A paragraph nested in another one (a list item) is part of the outer
    paragraph's text and is not returned a second time.
    """
    paragraphs: list[str] = []
    for child in parent:
        if child is skipped:
            continue
        if "para" not in local_name(child).lower():
            paragraphs += _outermost_paragraphs(child, skipped)
        elif len(text := render(child)) > MIN_PARAGRAPH_CHARS:
            paragraphs.append(text)
    return paragraphs


def _first(root: Element, name: str) -> Element | None:
    return next((elem for elem in root.iter() if local_name(elem) == name), None)


def _article_text(root: Element) -> str:
    """Return the body, then the tables and figures Elsevier keeps in ``floats``.

    A body of one or two paragraphs is a notice or a letter: the paragraphs of
    the whole document, abstract included, are read instead.
    """
    body, floats = _first(root, "body"), _first(root, "floats")
    if body is None or len(_outermost_paragraphs(body)) < MIN_BODY_PARAGRAPHS:
        text, read = PARAGRAPH_BREAK.join(_outermost_paragraphs(root, skipped=floats)), []
    else:
        text, read = render(body), [body]
    if text and floats is not None and (float_text := render(floats)):
        text = PARAGRAPH_BREAK.join([text, FLOATS_TITLE, float_text])
        read.append(floats)
    return with_coverage_note(text, read)


async def _parse_elsevier_xml(xml_text: str, doi: str) -> ContentResult:
    """Parse Elsevier XML response and extract text content."""
    try:
        import xml.etree.ElementTree as ET

        root = ET.fromstring(xml_text)
        if content_text := _article_text(root):
            logger.info(
                "elsevier_api_success",
                doi=doi,
                content_length=len(content_text),
                gaps=find_gaps(content_text),
            )
            return ContentResult(
                success=True,
                content=content_text,
                content_type="text",
                source="elsevier_api",
            )
        else:
            logger.warning("elsevier_api_no_content_extracted", doi=doi)
            return ContentResult(
                success=False,
                content=None,
                content_type="text",
                source="elsevier_api",
                error=ERROR_NO_CONTENT,
            )

    except ET.ParseError as e:
        logger.error("elsevier_api_xml_parse_error", doi=doi, error=str(e))
        return ContentResult(
            success=False,
            content=None,
            content_type="text",
            source="elsevier_api",
            error=f"XML parse error: {e}",
        )

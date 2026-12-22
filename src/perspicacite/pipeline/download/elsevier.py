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
# Elements inside a paragraph that start a new block of text.
BLOCK_TAGS = frozenset({"display", "label", "list-item"})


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


def _local_name(elem: Element) -> str:
    """Return an element's tag without its XML namespace."""
    return elem.tag.rsplit("}", 1)[-1]


def _is_paragraph(elem: Element) -> bool:
    """Tell whether an element is a paragraph (``ce:para``, ``ce:simple-para``...)."""
    return "para" in _local_name(elem).lower()


def _spaced_text(elem: Element) -> str:
    """Return all the text under an element, inline tags included.

    Inline tags (italics, citations, subscripts) join the surrounding text as
    they are; nested blocks (list items, their labels, inner paragraphs) are
    set apart by spaces, since the XML puts none between them.
    """
    parts = [elem.text or ""]
    for child in elem:
        text = _spaced_text(child)
        is_block = _is_paragraph(child) or _local_name(child) in BLOCK_TAGS
        parts += [f" {text} " if is_block else text, child.tail or ""]
    return "".join(parts)


def _outermost_paragraphs(parent: Element) -> list[str]:
    """Return the text of each paragraph under an element, in reading order.

    A paragraph nested in another one (a list item) is part of the outer
    paragraph's text and is not returned a second time.
    """
    paragraphs: list[str] = []
    for child in parent:
        if not _is_paragraph(child):
            paragraphs += _outermost_paragraphs(child)
            continue
        text = " ".join(_spaced_text(child).split())
        if len(text) > MIN_PARAGRAPH_CHARS:
            paragraphs.append(text)
    return paragraphs


async def _parse_elsevier_xml(xml_text: str, doi: str) -> ContentResult:
    """Parse Elsevier XML response and extract text content."""
    try:
        import xml.etree.ElementTree as ET

        root = ET.fromstring(xml_text)
        body = next((elem for elem in root.iter() if _local_name(elem) == "body"), None)
        extracted_text = _outermost_paragraphs(body) if body is not None else []
        if len(extracted_text) < MIN_BODY_PARAGRAPHS:
            extracted_text = _outermost_paragraphs(root)

        if extracted_text:
            content_text = " ".join(extracted_text)
            logger.info(
                "elsevier_api_success",
                doi=doi,
                content_length=len(content_text),
                paragraphs=len(extracted_text),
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

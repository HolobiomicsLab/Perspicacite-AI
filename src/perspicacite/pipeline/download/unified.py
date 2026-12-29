"""Unified paper content retrieval pipeline.

Priority flow:
  1. DISCOVERY     -- OpenAlex + Unpaywall → metadata, PMCID, arXiv ID, OA URLs
  2. ALTERNATIVE   -- User-configured endpoint (if set)
  3. STRUCTURED    -- PMC JATS XML, then arXiv HTML (sections + references)
  4. PDF TEXT      -- Publisher OA, arXiv PDF, Unpaywall, publisher APIs
  5. WEB PAGE      -- Public page; then the publisher's page in Chrome (if allowed)
  6. ABSTRACT      -- From discovery metadata
  7. DISCARD       -- No content available
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx

from perspicacite.logging import get_logger

from .aaas import download_from_aaas, is_aaas_doi
from .acs import download_from_acs, is_acs_doi
from .alternative import download_from_alternative_endpoint
from .arxiv import (
    download_from_arxiv,
    fetch_arxiv_html,
    get_arxiv_id_from_doi,
    is_arxiv_doi,
    is_arxiv_url,
)
from .base import (
    CONTENT_TYPE_ABSTRACT,
    CONTENT_TYPE_FULL_TEXT,
    CONTENT_TYPE_NONE,
    CONTENT_TYPE_STRUCTURED,
    MIN_EXTRACTED_TEXT_CHARS,
    MIN_PLAUSIBLE_PDF_BYTES,
    ROUTE_TIMEOUT,
    PaperContent,
    PaperDiscovery,
    is_abstract_only,
)
from .biorxiv import get_content_from_biorxiv, is_biorxiv_doi
from .cookies import looks_like_paywall_html
from .crossref import _strip_jats, fill_discovery_gaps
from .discovery import discover_paper_sources, update_cached_discovery
from .elsevier import get_content_from_elsevier, is_elsevier_refusal
from .europepmc import get_content_from_europepmc
from .html_capture import FULL_TEXT_HTML_TIER, capture_landing_html
from .interstitial import PDF_MAGIC, interstitial_marker
from .pmc import (
    EuropePMCSearchError,
    europepmc_search_failed,
    find_europepmc_record,
    get_fulltext_from_pmc,
)
from .publisher_page import ROUTE_PUBLISHER_PAGE, read_publisher_page
from .publisher_routing import is_elsevier_paper, is_wiley_paper
from .rate_limit import RateLimited, host_key_for_url, polite_get
from .route_failures import (
    DEFINITIVE_FAILURE_TTL,
    TRANSIENT_FAILURE_TTL,
    active_failures,
    record_failure,
)
from .rsc import download_from_rsc, is_rsc_doi
from .springer import download_from_springer, is_springer_doi
from .url_extractors import extract_repository_pdf_url
from .wiley import (
    WILEY_PDF_DIRECT_URL,
    download_from_wiley_direct,
    download_from_wiley_tdm,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = get_logger("perspicacite.pipeline.download.unified")

# Timeout for a client this module owns; the value the pipeline used
# inline before it was named.
OWNED_CLIENT_TIMEOUT_S = 60.0
# Below this an abstract is a stub ("n/a", a copyright line), not content.
MIN_PLAUSIBLE_ABSTRACT_CHARS = 20
HTML_SNIFF_BYTES = 512
# _parse_pdf_bytes inspects bytes with no request context, so the
# interstitial host check is skipped and only the body is matched.
NO_RESPONSE_URL = ""
NO_RESPONSE_CONTENT_TYPE = ""

# ``attempts`` statuses. "miss" means we asked and there was nothing;
# "rate_limited" means the host refused to answer, which is not evidence
# of absence and is the one status worth retrying later.
STATUS_MISS = "miss"
STATUS_SKIP = "skip"
STATUS_ERROR = "error"
STATUS_RATE_LIMITED = "rate_limited"
STATUS_BLOCKED = "blocked"
# Statuses of a publisher's page that was opened and did not give the article.
PAGE_ANSWERS = (STATUS_MISS, STATUS_ERROR)
# ``reason`` of a skip: the host served a bot wall earlier in this call.
REASON_HOST_WALLED = "host_walled"
# ``reason`` of a skip: the route failed on an earlier call, not long ago.
REASON_RECENT_FAILURE = "recent_failure"
# Route labels of the tiers that have no PDF-source label of their own.
ROUTE_EUROPEPMC = "europepmc"
ROUTE_ELSEVIER = "elsevier"
ROUTE_ALTERNATIVE = "alternative"
ROUTE_LANDING = "landing_html"
# Metadata lookups that found nothing are remembered under these labels.
ROUTE_CROSSREF_METADATA = "crossref_metadata"
ROUTE_EUROPEPMC_ABSTRACT = "europepmc_abstract"
# Fields whose absence sends the pipeline to Crossref.
REQUIRED_METADATA_FIELDS = ("title", "authors", "year", "abstract")
# From this HTTP status up, the server failed rather than refused.
HTTP_SERVER_ERROR_FLOOR = 500


def _is_passing_fault(attempt: dict[str, Any]) -> bool:
    """Whether `attempt` failed in a way a later try may not repeat."""
    if attempt.get("status") == STATUS_ERROR:
        return True
    return int(attempt.get("http_status") or 0) >= HTTP_SERVER_ERROR_FLOOR


class _FailureLedger:
    """The failed routes of one DOI, as one retrieval reads and extends them.

    Disabled, it skips nothing and remembers nothing: that is what a caller
    gets when it did not opt into the failure cache.
    """

    def __init__(self, doi: str, attempts: list[dict[str, Any]], *, enabled: bool) -> None:
        """Load the active failures of `doi`; skips are noted in `attempts`."""
        self._doi = doi
        self._attempts = attempts
        self._enabled = enabled
        self._known = active_failures(doi) if enabled else {}

    def should_skip(self, route: str) -> bool:
        """Whether `route` failed recently; the skip is noted in the attempts."""
        record = self._known.get(route)
        if record is None:
            return False
        self._attempts.append({
            "source": route,
            "status": STATUS_SKIP,
            "reason": REASON_RECENT_FAILURE,
            "failure": record.get("reason"),
            "retry_after": record.get("expires_at"),
        })
        return True

    def record(self, route: str, reason: str, *, definitive: bool) -> None:
        """Remember `route` as failed: a day when definitive, minutes otherwise."""
        if not self._enabled:
            return
        ttl = DEFINITIVE_FAILURE_TTL if definitive else TRANSIENT_FAILURE_TTL
        record_failure(self._doi, route, reason, ttl)

    def record_attempts(self, route: str, new_attempts: list[dict[str, Any]]) -> None:
        """Remember `route` as failed, judged by the attempts it just left.

        A throttled route is not remembered: a 429 says nothing about the
        paper. A transport error, a 5xx or no stated cause may pass, so it
        is kept for minutes; any other answer is a refusal, kept for a day.
        """
        statuses = [attempt.get("status") for attempt in new_attempts]
        if STATUS_RATE_LIMITED in statuses:
            return
        may_pass = not new_attempts or any(_is_passing_fault(a) for a in new_attempts)
        reason = STATUS_BLOCKED if STATUS_BLOCKED in statuses else str(
            statuses[-1] if statuses else STATUS_MISS
        )
        self.record(route, reason, definitive=not may_pass)


class _WalledHosts:
    """Hosts that answered one retrieval with a bot wall.

    A wall on one URL means the next URL of that host, or of a host above
    or below it, meets the same wall: asking again only waits. Sibling
    hosts stay open, so a wall on onlinelibrary.wiley.com says nothing
    about api.wiley.com.
    """

    def __init__(self) -> None:
        """Start with no walled host."""
        self._hosts: set[str] = set()

    def add(self, url: str) -> None:
        """Remember that the host of `url` served a bot wall."""
        host = (urlsplit(url).hostname or "").lower()
        if host:
            self._hosts.add(host)

    def covers(self, url: str) -> bool:
        """Whether `url` is on a walled host, or directly above or below one."""
        host = (urlsplit(url).hostname or "").lower()
        return any(
            host == walled or host.endswith(f".{walled}") or walled.endswith(f".{host}")
            for walled in self._hosts
            if host
        )


def _none_result(doi: str) -> PaperContent:
    """Empty PaperContent for a DOI nothing could be retrieved for."""
    return PaperContent(
        success=False,
        doi=doi,
        content_type=CONTENT_TYPE_NONE,
        content_source="none",
    )


def _merge_hosts(existing: list[str], extra: list[str]) -> list[str]:
    """Union of two host lists, preserving first-seen order."""
    merged = list(existing)
    for host in extra:
        if host not in merged:
            merged.append(host)
    return merged


def _throttled_hosts(attempts: list[dict[str, Any]]) -> list[str]:
    """Hosts an `attempts` trail recorded as throttled, first-seen order."""
    named = [
        str(a["host"])
        for a in attempts
        if a.get("status") == STATUS_RATE_LIMITED and a.get("host")
    ]
    return _merge_hosts([], named)


def _finalize(
    pc: PaperContent,
    attempts: list[dict[str, Any]],
    extra_hosts: list[str],
) -> PaperContent:
    """Attach the audit trail and throttling signal to `pc`, then return it.

    Inputs: the PaperContent about to be returned, the per-tier `attempts`
    trail, and `extra_hosts` observed throttling us outside that trail.
    Returns the same object, so callers can ``return _finalize(...)``.
    """
    pc.attempts.extend(attempts)
    hosts = _merge_hosts(_throttled_hosts(attempts), extra_hosts)
    pc.rate_limited_hosts = _merge_hosts(pc.rate_limited_hosts, hosts)
    return pc


def _record_biorxiv_throttling(
    br: PaperContent, attempts: list[dict[str, Any]]
) -> list[str]:
    """Add the bioRxiv result's throttled hosts to `attempts`; return them.

    Inputs: the PaperContent bioRxiv produced and the audit trail to append
    to. Returns the host list so the caller can carry it onto its own
    result — an empty list means bioRxiv was not throttled.
    """
    for host in br.rate_limited_hosts:
        attempts.append(
            {"source": br.content_source, "status": STATUS_RATE_LIMITED, "host": host}
        )
    return list(br.rate_limited_hosts)


def _build_owned_client(cookies_path: str | None) -> httpx.AsyncClient:
    """Build a client this module owns, carrying the configured cookie jar.

    Inputs: `cookies_path` to a Netscape cookies.txt, or None. Returns a
    client the caller must close. Caller-supplied clients are responsible
    for their own cookies (see build_authenticated_client).
    """
    client_kwargs: dict[str, Any] = {
        "timeout": OWNED_CLIENT_TIMEOUT_S,
        "follow_redirects": True,
    }
    if cookies_path:
        from perspicacite.pipeline.download.cookies import build_cookie_jar
        jar = build_cookie_jar(cookies_path)
        if jar is not None:
            client_kwargs["cookies"] = jar
    return httpx.AsyncClient(**client_kwargs)


def _metadata_from_discovery(
    disc: PaperDiscovery,
    doi: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a uniform metadata dict from a PaperDiscovery result.

    Every PaperContent return site uses this so that downstream consumers
    (orchestrator, web app) get authors/year/title/ids in one consistent shape.
    """
    md: dict[str, Any] = {
        "doi": doi,
        "title": disc.title,
        "authors": disc.authors,
        "year": disc.year,
        "is_oa": disc.is_oa,
        "work_type": disc.work_type,
        "license": disc.license,
    }
    if disc.arxiv_id:
        md["arxiv_id"] = disc.arxiv_id
    if disc.pmcid:
        md["pmcid"] = disc.pmcid
    if getattr(disc, "journal", None):
        md["journal"] = disc.journal
    if extra:
        md.update(extra)
    return md


def _is_non_document_body(body: bytes) -> bool:
    """Whether `body` is a bot wall or a paywall page rather than a document.

    Inputs: the raw bytes a downloader returned. Returns True only when a
    signal actually fired; the PDF magic number settles the question first,
    so a real PDF is never rejected by an HTML token in its metadata.
    """
    if body.startswith(PDF_MAGIC):
        return False
    marker = interstitial_marker(NO_RESPONSE_URL, NO_RESPONSE_CONTENT_TYPE, body)
    if marker:
        logger.warning("parse_body_interstitial", marker=marker, size_bytes=len(body))
        return True
    if looks_like_paywall_html(body):
        logger.warning("parse_body_is_html", size_bytes=len(body))
        return True
    return False


async def _parse_pdf_bytes(pdf_bytes: bytes, pdf_parser: Any) -> str | None:
    """Extract text from downloaded bytes using the provided parser.

    Inputs: `pdf_bytes` as returned by a downloader and a `pdf_parser`
    exposing ``parse``. Returns the extracted text, or None when the body
    is implausibly small, a bot wall, a paywall page, a PDF that cannot be
    opened, or yields too few characters to be body text.
    """
    if not pdf_bytes or len(pdf_bytes) < MIN_PLAUSIBLE_PDF_BYTES:
        return None
    if _is_non_document_body(pdf_bytes):
        return None
    if not pdf_bytes.startswith(PDF_MAGIC):
        # Non-PDF bytes (e.g. text encoded as bytes)
        text = pdf_bytes.decode("utf-8", errors="replace")
        return text if len(text.strip()) > MIN_EXTRACTED_TEXT_CHARS else None
    try:
        parsed = await pdf_parser.parse(pdf_bytes)
    except Exception as exc:
        # A damaged or locked file must not hide what the other routes have, such as the abstract.
        logger.warning("pdf_parse_failed", error=str(exc), size_bytes=len(pdf_bytes))
        return None
    text = parsed.text if parsed else None
    return text if text and len(text.strip()) > MIN_EXTRACTED_TEXT_CHARS else None


def _has_metadata_gaps(disc: PaperDiscovery) -> bool:
    """Whether discovery left a required metadata field empty."""
    return any(getattr(disc, field) in (None, "", []) for field in REQUIRED_METADATA_FIELDS)


async def _fill_gaps_from_crossref(
    disc: PaperDiscovery,
    client: httpx.AsyncClient,
    mailto: str | None,
    *,
    remember_empty: bool,
) -> None:
    """Complete `disc` from Crossref and cache what was learned.

    Inputs: the discovery, the HTTP client, the polite-pool e-mail. With
    `remember_empty`, a Crossref answer that left gaps is remembered, so
    the next call does not ask again until the record expires. Crossref
    does not say whether it failed or had nothing, hence the short expiry.
    """
    if not _has_metadata_gaps(disc):
        return
    if remember_empty and ROUTE_CROSSREF_METADATA in active_failures(disc.doi):
        return
    if await fill_discovery_gaps(disc, client, mailto):
        update_cached_discovery(disc)
    if remember_empty and _has_metadata_gaps(disc):
        record_failure(
            disc.doi, ROUTE_CROSSREF_METADATA, "gaps_remain", TRANSIENT_FAILURE_TTL
        )


async def _fill_abstract_from_europepmc(
    disc: PaperDiscovery, client: httpx.AsyncClient, *, remember_empty: bool = True
) -> None:
    """Take Europe PMC's abstract for a paper that still has none.

    Inputs: the discovery and the HTTP client. The abstract is stored on
    `disc`, without markup, and cached. An empty answer is remembered for
    a day and a failed search for minutes, so neither is repeated at once,
    unless `remember_empty` is off.
    """
    if disc.abstract:
        return
    if remember_empty and ROUTE_EUROPEPMC_ABSTRACT in active_failures(disc.doi):
        return
    try:
        record = await find_europepmc_record(disc.doi, client)
    except EuropePMCSearchError as exc:
        if remember_empty:
            record_failure(disc.doi, ROUTE_EUROPEPMC_ABSTRACT, str(exc), TRANSIENT_FAILURE_TTL)
        return
    abstract = _strip_jats((record or {}).get("abstractText") or "")
    if not abstract:
        if remember_empty:
            record_failure(disc.doi, ROUTE_EUROPEPMC_ABSTRACT, "no_abstract")
        return
    disc.abstract = abstract
    update_cached_discovery(disc)


async def retrieve_paper_metadata(
    doi: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    unpaywall_email: str | None = None,
) -> PaperContent:
    """Metadata and abstract of a DOI, without any full-text route.

    Steps: discovery (OpenAlex, Unpaywall; cached on disk), Crossref for
    the fields discovery left empty, Europe PMC for a still-missing
    abstract. What they learn is written back to the discovery cache and a
    lookup that found nothing is remembered (route_failures.py), so a
    repeated call sends no request. No publisher API, PDF source,
    alternative endpoint or landing page is ever contacted.

    Inputs: the DOI, an optional shared client, the Unpaywall e-mail.
    Returns a PaperContent whose ``content_type`` is "abstract" or "none"
    and whose ``full_text`` is always None. Never raises.
    """
    clean = doi.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
    if not clean:
        return _none_result(doi)
    client = http_client or _build_owned_client(None)
    try:
        disc = await discover_paper_sources(clean, client, unpaywall_email)
        await _fill_gaps_from_crossref(disc, client, unpaywall_email, remember_empty=True)
        await _fill_abstract_from_europepmc(disc, client)
        return _metadata_only_result(disc)
    except Exception as e:
        logger.error("unified_metadata_error", doi=clean, error=str(e))
        return _none_result(clean)
    finally:
        if http_client is None:
            await client.aclose()


def _metadata_only_result(disc: PaperDiscovery) -> PaperContent:
    """PaperContent carrying only what discovery knows about the paper."""
    abstract = (disc.abstract or "").strip() or None
    return PaperContent(
        success=bool(abstract or disc.title),
        doi=disc.doi,
        content_type=CONTENT_TYPE_ABSTRACT if abstract else CONTENT_TYPE_NONE,
        abstract=abstract,
        content_source="discovery" if (abstract or disc.title) else "none",
        metadata=_metadata_from_discovery(disc, disc.doi),
    )


async def _elsevier_full_text(
    doi: str,
    api_key: str | None,
    client: httpx.AsyncClient,
    attempts: list[dict[str, Any]],
    failures: _FailureLedger,
) -> str | None:
    """Full text of an Elsevier paper from Elsevier's API.

    Inputs: the bare DOI, the API key (None when not configured), the HTTP
    client, the audit trail and the failure ledger. Returns the text, or
    None after recording in `attempts` why there is none.
    """
    if not api_key:
        attempts.append(
            {"source": ROUTE_ELSEVIER, "status": STATUS_SKIP, "reason": "no_api_key"}
        )
        return None
    if failures.should_skip(ROUTE_ELSEVIER):
        return None
    result = await get_content_from_elsevier(doi, api_key, client)
    if result.success and result.content:
        return result.content
    attempts.append({
        "source": ROUTE_ELSEVIER,
        "status": STATUS_ERROR if result.error else STATUS_MISS,
        **({"error": result.error} if result.error else {}),
    })
    failures.record(
        ROUTE_ELSEVIER, result.error or STATUS_MISS, definitive=is_elsevier_refusal(result)
    )
    return None


async def _pmc_structured_content(
    doi: str, client: httpx.AsyncClient, disc: PaperDiscovery
) -> PaperContent | None:
    """Structured full text from PMC, then from Europe PMC, or None.

    PMC runs regardless of ``disc.pmcid``: get_fulltext_from_pmc resolves
    its own PMCID through Europe PMC, which catches papers that are in PMC
    but whose PMCID discovery did not surface. Europe PMC's fullTextXML
    covers a broader open-access set.
    """
    text, sections = await get_fulltext_from_pmc(doi, client)
    if text and len(text.strip()) > MIN_EXTRACTED_TEXT_CHARS:
        return PaperContent(
            success=True,
            doi=doi,
            content_type=CONTENT_TYPE_STRUCTURED,
            full_text=text,
            sections=sections,
            references=_load_cached_references(doi),
            abstract=disc.abstract,
            content_source="pmc",
            metadata=_metadata_from_discovery(disc, doi),
        )
    epmc = await get_content_from_europepmc(
        doi=doi,
        pmid=None,  # PaperDiscovery has no pmid field; only DOI+PMCID resolution
        pmcid=disc.pmcid,
        http_client=client,
    )
    epmc_text = (epmc.full_text or "") if epmc is not None else ""
    if epmc is None or not epmc.success or len(epmc_text.strip()) <= MIN_EXTRACTED_TEXT_CHARS:
        return None
    return PaperContent(
        success=True,
        doi=doi,
        content_type=CONTENT_TYPE_STRUCTURED,
        full_text=epmc.full_text,
        sections=epmc.sections,
        references=epmc.references,
        abstract=disc.abstract,
        content_source="europepmc",
        metadata=_metadata_from_discovery(disc, doi, epmc.metadata),
    )


async def retrieve_paper_content(
    doi: str,
    *,
    url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    pdf_parser: Any = None,
    alternative_endpoint: str | None = None,
    unpaywall_email: str | None = None,
    wiley_tdm_token: str | None = None,
    elsevier_api_key: str | None = None,
    aaas_api_key: str | None = None,
    rsc_api_key: str | None = None,
    springer_api_key: str | None = None,
    cookies_path: str | None = None,
    cookie_domains: list[str] | None = None,
    browser_pages_per_day: int = 0,
    pdf_cache_dir: str | None = None,
    abstract_only: bool = False,
    enable_landing_capture: bool = False,
    use_failure_cache: bool = False,
) -> PaperContent:
    """Retrieve paper content using the unified priority pipeline.

    Steps:
      1. DISCOVERY: OpenAlex then Unpaywall
      2. STRUCTURED full text: PMC JATS XML, then arXiv HTML
      3. PDF full text: OA PDF, arXiv, Unpaywall, publisher APIs, alternative
      4. ABSTRACT only: from discovery
      5. DISCARD: no content

    Args:
        doi: Paper DOI.
        url: Optional paper URL (may help arXiv detection).
        http_client: Optional httpx.AsyncClient for connection reuse.
        pdf_parser: Optional PDFParser for PDF text extraction.
            If None, PDF sources are skipped.
        alternative_endpoint: Optional alternative endpoint URL.
        unpaywall_email: Email for Unpaywall API.
        wiley_tdm_token: Wiley TDM API token.
        elsevier_api_key: Elsevier API key.
        aaas_api_key: AAAS API key.
        rsc_api_key: RSC API key.
        springer_api_key: Springer API key.
        browser_pages_per_day: Pages that Chrome may open each day, for each
            publisher in cookie_domains, with the cookies of cookies_path,
            when no other route gave the full text. 0 opens none.
        enable_landing_capture: Try public HTML full text after PDF sources.
            Configured cookies remain available on the supplied client.
        use_failure_cache: Skip a route that failed for this DOI on a recent
            call, and remember the routes that fail on this one (see
            route_failures.py). Off by default, so ingestion keeps retrying;
            clear_failures(doi) reopens every route.

    Returns:
        PaperContent with the best available content. ``success`` reports
        that *something* was retrieved, not that full text was: use
        has_full_text(content_type) / is_abstract_only(content_type) to
        tell an abstract-only degradation from a full-text hit. A
        non-empty ``rate_limited_hosts`` means the outcome is a throttling
        artefact and the DOI is worth re-offering later.
    """
    clean = doi.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
    if not clean:
        return _none_result(doi)

    biorxiv_abstract_fallback: PaperContent | None = None
    # Per-step audit trail surfaced on the final PaperContent.attempts so
    # the caller can tell *why* the pipeline produced no content (vs.
    # the previous silent "no content" reason).
    attempts: list[dict[str, Any]] = []
    # Hosts that throttled us outside the PDF-tier attempts trail.
    throttled_hosts: list[str] = []
    walled_hosts = _WalledHosts()
    failures = _FailureLedger(clean, attempts, enabled=use_failure_cache)

    # Bound before the try so the finally can never reference an unbound
    # name when client construction itself fails.
    client: httpx.AsyncClient | None = None
    should_close = False

    try:
        if http_client is not None:
            client = http_client
        else:
            client = _build_owned_client(cookies_path)
            should_close = True

        # ── STEP 1: DISCOVERY ──────────────────────────────────────────
        disc = await discover_paper_sources(clean, client, unpaywall_email)
        logger.info(
            "unified_discovery_complete",
            doi=clean,
            pmcid=disc.pmcid,
            arxiv_id=disc.arxiv_id,
            is_oa=disc.is_oa,
            has_abstract=disc.abstract is not None,
        )

        # ── Crossref gap-fill (cheap; never overwrites discovery values) ──
        await _fill_gaps_from_crossref(
            disc, client, unpaywall_email, remember_empty=use_failure_cache
        )

        # ── ABSTRACT-ONLY FAST PATH ────────────────────────────────────────
        if abstract_only:
            if disc.abstract:
                # success=True means "the abstract was retrieved", never
                # "full text was retrieved": callers separate the two with
                # is_abstract_only(content_type), not with success.
                return PaperContent(
                    success=True,
                    doi=clean,
                    content_type=CONTENT_TYPE_ABSTRACT,
                    full_text=None,
                    abstract=disc.abstract,
                    content_source="discovery",
                    metadata=_metadata_from_discovery(disc, clean),
                )
            return _none_result(doi)

        # ── STEP 2: STRUCTURED FULL TEXT ────────────────────────────────

        # 2a. PMC JATS XML, then Europe PMC fullTextXML. Both rest on the
        # same Europe PMC search, so they are remembered as one route.
        if not failures.should_skip(ROUTE_EUROPEPMC):
            pmc_content = await _pmc_structured_content(clean, client, disc)
            if pmc_content is not None:
                return pmc_content
            failures.record(
                ROUTE_EUROPEPMC,
                "no_full_text",
                definitive=not europepmc_search_failed(clean),
            )

        # 2b. arXiv HTML
        arxiv_id = disc.arxiv_id
        if not arxiv_id and is_arxiv_doi(clean):
            arxiv_id = get_arxiv_id_from_doi(clean)
        if not arxiv_id and url and is_arxiv_url(url) and "/abs/" in url:
            arxiv_id = url.split("/abs/")[-1].split("?")[0].split("#")[0]

        if arxiv_id:
            html_text, html_sections, _html_title = await fetch_arxiv_html(arxiv_id, client)
            if html_text and len(html_text.strip()) > MIN_EXTRACTED_TEXT_CHARS:
                return PaperContent(
                    success=True,
                    doi=clean,
                    content_type=(
                        CONTENT_TYPE_STRUCTURED if html_sections else CONTENT_TYPE_FULL_TEXT
                    ),
                    full_text=html_text,
                    sections=html_sections,
                    abstract=disc.abstract,
                    content_source="arxiv_html",
                    metadata=_metadata_from_discovery(disc, clean, {"arxiv_id": arxiv_id}),
                )

        # bioRxiv / medRxiv preprints
        if is_biorxiv_doi(clean):
            br = await get_content_from_biorxiv(clean, http_client=client)
            if br is not None and br.success:
                throttled_hosts = _merge_hosts(
                    throttled_hosts, _record_biorxiv_throttling(br, attempts)
                )
                if br.content_type == CONTENT_TYPE_STRUCTURED:
                    return br
                if is_abstract_only(br.content_type):
                    biorxiv_abstract_fallback = br

        # ── STEP 3: PDF FULL TEXT ───────────────────────────────────────
        if pdf_parser is not None:
            # Cache hit: serve bytes from disk and skip every network
            # downloader. Provenance label says "pdf_cache" so the
            # caller can tell.
            cached_bytes: bytes | None = None
            if pdf_cache_dir:
                from perspicacite.pipeline.download.pdf_cache import (
                    get_cached_pdf,
                )
                cached_bytes = get_cached_pdf(clean, pdf_cache_dir)
            if cached_bytes is not None:
                pdf_result = (cached_bytes, "pdf_cache")
            else:
                pdf_result = await _try_pdf_sources(
                    clean,
                    url,
                    client,
                    disc,
                    unpaywall_email=unpaywall_email,
                    wiley_tdm_token=wiley_tdm_token,
                    aaas_api_key=aaas_api_key,
                    rsc_api_key=rsc_api_key,
                    springer_api_key=springer_api_key,
                    attempts=attempts,
                    walled_hosts=walled_hosts,
                    failures=failures,
                )
                if pdf_result and pdf_cache_dir:
                    # Persist the winning bytes so the next ingest is free.
                    from perspicacite.pipeline.download.pdf_cache import (
                        store_pdf,
                    )
                    store_pdf(
                        clean, pdf_result[0], pdf_cache_dir,
                        source=pdf_result[1],
                    )
            if pdf_result:
                pdf_bytes, source_label = pdf_result
                text = await _parse_pdf_bytes(pdf_bytes, pdf_parser)
                if text:
                    return _finalize(
                        PaperContent(
                            success=True,
                            doi=clean,
                            content_type=CONTENT_TYPE_FULL_TEXT,
                            full_text=text,
                            abstract=disc.abstract,
                            content_source=source_label,
                            metadata=_metadata_from_discovery(disc, clean),
                        ),
                        attempts,
                        throttled_hosts,
                    )

        # Elsevier API (structured text, not PDF), for Elsevier papers only.
        if is_elsevier_paper(clean, disc.publisher):
            elsevier_text = await _elsevier_full_text(
                clean, elsevier_api_key, client, attempts, failures
            )
            if elsevier_text:
                pc = PaperContent(
                    success=True,
                    doi=clean,
                    content_type=CONTENT_TYPE_FULL_TEXT,
                    full_text=elsevier_text,
                    abstract=disc.abstract,
                    content_source="elsevier",
                    metadata=_metadata_from_discovery(disc, clean),
                )
                return _finalize(pc, attempts, throttled_hosts)

        # ── STEP 3b: ALTERNATIVE ENDPOINT (last-resort PDF fallback) ────
        # User-configured private/institutional repository. Demoted to
        # the very bottom of the PDF chain so it only fires when every
        # OA path (PMC, Europe PMC, arXiv HTML, biorxiv JATS) and every
        # publisher PDF tier has missed. Useful for paywalled papers
        # the user has rights to via an institutional cache, without
        # competing with structured-text sources for OA content.
        if (
            alternative_endpoint
            and pdf_parser is not None
            and not failures.should_skip(ROUTE_ALTERNATIVE)
        ):
            alt_pdf = await download_from_alternative_endpoint(
                clean, alternative_endpoint, client,
            )
            text = await _parse_pdf_bytes(alt_pdf, pdf_parser) if alt_pdf else None
            if text:
                return _finalize(
                    PaperContent(
                        success=True,
                        doi=clean,
                        content_type=CONTENT_TYPE_FULL_TEXT,
                        full_text=text,
                        abstract=disc.abstract,
                        content_source="alternative",
                        metadata=_metadata_from_discovery(disc, clean),
                    ),
                    attempts,
                    throttled_hosts,
                )
            attempts.append({"source": ROUTE_ALTERNATIVE, "status": STATUS_MISS})
            # The downloader does not say why it missed.
            failures.record(ROUTE_ALTERNATIVE, STATUS_MISS, definitive=False)

        # Public HTML can provide full text without cookies.
        landing_url = disc.oa_url or f"https://doi.org/{clean}"
        blocked_urls = {
            attempt[key]
            for attempt in attempts if attempt.get("status") == STATUS_BLOCKED
            for key in ("url", "final_url") if attempt.get(key)
        }
        landing_is_walled = walled_hosts.covers(landing_url) or walled_hosts.covers(
            disc.publisher_url or ""
        )
        if enable_landing_capture and landing_is_walled:
            attempts.append(
                {"source": ROUTE_LANDING, "status": STATUS_SKIP, "reason": REASON_HOST_WALLED}
            )
        elif (
            enable_landing_capture
            and landing_url not in blocked_urls
            and not failures.should_skip(ROUTE_LANDING)
        ):
            capture_start = len(attempts)
            try:
                cap = await capture_landing_html(
                    doi=clean,
                    landing_url=landing_url,
                    abstract=disc.abstract or "",
                    title=disc.title or "",
                    http_client=client,
                    cache_dir=pdf_cache_dir,
                    attempts=attempts,
                )
            except Exception as e:
                logger.info("landing_capture_failed", doi=clean, error=str(e))
                cap = None
            if cap is not None and cap.tier == FULL_TEXT_HTML_TIER and cap.extracted_text:
                pc = PaperContent(
                    success=True,
                    doi=clean,
                    content_type=CONTENT_TYPE_FULL_TEXT,
                    full_text=cap.extracted_text,
                    abstract=disc.abstract,
                    content_source="landing_html",
                    metadata=_metadata_from_discovery(disc, clean),
                )
                return _finalize(pc, attempts, throttled_hosts)
            failures.record_attempts(ROUTE_LANDING, attempts[capture_start:])

        # The publisher's page comes last: each one counts against a daily allowance.
        if (
            browser_pages_per_day > 0
            and cookies_path
            and not failures.should_skip(ROUTE_PUBLISHER_PAGE)
        ):
            page_start = len(attempts)
            page_text = await read_publisher_page(
                clean,
                client=client,
                cookies_path=cookies_path,
                cookie_domains=cookie_domains,
                pages_per_day=browser_pages_per_day,
                attempts=attempts,
            )
            if page_text:
                pc = PaperContent(
                    success=True,
                    doi=clean,
                    content_type=CONTENT_TYPE_FULL_TEXT,
                    full_text=page_text,
                    abstract=disc.abstract,
                    content_source=ROUTE_PUBLISHER_PAGE,
                    metadata=_metadata_from_discovery(disc, clean),
                )
                return _finalize(pc, attempts, throttled_hosts)
            # A skip or a wall says nothing of this paper: only an answer about it is remembered.
            answers = [a for a in attempts[page_start:] if a["status"] in PAGE_ANSWERS]
            if answers:
                failures.record_attempts(ROUTE_PUBLISHER_PAGE, answers)

        # ── STEP 4: ABSTRACT ONLY ───────────────────────────────────────
        abstract_source = "openalex" if disc.title else "unknown"
        if not disc.abstract and biorxiv_abstract_fallback is None:
            await _fill_abstract_from_europepmc(disc, client, remember_empty=use_failure_cache)
            abstract_source = "europepmc"
        if disc.abstract and len(disc.abstract.strip()) > MIN_PLAUSIBLE_ABSTRACT_CHARS:
            # success=True reports a successful *abstract* retrieval. Callers
            # that need body text must ask has_full_text(content_type); the
            # abstract tier is a degradation, not a full-text hit.
            pc = PaperContent(
                success=True,
                doi=clean,
                content_type=CONTENT_TYPE_ABSTRACT,
                abstract=disc.abstract,
                content_source=abstract_source,
                metadata=_metadata_from_discovery(disc, clean),
            )
            # F-30: surface the per-tier attempts trail even on successful
            # abstract-only degradation so operators can see which publisher
            # paths were skipped or missed before we settled for the abstract.
            return _finalize(pc, attempts, throttled_hosts)

        # ── STEP 4b: bioRxiv abstract fallback (when discovery had none) ──
        if biorxiv_abstract_fallback is not None:
            # Same F-30 fix for the bioRxiv-only fallback path
            return _finalize(biorxiv_abstract_fallback, attempts, throttled_hosts)

        # ── STEP 5: DISCARD ─────────────────────────────────────────────
        logger.warning("unified_no_content", doi=clean, attempts=len(attempts))
        pc = PaperContent(
            success=False,
            doi=clean,
            content_type=CONTENT_TYPE_NONE,
            content_source="none",
            metadata=_metadata_from_discovery(disc, clean),
        )
        return _finalize(pc, attempts, throttled_hosts)

    except Exception as e:
        logger.error("unified_pipeline_error", doi=clean, error=str(e))
        return _none_result(clean)
    finally:
        if should_close and client is not None:
            await client.aclose()


def _publisher_host(url: str) -> str | None:
    """Return a known publisher host, leaving DOI resolvers unresolved."""
    host = host_key_for_url(url)
    return host if urlsplit(url).hostname and host != "doi.org" else None


def _is_publisher_doi_url(url: str, doi: str) -> bool:
    """Whether a candidate resolves the paper's DOI rather than a repository DOI."""
    parsed = urlsplit(url)
    return host_key_for_url(url) == "doi.org" and parsed.path.lstrip("/").lower() == doi.lower()


def _is_html_response(response: httpx.Response) -> bool:
    """Recognise declared HTML and HTML sent with a generic content type."""
    if "html" in response.headers.get("content-type", "").lower():
        return True
    prefix = response.content[:HTML_SNIFF_BYTES].lstrip().lower()
    return prefix.startswith((b"<!doctype html", b"<html", b"<head", b"<body"))


async def _try_pdf_sources(
    doi: str,
    url: str | None,
    client: httpx.AsyncClient,
    disc: PaperDiscovery,
    *,
    unpaywall_email: str | None = None,
    wiley_tdm_token: str | None = None,
    aaas_api_key: str | None = None,
    rsc_api_key: str | None = None,
    springer_api_key: str | None = None,
    attempts: list[dict[str, Any]] | None = None,
    walled_hosts: _WalledHosts | None = None,
    failures: _FailureLedger | None = None,
) -> tuple[bytes, str] | None:
    """Try PDF sources in priority order. Returns (bytes, source_label) or None.

    When ``attempts`` is provided, each tier appends a {source,status,...}
    record so the caller can surface why nothing worked. A tier whose host
    throttled us is recorded with STATUS_RATE_LIMITED and its host, which
    is how the caller learns the miss is not evidence of absence.

    A host that serves a bot wall is added to ``walled_hosts`` and is not
    asked again here; the caller reads the same object to spare its own
    later routes. With ``failures``, a tier that failed on a recent call is
    skipped and a tier that fails now is remembered.
    """
    walled = walled_hosts if walled_hosts is not None else _WalledHosts()
    trail: list[dict[str, Any]] = attempts if attempts is not None else []
    ledger = failures if failures is not None else _FailureLedger(doi, trail, enabled=False)

    def _record(src: str, status: str, **extra: Any) -> None:
        rec: dict[str, Any] = {"source": src, "status": status}
        rec.update(extra)
        trail.append(rec)

    def _tier_failed(route: str, tier_start: int) -> None:
        """Remember `route` as failed, from the attempts it left since then."""
        if len(trail) > tier_start:
            ledger.record_attempts(route, trail[tier_start:])

    async def _publisher_pdf(
        route: str,
        download: Callable[[], Awaitable[bytes | None]],
        **miss_detail: Any,
    ) -> tuple[bytes, str] | None:
        """Run one publisher downloader unless its route failed recently."""
        if ledger.should_skip(route):
            return None
        pdf = await download()
        if pdf:
            return pdf, route
        _record(route, STATUS_MISS, **miss_detail)
        # The downloader does not say why it missed.
        ledger.record(route, STATUS_MISS, definitive=False)
        return None

    visited: set[str] = set()
    publisher_url = disc.publisher_url or f"https://doi.org/{doi}"
    publisher_host = _publisher_host(publisher_url)

    async def _response(src: str, candidate_url: str) -> httpx.Response | None:
        """Fetch once, preserving challenge and throttling diagnostics."""
        nonlocal publisher_host
        if candidate_url in visited:
            return None
        visited.add(candidate_url)
        if walled.covers(candidate_url):
            _record(src, STATUS_SKIP, url=candidate_url, reason=REASON_HOST_WALLED)
            return None
        try:
            response = await polite_get(
                client, candidate_url, follow_redirects=True, timeout=ROUTE_TIMEOUT
            )
        except RateLimited as exc:
            _record(src, STATUS_RATE_LIMITED, url=candidate_url, host=exc.host)
            return None
        except httpx.HTTPError as exc:
            _record(src, STATUS_ERROR, url=candidate_url, error=str(exc))
            return None
        visited.add(str(response.url))
        if candidate_url == publisher_url or _is_publisher_doi_url(candidate_url, doi):
            publisher_host = _publisher_host(str(response.url)) or publisher_host
        marker = interstitial_marker(
            str(response.url), response.headers.get("content-type", ""), response.content,
        )
        if marker:
            walled.add(candidate_url)
            walled.add(str(response.url))
            _record(src, STATUS_BLOCKED, url=candidate_url,
                    final_url=str(response.url), marker=marker)
            return None
        if response.status_code >= 400:
            _record(src, STATUS_MISS, url=candidate_url, http_status=response.status_code)
            return None
        return response

    async def _fetch(
        src: str, candidate_url: str, *, resolve_landing: bool = False,
    ) -> tuple[bytes, str] | None:
        """Accept PDF bytes or follow one non-publisher landing-page link."""
        response = await _response(src, candidate_url)
        if response is None:
            return None
        final_url = str(response.url)
        if (response.content.startswith(PDF_MAGIC)
                and len(response.content) >= MIN_PLAUSIBLE_PDF_BYTES):
            return response.content, src
        _record(src, STATUS_MISS, url=candidate_url)
        if not resolve_landing or host_key_for_url(final_url) == publisher_host:
            return None
        if not _is_html_response(response):
            return None
        linked_pdf = extract_repository_pdf_url(response.text, final_url)
        if linked_pdf:
            return await _fetch("repository_pdf", linked_pdf)
        return None

    # 3a. Publisher OA PDFs from discovery, best candidate first. The
    # single oa_url is the fallback for a discovery that predates the
    # ranked list, so no route regresses.
    candidates = disc.oa_candidates or ([disc.oa_url] if disc.oa_url else [])
    if candidates and not ledger.should_skip("publisher_oa_pdf"):
        tier_start = len(trail)
        for oa_url in candidates:
            result = await _fetch("publisher_oa_pdf", oa_url, resolve_landing=True)
            if result:
                return result
        _tier_failed("publisher_oa_pdf", tier_start)

    # 3b. arXiv PDF
    if disc.arxiv_id or is_arxiv_doi(doi) or (url and is_arxiv_url(url)):
        pdf = await download_from_arxiv(doi=doi, url=url, http_client=client)
        if pdf:
            return pdf, "arxiv_pdf"
        _record("arxiv_pdf", STATUS_MISS)

    # 3c. Unpaywall PDF URL
    if disc.unpaywall_pdf_url and not ledger.should_skip("unpaywall_pdf"):
        tier_start = len(trail)
        result = await _fetch("unpaywall_pdf", disc.unpaywall_pdf_url, resolve_landing=True)
        if result:
            return result
        _tier_failed("unpaywall_pdf", tier_start)

    # 3d. Publisher-specific APIs. The former OpenAlex OA tier is gone:
    # discovery already ranks OpenAlex's OA urls into oa_candidates, so
    # re-fetching the same work here only cost a second API round trip.
    if is_acs_doi(doi):
        result = await _publisher_pdf("acs_pdf", lambda: download_from_acs(doi, client))
        if result:
            return result

    if is_rsc_doi(doi) and not rsc_api_key:
        _record("rsc_pdf", STATUS_SKIP, reason="no_api_key")
    elif is_rsc_doi(doi):
        result = await _publisher_pdf(
            "rsc_pdf", lambda: download_from_rsc(doi, rsc_api_key, client)
        )
        if result:
            return result

    if is_aaas_doi(doi) and not aaas_api_key:
        _record("aaas_pdf", STATUS_SKIP, reason="no_api_key")
    elif is_aaas_doi(doi):
        result = await _publisher_pdf(
            "aaas_pdf", lambda: download_from_aaas(doi, aaas_api_key, client)
        )
        if result:
            return result

    if is_springer_doi(doi) and not springer_api_key:
        _record("springer_pdf", STATUS_SKIP, reason="no_api_key")
    elif is_springer_doi(doi):
        result = await _publisher_pdf(
            "springer_pdf",
            lambda: download_from_springer(doi, springer_api_key, client),
            hint="API key present but no PDF returned — check entitlement or DOI type",
        )
        if result:
            return result

    is_wiley = is_wiley_paper(doi, disc.publisher)
    if is_wiley and walled.covers(WILEY_PDF_DIRECT_URL):
        _record("wiley_pdf", STATUS_SKIP, reason=REASON_HOST_WALLED)
    elif is_wiley:
        result = await _publisher_pdf(
            "wiley_pdf", lambda: download_from_wiley_direct(doi, client)
        )
        if result:
            return result

    if is_wiley and wiley_tdm_token:
        result = await _publisher_pdf(
            "wiley_tdm_pdf", lambda: download_from_wiley_tdm(doi, wiley_tdm_token, client)
        )
        if result:
            return result

    return None


async def download_paper_pdf(
    doi: str,
    *,
    url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    unpaywall_email: str | None = None,
    wiley_tdm_token: str | None = None,
    aaas_api_key: str | None = None,
    rsc_api_key: str | None = None,
    springer_api_key: str | None = None,
    pdf_cache_dir: str | None = None,
) -> tuple[bytes, str] | None:
    """Download a PDF for ``doi``, irrespective of structured-text availability.

    Used by ``push_to_zotero(attach_pdf=True)`` to ensure an actual PDF
    binary lands in cache. The unified pipeline normally returns
    structured HTML (e.g. arXiv) before reaching the PDF tier, so a
    separate PDF-only fetch is needed when the caller specifically
    wants the PDF artifact.

    Discovers OA URLs via OpenAlex/Unpaywall, then tries each PDF
    source in the same priority order as ``_try_pdf_sources``. Caches
    the winning bytes when ``pdf_cache_dir`` is set.

    Returns ``(bytes, source_label)`` on success; ``None`` if no PDF
    can be found across any route.
    """
    clean = doi.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
    if not clean:
        return None

    if http_client is not None:
        client = http_client
        should_close = False
    else:
        client = httpx.AsyncClient(timeout=60.0, follow_redirects=True)
        should_close = True

    try:
        if pdf_cache_dir:
            from perspicacite.pipeline.download.pdf_cache import get_cached_pdf
            cached = get_cached_pdf(clean, pdf_cache_dir)
            if cached is not None:
                return cached, "pdf_cache"

        disc = await discover_paper_sources(clean, client, unpaywall_email)
        result = await _try_pdf_sources(
            clean,
            url,
            client,
            disc,
            unpaywall_email=unpaywall_email,
            wiley_tdm_token=wiley_tdm_token,
            aaas_api_key=aaas_api_key,
            rsc_api_key=rsc_api_key,
            springer_api_key=springer_api_key,
        )
        if result and pdf_cache_dir:
            from perspicacite.pipeline.download.pdf_cache import store_pdf
            store_pdf(clean, result[0], pdf_cache_dir, source=result[1])
        return result
    finally:
        if should_close:
            await client.aclose()


def _load_cached_references(doi: str) -> list[dict] | None:
    """Load cached references from the sections JSON file."""
    import json
    from pathlib import Path

    clean_doi = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/"):
        if clean_doi.startswith(prefix):
            clean_doi = clean_doi[len(prefix) :]

    cache_dir = Path("./data/papers")
    if not cache_dir.exists():
        return None

    refs_file = cache_dir / f"{clean_doi.replace('/', '_')}_refs.json"
    if refs_file.exists():
        try:
            return json.loads(refs_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            pass
    return None


if __name__ == "__main__":
    import asyncio

    # Offline smoke checks: no network, no client, no chroma_db.
    SMOKE_PDF = b"%PDF-1.7 " + b"x" * MIN_PLAUSIBLE_PDF_BYTES
    SMOKE_HTML = b"<!DOCTYPE html><html><body>Access options</body></html>" + b" " * 4096
    SMOKE_WALL = b"<html>cloudPMC-viewer-pow</html>" + b" " * 4096
    SMOKE_TEXT = ("word " * MIN_PLAUSIBLE_PDF_BYTES).encode()

    class _StubParser:
        """Parser stub returning a fixed text, so no PDF engine is loaded."""

        class _Parsed:
            text = "body " * MIN_EXTRACTED_TEXT_CHARS

        async def parse(self, _data: bytes) -> _StubParser._Parsed:
            """Return the fixed parse result for any bytes."""
            return self._Parsed()

    async def _check_parse() -> None:
        """A real PDF parses; a paywall page and a bot wall do not."""
        parser = _StubParser()
        assert await _parse_pdf_bytes(SMOKE_PDF, parser)
        assert await _parse_pdf_bytes(SMOKE_HTML, parser) is None
        assert await _parse_pdf_bytes(SMOKE_WALL, parser) is None
        assert await _parse_pdf_bytes(SMOKE_TEXT, parser)
        assert await _parse_pdf_bytes(b"%PDF-tiny", parser) is None

    assert not _is_non_document_body(SMOKE_PDF)
    assert _is_non_document_body(SMOKE_HTML)
    assert _is_non_document_body(SMOKE_WALL)
    assert not _is_non_document_body(SMOKE_TEXT)
    assert _merge_hosts(["a"], ["a", "b"]) == ["a", "b"]
    assert _throttled_hosts([{"status": STATUS_MISS, "host": "a.org"}]) == []
    assert _throttled_hosts([{"status": STATUS_RATE_LIMITED, "host": "a.org"}]) == ["a.org"]
    smoke_pc = _finalize(
        _none_result("10.0/x"),
        [{"source": "s", "status": STATUS_RATE_LIMITED, "host": "a.org"}],
        ["b.org"],
    )
    assert smoke_pc.rate_limited_hosts == ["a.org", "b.org"]
    assert len(smoke_pc.attempts) == 1
    assert smoke_pc.content_type == CONTENT_TYPE_NONE
    asyncio.run(_check_parse())
    print("unified.py smoke checks passed")

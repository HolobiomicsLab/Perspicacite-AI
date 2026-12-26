"""SciLEx adapter for Perspicacité v2.

This module provides an adapter to use SciLEx as a literature search provider.
Uses SciLEx's collection, then manually aggregates and converts to Papers.
"""

import asyncio
import contextlib
import json
import logging as _stdlib_logging
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

from perspicacite.config.credentials import credential_source, get_credential, redact
from perspicacite.logging import get_logger
from perspicacite.models.papers import Paper, PaperSource
from perspicacite.search.openalex_search import search_openalex
from perspicacite.search.source_pause import pause_source

logger = get_logger("perspicacite.search.scilex")


# Authoritative list of database/provider names callers can request. The
# names mirror the SciLEx dispatch table inside ``_scilex_search_sync`` plus
# the additional non-SciLEx providers wired into the domain aggregator
# (europepmc, ads, core, pubchem, inspire, google_scholar). The MCP layer filters
# user-supplied ``databases`` against this set before forwarding, so an
# unrecognised name is silently dropped rather than reaching providers.
KNOWN_DATABASES: frozenset[str] = frozenset({
    "arxiv",
    "crossref",
    "pubmed",
    "semantic_scholar",
    "openalex",
    "europepmc",
    "ads",
    "core",
    "ieee",
    "springer",
    "pubchem",
    "inspire",
    "dblp",
    "dblp_sparql",
    "google_scholar",
    "valency",
})


# Database name -> SciLEx collector name, and back.
_SCILEX_API_NAMES: dict[str, str] = {
    "semantic_scholar": "SemanticScholar",
    "openalex": "OpenAlex",
    "pubmed": "PubMed",
    "arxiv": "Arxiv",
    "ieee": "IEEE",
    "springer": "Springer",
    "dblp": "DBLP",
}
_DATABASE_NAMES = {collector: name for name, collector in _SCILEX_API_NAMES.items()}
# These collectors get no answer without a key.
_NEED_A_KEY = ("ieee", "springer")


# Registry credential whose value each SciLEx API receives as its ``api_key``.
# SciLEx's OpenAlex collector sends that value as ``mailto=``, so it receives
# the contact e-mail; the real OpenAlex key is added as ``api_key=`` by
# ``_bound_collector_requests`` (see ``_COLLECTOR_QUERY_CREDENTIALS``). APIs not
# listed here (arXiv, DBLP) take no credential.
# SCILEX_ARXIV_API_KEY / ARXIV_API_KEY / SCILEX_DBLP_API_KEY / DBLP_API_KEY are
# deliberately not read: SciLEx's arXiv and DBLP collectors send no key, a value
# only switched SciLEx's rate-limit tier (base.py get_rate_limit(has_api_key=)).
_SCILEX_API_CREDENTIALS: dict[str, str] = {
    "semantic_scholar": "semantic_scholar",
    "openalex": "contact_email",
    "pubmed": "ncbi",
    "springer": "springer",
    "ieee": "ieee",
}

# Credentials added as a query parameter to a SciLEx collector's requests:
# SciLEx collector name -> (registry name, query parameter, host suffix). The
# parameter is added only to URLs on that host and only when the URL does not
# already carry it.
_COLLECTOR_QUERY_CREDENTIALS: dict[str, tuple[str, str, str]] = {
    "OpenAlex": ("openalex", "api_key", "openalex.org"),
}

# F-33: cache the per-key validation result so we only hit SS once per
# adapter init (and not once per query).
_SS_KEY_CACHE: dict[str, bool] = {}

# How long a reaper thread will wait for abandoned backends before giving up on
# removing their scratch directory. Generous: the point is to bound the wait,
# not to race the backend.
_SCRATCH_REAP_TIMEOUT_S = 600.0

# SciLEx's collectors are synchronous.  A request-scoped event gives our
# wrapper a cooperative stop signal without modifying the installed package.
_LONG_RETRY_AFTER_S = 60
_BACKEND_COOLDOWNS: dict[str, tuple[float, dict[str, Any]]] = {}
_BACKEND_COOLDOWNS_LOCK = threading.Lock()

_PARTIAL_RESULTS_ADVICE = (
    "Results are partial: some databases (often Semantic Scholar's rate-limited "
    "public tier) did not finish within the time budget. Narrow the year range, "
    "add an API key, or query fewer databases for complete coverage."
)

_THROTTLE_ADVICE = (
    "One or more databases answered 429 and returned nothing, so this result "
    "count understates the literature — it is not evidence that the query has "
    "no matches. OpenAlex meters a daily credit budget that resets at midnight "
    "UTC; Semantic Scholar's public tier throttles hard without an API key. "
    "Wait for the reset, add a key, or query different databases."
)


def _remaining_budget(expires_at: float | None) -> float | None:
    """Seconds left before ``expires_at``, or None when there is no deadline."""
    if expires_at is None:
        return None
    return expires_at - time.monotonic()


def _paced_get(
    pacer: "AdaptivePacer",
    api_name: str,
    send: Any,
    url: str,
    kwargs: dict[str, Any],
    *,
    cancel_event: threading.Event,
    deadline_at: float | None,
) -> Any:
    """Send through ``pacer``, retrying a 429 while the deadline allows.

    Returns the last response; a final 429 is returned as is so the
    throttle warning still reports it.
    """
    attempt = 0
    while True:
        wait = pacer.reserve()
        remaining = _remaining_budget(deadline_at)
        if remaining is not None and wait >= remaining:
            cancel_event.set()
            raise TimeoutError("Perspicacite SciLEx collection deadline reached")
        if wait > 0 and cancel_event.wait(wait):
            raise TimeoutError("Perspicacite stopped abandoned SciLEx backend")
        remaining = _remaining_budget(deadline_at)
        if remaining is not None:
            kwargs["timeout"] = max(0.01, min(float(kwargs.get("timeout", 30.0)), remaining))
        response = send(url, **kwargs)
        if getattr(response, "status_code", None) != 429:
            pacer.on_success()
            return response
        retry_after = _header_number(getattr(response, "headers", {}) or {}, "retry-after")
        backoff = pacer.on_throttle(retry_after)
        attempt += 1
        remaining = _remaining_budget(deadline_at)
        logger.info(
            "scilex_adaptive_backoff",
            backend=api_name,
            attempt=attempt,
            interval_s=round(pacer.interval, 2),
            wait_s=round(backoff, 2),
        )
        if attempt > _ADAPTIVE_MAX_RETRIES or (remaining is not None and backoff >= remaining):
            return response


def _with_query_credential(
    url: str, kwargs: dict[str, Any], param: str, value: str, host_suffix: str
) -> str:
    """Return ``url`` with ``param=value`` added when it targets ``host_suffix``.

    The URL is left unchanged when its host is not ``host_suffix`` (or a
    subdomain of it), or when the URL query or a ``params`` keyword already
    carries ``param``.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host != host_suffix and not host.endswith("." + host_suffix):
        return url
    if param in dict(parse_qsl(parts.query, keep_blank_values=True)):
        return url
    params = kwargs.get("params")
    if isinstance(params, dict) and param in params:
        return url
    added = urlencode({param: value})
    query = f"{parts.query}&{added}" if parts.query else added
    return urlunsplit(parts._replace(query=query))


# Backends whose SciLEx collector passes ``year`` straight into an API that
# accepts a ``YYYY-YYYY`` range (Semantic Scholar ``year=``, OpenAlex
# ``publication_year:``). One ranged query replaces one query per year.
_RANGE_YEAR_BACKENDS = frozenset({"SemanticScholar", "OpenAlex"})
# Backends that must stay one query per year (arXiv builds a
# ``submittedDate:[YYYY...]`` filter, PubMed a ``YYYY/01/01[PDAT]`` filter).
# Their most recent years are kept so the collection fits the deadline;
# ~4 s per query covers arXiv's 3 s courtesy gap.
_PER_YEAR_CAPPED_BACKENDS = frozenset({"Arxiv", "PubMed"})
_PER_YEAR_QUERY_COST_S = 4.0
_DEFAULT_SEARCH_APIS = ("pubmed", "openalex")
_DEFAULT_YEAR_WINDOW = 25
_MAX_YEAR_SPAN = 30


def _resolve_year_bounds(
    year_min: int | None, year_max: int | None
) -> tuple[int, int]:
    """Return the bounded year span shared by direct and SciLEx searches."""
    current_year = datetime.now().year
    if year_min is not None and year_max is not None:
        low, high = year_min, year_max
    elif year_max is not None:
        low, high = year_max - _DEFAULT_YEAR_WINDOW, year_max
    elif year_min is not None:
        low, high = year_min, current_year
    else:
        low, high = current_year - _DEFAULT_YEAR_WINDOW, current_year
    if low > high:
        low, high = high, low
    return max(low, high - _MAX_YEAR_SPAN + 1), high


class AdaptivePacer:
    """Process-wide request spacing that adapts to HTTP 429 (AIMD).

    Semantic Scholar allows about 1 request/s per key, and a key shared with
    another consumer answers 429 sooner. Instead of giving up, requests are
    spaced by ``interval``: a 429 doubles it (up to ``max_interval``, or the
    server's ``Retry-After`` when larger) and the request is retried while the
    caller's deadline allows; each success shortens it by ``decay`` down to
    ``min_interval``. Slower, but the backend still contributes.
    """

    def __init__(
        self,
        min_interval: float = 1.0,
        max_interval: float = 16.0,
        decay: float = 0.85,
    ) -> None:
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.decay = decay
        self.interval = min_interval
        self._next_at = 0.0
        self._lock = threading.Lock()

    def reserve(self) -> float:
        """Claim the next send slot; return how long the caller must wait."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_at)
            self._next_at = start + self.interval
            return start - now

    def on_success(self) -> None:
        with self._lock:
            self.interval = max(self.min_interval, self.interval * self.decay)

    def on_throttle(self, retry_after_s: float | None = None) -> float:
        """Back off after a 429; return the wait before the retry."""
        with self._lock:
            self.interval = min(self.max_interval, self.interval * 2)
            wait = self.interval
            if isinstance(retry_after_s, (int, float)) and retry_after_s > wait:
                wait = min(float(retry_after_s), self.max_interval * 4)
            self._next_at = max(self._next_at, time.monotonic() + wait)
            return wait

    def reset(self) -> None:
        with self._lock:
            self.interval = self.min_interval
            self._next_at = 0.0


# One pacer per backend that throttles per key, shared by every search in
# the process (concurrent searches share the key's rate limit).
_ADAPTIVE_PACERS: dict[str, AdaptivePacer] = {
    "SemanticScholar": AdaptivePacer(min_interval=1.0, max_interval=16.0),
}
# Retries of one request after 429, each spaced by the pacer.
_ADAPTIVE_MAX_RETRIES = 4


def _collapse_year_queries(
    queries_by_api: dict[str, list[dict]],
    years: list[int],
    collect_deadline_s: float | None,
) -> dict[str, list[dict]]:
    """Bound SciLEx's per-year fan-out without narrowing the year span.

    Range-capable backends get a single query covering ``years``; per-year
    backends keep their most recent years when a deadline would otherwise
    abandon them mid-span.
    """
    out: dict[str, list[dict]] = {}
    for api, queries in queries_by_api.items():
        if api in _RANGE_YEAR_BACKENDS and len(queries) > 1 and years:
            span = (
                str(years[0])
                if years[0] == years[-1]
                else f"{years[0]}-{years[-1]}"
            )
            seen: set[str] = set()
            collapsed = []
            for q in queries:
                key = repr(q.get("keyword"))
                if key in seen:
                    continue
                seen.add(key)
                collapsed.append({**q, "year": span})
            out[api] = collapsed
        elif api in _PER_YEAR_CAPPED_BACKENDS and collect_deadline_s is not None:
            cap = max(1, int(collect_deadline_s // _PER_YEAR_QUERY_COST_S))
            out[api] = queries[-cap:]
        else:
            out[api] = queries
    return out


def _header_number(headers: Any, name: str) -> int | float | None:
    """Return a numeric response header without assuming its exact type."""
    value = headers.get(name)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def _openalex_quota_from_headers(headers: Any) -> dict[str, Any]:
    """Translate OpenAlex credit headers into stable caller-facing fields."""
    return {
        "retry_after_s": _header_number(headers, "retry-after"),
        "remaining_credits": _header_number(headers, "x-ratelimit-remaining"),
        "credit_limit": _header_number(headers, "x-ratelimit-limit"),
        "credits_required": _header_number(
            headers, "x-ratelimit-credits-required"
        ),
        "remaining_usd": _header_number(
            headers, "x-ratelimit-remaining-usd"
        ),
        "prepaid_remaining_usd": _header_number(
            headers, "x-ratelimit-prepaid-remaining-usd"
        ),
    }


def _set_backend_cooldown(provider: str, quota: dict[str, Any]) -> None:
    """Skip a quota-blocked backend until its advertised retry time."""
    retry_after = quota.get("retry_after_s")
    if not isinstance(retry_after, (int, float)) or retry_after < _LONG_RETRY_AFTER_S:
        return
    warning = SciLExAdapter._build_throttle_warning(
        {provider: int(retry_after)}, openalex_quota=quota
    )
    with _BACKEND_COOLDOWNS_LOCK:
        _BACKEND_COOLDOWNS[provider] = (
            time.monotonic() + float(retry_after),
            warning,
        )


def _get_backend_cooldown(provider: str) -> dict[str, Any] | None:
    """Return an active backend warning, expiring stale cooldowns eagerly."""
    with _BACKEND_COOLDOWNS_LOCK:
        cooldown = _BACKEND_COOLDOWNS.get(provider)
        if cooldown is None:
            return None
        expires_at, warning = cooldown
        if time.monotonic() >= expires_at:
            _BACKEND_COOLDOWNS.pop(provider, None)
            return None
        return dict(warning)


@contextlib.contextmanager
def _scratch_dir(report: dict) -> Iterator[str]:
    """Scratch directory that is reclaimed even when backends are abandoned.

    Removing it inline would race backend threads while they cooperatively wind
    down, which either raises (discarding results already collected) or leaves a
    tree that grows back. Hand pending work to a reaper instead.
    """
    path = tempfile.mkdtemp(prefix="perspicacite-scilex-")
    try:
        yield path
    finally:
        pending = report.get("pending")
        if pending:
            futures, executor = pending
            _reap_scratch_dir(path, futures, executor)
        else:
            shutil.rmtree(path, ignore_errors=True)


def _reap_scratch_dir(path: str, futures: list, executor: Any) -> None:
    """Remove a scratch directory once its abandoned backends stop writing.

    Removing the directory before an in-flight request observes cancellation
    either races it or leaves a tree that grows back. Wait off the request path.
    """

    def wait_then_remove() -> None:
        deadline = time.monotonic() + _SCRATCH_REAP_TIMEOUT_S
        for future in futures:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            with contextlib.suppress(Exception):
                future.exception(timeout=remaining)
        executor.shutdown(wait=False)
        shutil.rmtree(path, ignore_errors=True)
        still_there = os.path.exists(path)
        logger.info(
            "scilex_scratch_reaped", path=path, removed=not still_there
        )

    threading.Thread(
        target=wait_then_remove, name="scilex-scratch-reaper", daemon=True
    ).start()


def _ss_key_is_valid(api_key: str) -> bool:
    """Return True if the given Semantic Scholar API key still works.

    Hits the cheapest SS endpoint with a tiny query. Treats network errors
    as "assume valid" so a transient outage doesn't drop a good key.
    On 401/403 returns False so the caller can fall through to unauth mode.
    Result is cached per-key for the process lifetime.
    """
    if not api_key:
        return False
    cached = _SS_KEY_CACHE.get(api_key)
    if cached is not None:
        return cached
    try:
        import httpx
        r = httpx.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": "ping", "limit": 1, "fields": "title"},
            headers={"x-api-key": api_key},
            timeout=5.0,
        )
        valid = r.status_code not in (401, 403)
        _SS_KEY_CACHE[api_key] = valid
        return valid
    except Exception as exc:
        logger.debug("ss_key_validation_error_assume_valid", error=str(exc))
        return True


class _QuotaLogCapture(_stdlib_logging.Handler):
    """Captures SciLEx's stdlib-logger quota and throttle warnings.

    Two distinct signals, both logged by SciLEx via the root logger:

    * ``"PubMed API: Only N requests remaining in current period!"`` — a
      soft warning that a quota is running low. Recorded in
      ``last_remaining``.
    * ``"<Provider> API throttled (429)"`` — the backend refused the
      request outright, optionally with ``"Server Retry-After: Ns"``.
      Recorded in ``throttled_providers`` as ``{provider: retry_after_s}``
      (``None`` when the backend gave no Retry-After).

    The throttle signal matters because a throttled backend returns no
    records, and a search where *every* backend was throttled is
    otherwise indistinguishable from a query that genuinely matched
    nothing.
    """

    _QUOTA_RE = re.compile(r"Only (\d+) requests remaining")
    _THROTTLE_RE = re.compile(r"(\w+) API[: ].*throttled \(429\)", re.IGNORECASE)
    _RETRY_AFTER_RE = re.compile(r"Retry-After: (\d+)s")

    def __init__(self) -> None:
        super().__init__(level=_stdlib_logging.WARNING)
        self.last_remaining: int | None = None
        self.provider = "pubmed"
        self.throttled_providers: dict[str, int | None] = {}
        self.openalex_quota: dict[str, Any] | None = None

    def emit(self, record: _stdlib_logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            quota = self._QUOTA_RE.search(msg)
            if quota:
                self.last_remaining = int(quota.group(1))
            throttle = self._THROTTLE_RE.search(msg)
            if throttle:
                self._record_throttle(throttle.group(1), msg)
        except Exception:
            pass

    def _record_throttle(self, provider: str, msg: str) -> None:
        """Record a throttled backend, keeping the longest Retry-After seen."""
        retry_after = self._RETRY_AFTER_RE.search(msg)
        seconds = int(retry_after.group(1)) if retry_after else None
        previous = self.throttled_providers.get(provider)
        if previous is None or (seconds is not None and seconds > previous):
            self.throttled_providers[provider] = seconds

    def capture_response(self, provider: str, response: Any) -> None:
        """Capture structured OpenAlex credit headers before raise_for_status."""
        if provider != "OpenAlex" or getattr(response, "status_code", None) != 429:
            return
        self.openalex_quota = _openalex_quota_from_headers(response.headers)
        retry_after = self.openalex_quota.get("retry_after_s")
        previous = self.throttled_providers.get(provider)
        if previous is None or (
            retry_after is not None and retry_after > previous
        ):
            self.throttled_providers[provider] = retry_after


@dataclass
class SciLExSearchResult:
    """Structured search result for the SciLEx adapter.

    ``dropped_apis`` lists any APIs the caller asked for that SciLEx
    doesn't know about. Surfaced upstream as a ``warnings`` field on
    MCP responses so external agents can tell their pick was partially
    honoured.
    """

    papers: list = field(default_factory=list)
    dropped_apis: list[str] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)


class SciLExAdapter:
    """Adapter to use SciLEx as a search provider."""

    name = "scilex"
    description = (
        "SciLEx multi-database academic literature search "
        "(Semantic Scholar, OpenAlex, PubMed, arXiv, DBLP)"
    )
    domains: ClassVar[list[str]] = ["general", "biomedical", "cs"]
    # SciLEx is itself a multi-API fan-out (4+ databases x every year in the
    # span, with per-API rate-limit retries), so it legitimately needs far
    # more than the 20s "reliable" budget — the aggregator was killing it
    # mid-collection (~24s) and returning zero results. "flaky" gives it
    # 2.25x (about 45s).
    tier: str = "flaky"
    retry: int = 0

    def __init__(
        self, api_config: dict[str, Any] | None = None, config: Any = None
    ):
        self._scilex_available = self._check_scilex()
        # Explicit per-API keys ({"springer": {"api_key": ...}}): the lowest
        # fallback, below every registry source.
        self.api_config = api_config or {}
        # Config the credential registry resolves against; None = active config.
        self._config = config
        # F-19 (audit 2026-05-16): per-database error visibility. Populated
        # by the most-recent search() call. ``{}`` means "no errors";
        # callers can check this to distinguish "the upstream API was
        # down" from "the query had no hits".
        self.last_errors_by_database: dict[str, str] = {}
        self._last_dropped_apis: list[str] = []
        self._last_quota_warning: dict | None = None
        # Populated when one or more backends answered 429 during the last
        # call. ``None`` means nothing was throttled — so a zero-result
        # search really was a zero-result query.
        self._last_rate_limit_block: dict | None = None
        # Populated when a collection deadline forced us to abandon one or
        # more slow backends and return partial results. ``None`` means the
        # last call collected from every requested backend to completion.
        self._last_partial_collection: dict | None = None
        # Generic provider warning read by DomainAwareAggregator. OpenAlex
        # quota warnings keep their existing dedicated field below.
        self.last_warning: dict[str, Any] | None = None

    @classmethod
    def from_config(cls, config: Any) -> "SciLExAdapter":
        """Build an adapter whose SciLEx keys resolve against ``config``.

        Every key goes through the credential registry (env > ``keys.<name>``
        > legacy config path) in :meth:`_build_api_config`.
        """
        return cls(config=config)

    def _check_scilex(self) -> bool:
        """Check if SciLEx is installed."""
        try:
            __import__("scilex")
            return True
        except ImportError:
            logger.warning("scilex_not_available")
            return False

    @property
    def not_searchable(self) -> dict[str, str]:
        """Say what each database that cannot be searched here needs.

        OpenAlex is asked directly, so it needs no package.
        """
        if not self._scilex_available:
            others = [name for name in _SCILEX_API_NAMES if name != "openalex"]
            return dict.fromkeys(others, "needs the scilex extra (uv sync --extra scilex)")
        without_key = [n for n in _NEED_A_KEY if not get_credential(n, self._config)]
        return {name: f"needs a key (keys.{name})" for name in without_key}

    async def search(
        self,
        query: str,
        max_results: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        apis: list[str] | None = None,
        article_type: str | None = None,
        collect_deadline_s: float | None = None,
    ) -> list[Paper]:
        """Public search entry point. Retries once with normalised title
        when a title-like query returns zero results.

        Without the optional SciLEx package only OpenAlex answers. See
        ``not_searchable`` for the other databases.

        ``collect_deadline_s`` caps how long we wait for the per-backend
        fan-out before returning whatever the *completed* backends produced.
        SciLEx is itself a multi-API, multi-year fan-out, and a single
        rate-limited backend (notably Semantic Scholar's public tier) can run
        far longer than the others. The domain aggregator wraps this call in
        an ``asyncio.wait_for`` that cancels — but cannot cancel the underlying
        thread — so without a soft deadline a slow backend made us return the
        already-collected results of the fast backends as nothing. With it we
        abandon stragglers and return partial results. ``None`` waits for every
        backend (legacy behaviour).
        """
        # The deadline is a budget for the whole call, not for each pass: the
        # normalize-retry below would otherwise take twice as long as the
        # caller's timeout and get cancelled, discarding both passes.
        expires_at = (
            time.monotonic() + collect_deadline_s
            if collect_deadline_s is not None
            else None
        )
        # Reset once per call, not once per pass, or a clean retry erases the
        # warning explaining why the first pass came back short. The worker
        # thread writes into this dict rather than onto self: it can outlive a
        # cancelled call, and adapter state would then leak into the next one.
        report: dict = {}
        self.last_errors_by_database = {}
        self._last_dropped_apis = []
        self._last_partial_collection = None
        self._last_quota_warning = None
        self._last_rate_limit_block = None
        self.last_warning = None

        out = await self._search_once(
            query=query,
            max_results=max_results,
            year_min=year_min,
            year_max=year_max,
            apis=apis,
            article_type=article_type,
            collect_deadline_s=collect_deadline_s,
            report=report,
        )
        self._last_partial_collection = report.get("partial_collection")
        if out:
            return out

        from perspicacite.search.title_normalize import is_titlelike, normalize_title
        if not is_titlelike(query):
            return out
        normalised = normalize_title(query)
        if normalised == query or len(normalised) < 4:
            return out

        remaining = _remaining_budget(expires_at)
        if remaining is not None and remaining <= 0:
            logger.info("scilex_normalize_retry_skipped_no_budget", original=query)
            return out

        logger.info(
            "scilex_normalize_retry",
            original=query,
            normalized=normalised,
        )
        retried = await self._search_once(
            query=normalised,
            max_results=max_results,
            year_min=year_min,
            year_max=year_max,
            apis=apis,
            article_type=article_type,
            collect_deadline_s=remaining,
            report=report,
            include_openalex=False,
        )
        self._last_partial_collection = report.get("partial_collection")
        for p in retried:
            if p.metadata is None:
                p.metadata = {}
            p.metadata["search_normalized_from"] = query
        return retried

    async def _search_once(
        self,
        *,
        query: str,
        max_results: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        apis: list[str] | None = None,
        article_type: str | None = None,
        collect_deadline_s: float | None = None,
        report: dict | None = None,
        include_openalex: bool = True,
    ) -> list[Paper]:
        """Internal: do one actual search pass without normalize-retry."""
        requested = list(_DEFAULT_SEARCH_APIS if apis is None else apis)
        use_openalex = include_openalex and "openalex" in requested
        scilex_apis = [api for api in requested if api != "openalex"]
        low_year, high_year = _resolve_year_bounds(year_min, year_max)

        openalex_task = None
        if use_openalex:
            openalex_task = self._search_openalex_direct(
                query, max_results, low_year, high_year
            )

        scilex_task = None
        if scilex_apis and not self._scilex_available:
            logger.warning("scilex_not_available_fallback", not_searched=scilex_apis)
        if scilex_apis and self._scilex_available:
            scilex_task = asyncio.to_thread(
                self._scilex_search_sync,
                query,
                max_results,
                year_min,
                year_max,
                scilex_apis,
                article_type,
                collect_deadline_s,
                report,
            )
        direct, collected = await self._await_search_tasks(
            openalex_task, scilex_task
        )
        papers = self._merge_search_results(direct, collected)
        if article_type:
            papers = self._filter_by_article_type(papers, article_type)
        return papers[:max_results]

    @staticmethod
    async def _await_search_tasks(
        openalex_task: Any | None, scilex_task: Any | None
    ) -> tuple[list[Paper], list[Paper]]:
        """Await the direct and SciLEx branches without serialising them."""
        if openalex_task is not None and scilex_task is not None:
            direct, collected = await asyncio.gather(openalex_task, scilex_task)
            return direct, collected
        if openalex_task is not None:
            return await openalex_task, []
        if scilex_task is not None:
            return [], await scilex_task
        return [], []

    async def _search_openalex_direct(
        self, query: str, max_results: int, year_min: int, year_max: int
    ) -> list[Paper]:
        """Run one free-text OpenAlex request and retain structured failures."""
        cooldown = _get_backend_cooldown("OpenAlex")
        if cooldown is not None:
            self._last_rate_limit_block = cooldown
            self.last_errors_by_database["openalex"] = "OpenAlex quota is exhausted"
            return []
        result = await search_openalex(
            query,
            max_results,
            year_min,
            year_max,
            config=self._config,
        )
        if result.error:
            self._record_openalex_error(result)
            return []
        return result.papers

    def _record_openalex_error(self, result: Any) -> None:
        """Expose a direct OpenAlex failure without hiding other backends."""
        error = str(result.error)
        self.last_errors_by_database["openalex"] = error
        if result.status_code == 429:
            quota = _openalex_quota_from_headers(result.headers)
            self._last_rate_limit_block = self._build_throttle_warning(
                {"OpenAlex": quota.get("retry_after_s")},
                openalex_quota=quota,
            )
            _set_backend_cooldown("OpenAlex", quota)
            return
        self.last_warning = {
            "kind": "database_error",
            "provider": "OpenAlex",
            "error": error,
            "advice": "Results are partial because OpenAlex could not be searched.",
        }

    def _merge_search_results(
        self, direct: list[Paper], collected: list[Paper]
    ) -> list[Paper]:
        """Merge direct-first results and preserve every discovery source."""
        merged: list[Paper] = []
        by_doi: dict[str, Paper] = {}
        by_title: dict[str, Paper] = {}
        for paper in self._interleave_search_results(direct, collected):
            doi_key = paper.doi.lower().strip() if paper.doi else ""
            title_key = self._normalize_title_for_dedupe(paper.title)
            kept = by_doi.get(doi_key) or by_title.get(title_key)
            if kept is not None:
                for source in paper.discovery_sources:
                    if source not in kept.discovery_sources:
                        kept.discovery_sources.append(source)
                continue
            merged.append(paper)
            if doi_key:
                by_doi[doi_key] = paper
            if title_key:
                by_title[title_key] = paper
        return merged

    @staticmethod
    def _interleave_search_results(
        direct: list[Paper], collected: list[Paper]
    ) -> list[Paper]:
        """Keep each backend's ranking while giving both space under the cap."""
        ordered: list[Paper] = []
        for index in range(max(len(direct), len(collected))):
            if index < len(direct):
                ordered.append(direct[index])
            if index < len(collected):
                ordered.append(collected[index])
        return ordered

    def _scilex_search_sync(
        self,
        query: str,
        max_results: int,
        year_min: int | None,
        year_max: int | None,
        apis: list[str] | None,
        article_type: str | None = None,
        collect_deadline_s: float | None = None,
        report: dict | None = None,
    ) -> list[Paper]:
        """Synchronous SciLEx search.

        ``report`` is a call-local dict for out-of-band results (partial-collection
        warning, still-running backends). The caller resets and reads it; this runs
        in a worker thread that can outlive its own call, so it must not write
        adapter state.
        """
        if report is None:
            report = {}
        from scilex.crawlers.aggregate import (
            ArxivtoZoteroFormat,
            DBLPtoZoteroFormat,
            IEEEtoZoteroFormat,
            OpenAlextoZoteroFormat,
            PubMedtoZoteroFormat,
            SemanticScholartoZoteroFormat,
            SpringertoZoteroFormat,
            deduplicate,
        )
        from scilex.crawlers.collector_collection import CollectCollection

        # Format converters
        api_converters = {
            "OpenAlex": OpenAlextoZoteroFormat,
            "SemanticScholar": SemanticScholartoZoteroFormat,
            "Arxiv": ArxivtoZoteroFormat,
            "PubMed": PubMedtoZoteroFormat,
            "IEEE": IEEEtoZoteroFormat,
            "Springer": SpringertoZoteroFormat,
            "DBLP": DBLPtoZoteroFormat,
        }

        # Semantic Scholar is not among the defaults: its public tier refuses
        # most calls, and each refusal costs the whole collection deadline.
        if apis is None:
            apis = list(_DEFAULT_SEARCH_APIS)

        # Defense in depth: SciLEx only knows the APIs in ``_SCILEX_API_NAMES``.
        # Callers sometimes pass the full user-selected provider list (e.g.
        # ``google_scholar``, ``europepmc``, ``core``) which would surface as
        # KeyError('google_scholar') inside SciLEx. Filter them out — those
        # providers are handled by the domain_aggregator directly.
        _unknown = [a for a in apis if a not in _SCILEX_API_NAMES]
        if _unknown:
            logger.info(
                "scilex_filtered_non_scilex_apis",
                filtered=_unknown,
                kept=[a for a in apis if a in _SCILEX_API_NAMES],
            )
        # Stash on self so search_with_warnings can include this list
        # in its structured result. Cleared at the start of each call.
        self._last_dropped_apis = list(_unknown)
        apis = [a for a in apis if a in _SCILEX_API_NAMES]
        active_cooldowns = {
            api: warning
            for api in apis
            if (warning := _get_backend_cooldown(_SCILEX_API_NAMES[api])) is not None
        }
        if active_cooldowns:
            apis = [api for api in apis if api not in active_cooldowns]
            self._last_rate_limit_block = next(iter(active_cooldowns.values()))
            logger.warning(
                "scilex_backends_in_cooldown",
                backends=sorted(active_cooldowns),
            )
        if not apis:
            # User explicitly selected only non-SciLEx databases — SciLEx has
            # nothing to do; return empty cleanly so callers can handle it.
            logger.info("scilex_no_supported_apis_selected", filtered=_unknown)
            return []

        # Build the list of years to query. SciLEx's queryCompositor treats
        # this as DISCRETE years (one query per element, via product()), NOT a
        # [min, max] range — so we must expand to EVERY year in the span.
        # Otherwise [2023, 2026] queries only 2023 and 2026, silently skipping
        # 2024-2025 (and collapsing to 2023 since the current year is sparse).
        #
        # Default span is a 25-year window ending at the current year (bug B-3
        # in the 2026-05-25 audit: a ~3-year default silently excluded
        # foundational literature). The per-year fan-out this implies is
        # collapsed after queryCompositor for backends that accept a native
        # year range (see _collapse_year_queries), and capped for the others.
        _lo, _hi = _resolve_year_bounds(year_min, year_max)
        years = list(range(_lo, _hi + 1))
        capitalized_apis = [_SCILEX_API_NAMES.get(a, a) for a in apis]

        with _scratch_dir(report) as tmpdir:
            # Configure SciLEx
            main_config = {
                "collect_name": "perspicacite_search",
                "output_dir": tmpdir,
                "keywords": [[query], []],
                "apis": capitalized_apis,
                "years": years,
                "fields": [],
                "collect_type": "references",
                "zotero": False,
                "zotero_id": "",
                "zotero_key": "",
            }

            api_config = self._build_api_config(apis)

            _quota = _QuotaLogCapture()
            _root_logger = _stdlib_logging.getLogger()
            _root_logger.addHandler(_quota)
            try:
                # Phase 1: Collect — backends run concurrently; a single
                # backend failure does not poison the aggregate.
                logger.info("scilex_collection_start", query=query, apis=apis)
                collector = CollectCollection(main_config, api_config)

                queries_by_api = _collapse_year_queries(
                    collector.queryCompositor(), years, collect_deadline_s
                )

                successful_backends, failed_backends = self._collect_all_backends(
                    collector=collector,
                    queries_by_api=queries_by_api,
                    max_results=max_results,
                    collect_deadline_s=collect_deadline_s,
                    report=report,
                    response_observer=_quota.capture_response,
                )

                if failed_backends:
                    logger.warning(
                        "scilex_collection_partial",
                        failed=failed_backends,
                        succeeded=successful_backends,
                        note="Results from successful backends will still be returned.",
                    )

                # Phase 2: Manual aggregation
                logger.info("scilex_aggregation_start")
                repo_path = Path(tmpdir) / "perspicacite_search"

                if not repo_path.exists():
                    logger.warning(
                        "scilex_no_results_dir",
                        note="No backend produced output; all backends failed.",
                    )
                    return []

                all_records = []

                # Walk through API directories
                for api_dir in repo_path.iterdir():
                    if not api_dir.is_dir():
                        continue
                    if api_dir.name in ["config_used.yml", "citation_cache.db"]:
                        continue

                    api_name = api_dir.name
                    converter = api_converters.get(api_name)

                    if not converter:
                        logger.warning("scilex_no_converter_for_api", api=api_name)
                        continue

                    backend_records_before = len(all_records)

                    # Process each query directory
                    for query_dir in api_dir.iterdir():
                        if not query_dir.is_dir():
                            continue

                        # Process each result file
                        for result_file in query_dir.iterdir():
                            if not result_file.is_file():
                                continue

                            try:
                                with open(result_file) as f:
                                    data = json.load(f)

                                # Handle different response formats
                                if isinstance(data, dict) and "results" in data:
                                    papers_list = data["results"]
                                elif isinstance(data, list):
                                    papers_list = data
                                else:
                                    continue

                                # Convert each paper to Zotero format
                                for paper_data in papers_list:
                                    try:
                                        zotero_record = converter(paper_data)
                                        zotero_record["archive"] = api_name
                                        all_records.append(zotero_record)
                                    except Exception as conv_error:
                                        logger.debug(
                                            "scilex_conversion_error",
                                            api=api_name,
                                            error=str(conv_error),
                                        )
                                        continue

                            except Exception as e:
                                logger.debug(
                                    "scilex_result_file_read_error",
                                    file=str(result_file),
                                    error=str(e),
                                )
                                continue

                    backend_count = len(all_records) - backend_records_before
                    logger.info(
                        "scilex_backend_ok",
                        backend=api_name,
                        results=backend_count,
                    )


                logger.info("scilex_collected_records", count=len(all_records))

                if not all_records:
                    logger.warning("scilex_no_results", query=query)
                    return []

                # === Build a pre-dedupe archive map ===
                # We need to remember EVERY archive (e.g. "pubmed",
                # "openalex") that returned each paper, so the UI's
                # Retrieval panel can show "pubmed 30, openalex 80" instead
                # of attributing every paper to the single archive that
                # happened to survive SciLEx's DOI dedupe. Key by DOI when
                # present, else by normalized title.
                pre_archives_by_doi: dict[str, set[str]] = {}
                pre_archives_by_title: dict[str, set[str]] = {}
                for rec in all_records:
                    _arch = (rec.get("archive") or "unknown")
                    _arch_norm = str(_arch).lower().replace("-", "_")
                    if _arch_norm == "unknown":
                        continue
                    _doi = (rec.get("DOI") or "").strip().lower()
                    if _doi:
                        pre_archives_by_doi.setdefault(_doi, set()).add(_arch_norm)
                    else:
                        _title = (rec.get("title") or "").strip().lower()[:120]
                        if _title:
                            pre_archives_by_title.setdefault(_title, set()).add(_arch_norm)

                # Create DataFrame
                df = pd.DataFrame(all_records)

                # Deduplicate
                try:
                    df_deduped = deduplicate(df)
                    logger.info("scilex_deduplicated", before=len(df), after=len(df_deduped))
                except Exception as e:
                    logger.debug(f"Deduplication error: {e}")
                    df_deduped = df

                # Rank the deduped pool by SciLEx's composite relevance score
                # (keywords 45% + quality 25% + itemtype 20% + citations 10%),
                # globally across databases AND years. SciLEx collects
                # year-by-year and our manual aggregation kept collection
                # order, so a plain head(max_results) returned only the
                # earliest year's block. Sorting by relevance here lets the
                # most on-topic papers (any year) survive the later truncation.
                try:
                    from scilex.aggregate_collect import _apply_relevance_ranking
                    df_deduped = _apply_relevance_ranking(
                        df_deduped,
                        keyword_groups=main_config["keywords"],
                        top_n=None,  # truncation happens after post-filters below
                        has_citations=True,
                        config=main_config,
                    )
                except Exception as e:
                    logger.debug(f"Relevance ranking skipped: {e}")

                # Convert to Paper models
                papers = self._map_dataframe_to_papers(df_deduped)

                # F-4: second-pass dedup by normalized title to catch
                # records that survived SciLEx's DOI-only dedup because the
                # two sources returned different DOIs (or one had None) for
                # the same paper. Casing + punctuation + whitespace are
                # collapsed before comparison.
                papers = self._dedupe_by_normalized_title(papers)

                # === Re-attach multi-archive provenance ===
                # After SciLEx's internal dedupe we only know the surviving
                # record's archive. Cross-reference with our pre-dedupe map
                # to recover the full set of archives that returned each
                # paper.
                for _p in papers:
                    _archives: set[str] = set()
                    if _p.doi:
                        _archives = pre_archives_by_doi.get(_p.doi.lower().strip(), set())
                    if not _archives and _p.title:
                        _archives = pre_archives_by_title.get(
                            _p.title.strip().lower()[:120], set()
                        )
                    if _archives:
                        _p.discovery_sources = sorted(_archives)

                # Post-filter by article_type
                if article_type:
                    papers = self._filter_by_article_type(papers, article_type)

                logger.info("scilex_collection_complete", query=query, found=len(papers))
                return papers[:max_results]

            except Exception as e:
                logger.error(
                    "scilex_collection_error", error=redact(str(e), self._config)
                )
                raise

            finally:
                _root_logger.removeHandler(_quota)
                # Surface the quota warning so search_with_warnings can include it.
                if _quota.last_remaining is not None and _quota.last_remaining < 10:
                    self._last_quota_warning = {
                        "kind": "rate_limit_low",
                        "provider": "pubmed",
                        "remaining": _quota.last_remaining,
                        "advice": (
                            "Set NCBI_API_KEY (or keys.ncbi) to lift quota from "
                            "3 r/s to 10 r/s. "
                            "Without a key, SciLEx is throttled aggressively."
                        ),
                    }
                if _quota.throttled_providers:
                    throttle_warning = self._build_throttle_warning(
                        _quota.throttled_providers,
                        openalex_quota=_quota.openalex_quota,
                    )
                    existing_kind = (self._last_rate_limit_block or {}).get("kind")
                    if existing_kind != "openalex_quota_exhausted":
                        self._last_rate_limit_block = throttle_warning
                    logger.warning(
                        "scilex_backends_throttled",
                        providers=sorted(_quota.throttled_providers),
                        note=(
                            "These backends returned 429 and contributed no "
                            "records. A low or zero result count reflects the "
                            "throttling, not an empty literature."
                        ),
                    )

    @staticmethod
    def _build_throttle_warning(
        throttled: dict[str, int | None],
        *,
        openalex_quota: dict[str, Any] | None = None,
    ) -> dict:
        """Shape throttled-backend data into a caller-facing warning.

        Args:
            throttled: ``{provider: retry_after_seconds_or_None}`` as
                collected by :class:`_QuotaLogCapture`.

        Returns:
            A warning dict in the same shape as the other entries in
            ``SciLExSearchResult.warnings``.
        """
        longest_wait = max(
            (seconds for seconds in throttled.values() if seconds is not None),
            default=None,
        )
        if openalex_quota is not None:
            return {
                "kind": "openalex_quota_exhausted",
                "provider": "OpenAlex",
                "providers": sorted(throttled),
                **openalex_quota,
                "advice": _THROTTLE_ADVICE,
            }
        return {
            "kind": "rate_limit_blocked",
            "providers": sorted(throttled),
            "retry_after_s": longest_wait,
            "advice": _THROTTLE_ADVICE,
        }

    def _collect_all_backends(
        self,
        collector: Any,
        queries_by_api: dict[str, list[dict]],
        max_results: int,
        collect_deadline_s: float | None = None,
        report: dict | None = None,
        response_observer: Any | None = None,
    ) -> tuple[list[str], list[str]]:
        """Fan out per-backend collection concurrently via ThreadPoolExecutor.

        One backend's failure (network error, rate-limit, missing API key) is
        isolated by _collect_from_backend; this helper makes the fan-out
        parallel so wall time equals the slowest backend, not the sum of all
        backends.

        Args:
            collector: SciLEx CollectCollection instance.
            queries_by_api: Mapping from capitalized backend name to the list
                of raw query dicts as returned by collector.queryCompositor().
            max_results: User-requested result cap; used to compute
                max_articles_per_query (= max_results * 2) per existing pattern.
            collect_deadline_s: Soft wall-clock budget. When set, stop waiting
                for stragglers after this many seconds and return whatever the
                completed backends produced. Stragglers receive a cooperative
                cancellation signal checked between queries and requests; an
                in-flight HTTP request may finish before the thread exits.
                ``None`` waits for every backend (legacy behaviour).
            report: Call-local dict for out-of-band results. Populated with
                ``partial_collection`` when the deadline abandoned a backend and
                with ``pending`` (unfinished futures + their executor) so the
                caller can reclaim the scratch directory later. Deliberately not
                stored on ``self``: this runs in a worker thread that can outlive
                its own call, so instance state would leak into the next search.

        Returns:
            (successful_backends, failed_backends) — mutable lists populated
            during concurrent dispatch. CPython's GIL makes list.append
            thread-safe. A backend that neither succeeded nor failed by the
            time we return was abandoned at the deadline.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        successful: list[str] = []
        failed: list[str] = []
        cancel_event = threading.Event()
        deadline_at = (
            time.monotonic() + collect_deadline_s
            if collect_deadline_s is not None
            else None
        )

        def build_collect_list(api_name: str, queries: list[dict]) -> list[dict]:
            api_collect_list = []
            for idx, query_dict in enumerate(queries):
                # Copy to avoid mutating the caller's dicts across threads.
                query_dict = dict(query_dict)
                query_dict["id_collect"] = idx
                query_dict["total_art"] = 0
                query_dict["last_page"] = 0
                query_dict["coll_art"] = 0
                query_dict["state"] = 0
                query_dict["max_articles_per_query"] = max_results * 2
                api_collect_list.append({"query": query_dict, "api": api_name})
            return api_collect_list

        api_lists = {
            api_name: build_collect_list(api_name, queries)
            for api_name, queries in queries_by_api.items()
        }

        if not api_lists:
            return successful, failed

        # Concurrent fan-out — each backend runs in its own thread.
        # _collect_from_backend swallows collector exceptions and appends to
        # the shared lists. CPython list.append is GIL-safe.
        #
        # We deliberately do NOT use ``with ThreadPoolExecutor(...)`` here: its
        # __exit__ calls shutdown(wait=True), which would block on a slow
        # straggler and defeat the deadline. The caller reaps the scratch
        # directory once cooperatively cancelled backends stop.
        executor = ThreadPoolExecutor(max_workers=len(api_lists))
        futures = {
            executor.submit(
                self._collect_from_backend,
                collector=collector,
                api_name=api_name,
                api_collect_list=api_collect_list,
                successful_backends=successful,
                failed_backends=failed,
                cancel_event=cancel_event,
                deadline_at=deadline_at,
                response_observer=response_observer,
            ): api_name
            for api_name, api_collect_list in api_lists.items()
        }
        try:
            for f in as_completed(futures, timeout=collect_deadline_s):
                # _collect_from_backend catches collector errors; surface any
                # unexpected helper-level exceptions here.
                f.result()
        except TimeoutError:  # concurrent.futures.TimeoutError is this alias
            cancel_event.set()
            pending = [fut for fut in futures if not fut.done()]
            abandoned = sorted(futures[fut] for fut in pending)
            logger.warning(
                "scilex_collect_deadline_partial",
                deadline_s=collect_deadline_s,
                abandoned=abandoned,
                completed=sorted(successful),
                note=(
                    "Returning partial results from completed backends; slow "
                    "backends were abandoned to avoid the outer provider timeout "
                    "discarding everything."
                ),
            )
            if abandoned and report is not None:
                report["partial_collection"] = {
                    "kind": "partial_results_timeout",
                    "abandoned": abandoned,
                    "completed": sorted(successful),
                    "advice": _PARTIAL_RESULTS_ADVICE,
                }
            if pending and report is not None:
                # The caller owns the scratch directory these threads still write
                # to, so it decides when it can be reclaimed.
                report["pending"] = (pending, executor)
                return list(successful), list(failed)
        finally:
            if report is None or "pending" not in report:
                executor.shutdown(wait=False)

        # Snapshot: abandoned threads keep appending to the live lists.
        return list(successful), list(failed)

    def _run_collect_queries(
        self,
        collector: Any,
        api_name: str,
        api_collect_list: list[dict],
        cancel_event: threading.Event,
        deadline_at: float | None,
        response_observer: Any | None,
    ) -> bool:
        """Run a backend cooperatively, stopping between queries and requests."""
        if not isinstance(getattr(collector, "main_config", None), dict):
            collector.run_job_collects(api_collect_list)
            return not cancel_event.is_set()

        from scilex.crawlers.collector_collection import api_collectors

        backend_stop = threading.Event()
        for item in api_collect_list:
            if cancel_event.is_set() or backend_stop.is_set():
                return False
            data_query = item["query"]
            api_config = collector.api_config.get(api_name, {})
            api_key = api_config.get("api_key")
            collector_class = api_collectors[api_name]
            if api_name == "Elsevier" and api_config.get("inst_token"):
                current = collector_class(
                    data_query,
                    collector.get_current_repo(),
                    api_key,
                    api_config["inst_token"],
                )
            else:
                current = collector_class(
                    data_query, collector.get_current_repo(), api_key
                )

            if api_name == "SemanticScholar":
                current.rate_limit = min(float(current.rate_limit), 1.0)
            self._bound_collector_requests(
                current=current,
                api_name=api_name,
                cancel_event=cancel_event,
                backend_stop=backend_stop,
                deadline_at=deadline_at,
                response_observer=response_observer,
                query_credentials=self._collector_query_credentials(api_name),
            )
            try:
                current.runCollect()
            finally:
                current.close_session()
            if cancel_event.is_set() or backend_stop.is_set():
                return False
        return True

    def _collector_query_credentials(
        self, api_name: str
    ) -> tuple[str, str, str] | None:
        """``(param, value, host_suffix)`` to add to ``api_name``'s requests, or None."""
        entry = _COLLECTOR_QUERY_CREDENTIALS.get(api_name)
        if entry is None:
            return None
        credential, param, host_suffix = entry
        value = get_credential(credential, self._config)
        if not value:
            return None
        return param, value, host_suffix

    @staticmethod
    def _bound_collector_requests(
        *,
        current: Any,
        api_name: str,
        cancel_event: threading.Event,
        backend_stop: threading.Event,
        deadline_at: float | None,
        response_observer: Any | None,
        query_credentials: tuple[str, str, str] | None = None,
    ) -> None:
        """Add deadline checks around an installed SciLEx collector's requests.

        ``query_credentials`` (``param``, ``value``, ``host_suffix``) adds a
        credential query parameter to every request to that host, e.g. the
        OpenAlex ``api_key`` that SciLEx itself never sends.
        """
        original_get = current.session.get

        def bounded_get(url: str, **kwargs: Any) -> Any:
            if query_credentials is not None:
                url = _with_query_credential(url, kwargs, *query_credentials)
            remaining = _remaining_budget(deadline_at)
            if cancel_event.is_set() or (remaining is not None and remaining <= 0):
                cancel_event.set()
                raise TimeoutError("Perspicacite SciLEx collection deadline reached")
            if remaining is not None:
                configured_timeout = float(kwargs.get("timeout", 30.0))
                kwargs["timeout"] = max(0.01, min(configured_timeout, remaining))
            pacer = _ADAPTIVE_PACERS.get(api_name)
            if pacer is None:
                response = original_get(url, **kwargs)
            else:
                response = _paced_get(
                    pacer, api_name, original_get, url, kwargs,
                    cancel_event=cancel_event, deadline_at=deadline_at,
                )
            if response_observer is not None:
                response_observer(api_name, response)
            if getattr(response, "status_code", None) == 429:
                if api_name == "OpenAlex":
                    _set_backend_cooldown(api_name, _openalex_quota_from_headers(response.headers))
                else:
                    pause_source(
                        _DATABASE_NAMES.get(api_name, api_name.lower()),
                        _header_number(response.headers or {}, "retry-after"),
                    )
                backend_stop.set()
            return response

        current.session.get = bounded_get
        original_call = current.api_call_decorator

        def bounded_call(
            url: str, max_retries: int = 3, headers: Any | None = None
        ) -> Any:
            if cancel_event.is_set() or backend_stop.is_set():
                raise TimeoutError("Perspicacite stopped abandoned SciLEx backend")
            bounded_retries = 1 if deadline_at is not None else max_retries
            return original_call(
                url, max_retries=bounded_retries, headers=headers
            )

        current.api_call_decorator = bounded_call

    def _collect_from_backend(
        self,
        collector: Any,
        api_name: str,
        api_collect_list: list[dict],
        successful_backends: list[str],
        failed_backends: list[str],
        cancel_event: threading.Event | None = None,
        deadline_at: float | None = None,
        response_observer: Any | None = None,
    ) -> None:
        """Collect results from a single backend, logging loudly on failure.

        Failures are caught and logged at WARNING level so that a single
        broken backend (network error, missing API key, rate-limit) does not
        poison the aggregate — the remaining backends' results are still
        returned to the caller.

        Args:
            collector: SciLEx CollectCollection instance.
            api_name: Capitalized backend name ("SemanticScholar", "OpenAlex", …).
            api_collect_list: Query dicts prepared for this backend.
            successful_backends: Mutable list; this backend's name is appended
                on success so the caller can log a summary.
            failed_backends: Mutable list; this backend's name is appended on
                failure so the caller can log a summary and warn the user.
        """
        if cancel_event is None:
            cancel_event = threading.Event()
        try:
            logger.info("scilex_backend_collect_start", backend=api_name)
            completed = self._run_collect_queries(
                collector=collector,
                api_name=api_name,
                api_collect_list=api_collect_list,
                cancel_event=cancel_event,
                deadline_at=deadline_at,
                response_observer=response_observer,
            )
            if not completed:
                logger.info("scilex_backend_collect_cancelled", backend=api_name)
                return
            logger.info("scilex_backend_collect_ok", backend=api_name)
            successful_backends.append(api_name)
        except Exception as api_error:
            logger.warning(
                "scilex_backend_failed",
                backend=api_name,
                error=redact(str(api_error), self._config),
                note=(
                    "This backend's results will be absent from the aggregate. "
                    "Other backends are unaffected."
                ),
            )
            failed_backends.append(api_name)

    def _filter_by_article_type(self, papers: list[Paper], article_type: str) -> list[Paper]:
        """Post-filter papers by article type.

        Uses metadata.type (from SciLex itemType) when available, falls back to
        title/journal keyword heuristics.
        """
        type_lower = article_type.lower().strip()

        # Map user-friendly type names to Zotero itemType values
        type_map = {
            "review": ["journalarticle"],  # Reviews are journalArticle + keyword match
            "article": ["journalarticle"],
            "conference": ["conferencepaper", "proceedings-article"],
            "preprint": ["preprint", "manuscript"],
        }
        match_types = type_map.get(type_lower, [type_lower])

        # Keyword heuristics for reviews
        review_kw = {"review", "reviews", "survey", "surveys", "systematic review"}

        filtered = []
        for p in papers:
            meta_type = (p.metadata.get("type") or "").lower()

            # For "review": match journalArticle + review keyword
            if type_lower == "review":
                if any(t in meta_type for t in match_types):
                    title_lower = (p.title or "").lower()
                    journal_lower = (p.journal or "").lower()
                    if any(kw in title_lower for kw in review_kw) or any(
                        kw in journal_lower for kw in review_kw
                    ):
                        filtered.append(p)
                continue

            # For other types: match by itemType
            if any(t in meta_type for t in match_types):
                filtered.append(p)

        return filtered

    @staticmethod
    def _normalize_title_for_dedupe(title: str | None) -> str:
        """Collapse a title to its dedupe fingerprint.

        Lowercased, ASCII-folded, leading articles stripped, all
        non-alphanumeric characters dropped, then truncated to 120 chars.
        Two records that differ only in casing, punctuation, or a leading
        "The"/"A"/"An" produce the same fingerprint.
        """
        if not title:
            return ""
        import re as _re
        import unicodedata as _ud
        s = _ud.normalize("NFKD", str(title)).encode("ascii", "ignore").decode("ascii")
        s = s.lower().strip()
        # Strip a single leading article — surprisingly common variant.
        for art in ("the ", "a ", "an "):
            if s.startswith(art):
                s = s[len(art):]
                break
        s = _re.sub(r"[^a-z0-9]+", "", s)
        return s[:120]

    def _dedupe_by_normalized_title(self, papers: list[Paper]) -> list[Paper]:
        """Keep the first paper for each normalized-title key. Records with
        empty titles are passed through unchanged."""
        seen: set[str] = set()
        out: list[Paper] = []
        for p in papers:
            key = self._normalize_title_for_dedupe(p.title)
            if not key:
                out.append(p)
                continue
            if key in seen:
                logger.debug("scilex_title_dedup_drop", title=p.title[:80])
                continue
            seen.add(key)
            out.append(p)
        return out

    def _build_api_config(self, apis: list[str]) -> dict[str, Any]:
        """Build API configuration dict for SciLEx.

        Note: SciLEx uses capitalized API names (e.g., "SemanticScholar") as keys,
        not uppercase env var names.
        """
        config = {}
        for api in apis:
            scilex_api_name = _SCILEX_API_NAMES.get(api, api)
            credential = _SCILEX_API_CREDENTIALS.get(api)
            registry_key = (
                get_credential(credential, self._config) if credential else None
            )
            api_key = registry_key or self.api_config.get(api, {}).get("api_key")

            if api_key:
                # F-33: Validate the key before handing it to SciLEx. If the
                # configured Semantic Scholar key is rejected (stale / revoked),
                # drop it so the adapter falls through to the unauthenticated
                # public tier (still rate-limited but usable). Same pattern as
                # the F-29 snowball fix.
                if api == "semantic_scholar" and not _ss_key_is_valid(api_key):
                    logger.warning(
                        "scilex_ss_key_rejected",
                        api=scilex_api_name,
                        action="dropping_key_falling_through_to_unauth",
                    )
                    config[scilex_api_name] = {"api_key": ""}
                    continue
                config[scilex_api_name] = {"api_key": api_key}
                logger.debug(
                    "scilex_api_key_configured",
                    api=scilex_api_name,
                    credential=credential,
                    source=(
                        credential_source(credential, self._config)
                        if registry_key
                        else "api_config"
                    ),
                )
            else:
                # SciLEx ≥ 0.1 reads config[api]["api_key"] unconditionally
                # (it's wrapped in dict.get(...) on the inside but the outer
                # code does ``api_config[api]["api_key"]`` directly for some
                # collectors). Pass an empty string so it doesn't KeyError.
                # APIs that genuinely don't need a key (OpenAlex, Arxiv,
                # PubMed) still work with this.
                config[scilex_api_name] = {"api_key": ""}
                logger.debug(
                    "scilex_api_key_absent", api=scilex_api_name, credential=credential
                )
        return config

    def _map_dataframe_to_papers(self, df: pd.DataFrame) -> list[Paper]:
        """Map SciLEx aggregated DataFrame to Paper models."""
        papers = []
        for _, row in df.iterrows():
            try:
                paper = self._map_single_record(row)
                papers.append(paper)
            except Exception as e:
                logger.warning("scilex_map_error", error=str(e))
                continue
        return papers

    def _map_single_record(self, row: Any) -> Paper:
        """Map a single SciLEx record (Zotero format) to Paper model."""
        from perspicacite.models.papers import Author

        def safe_str(value, default=""):
            # SciLEx writes the literal string "NA" (see scilex/constants.py
            # MISSING_VALUE = "NA") whenever an upstream API returns no value.
            # Treat it as missing so downstream truthiness checks behave.
            if value is None:
                return default
            if isinstance(value, float) and pd.isna(value):
                return default
            if not value:
                return default
            s = str(value)
            if s.strip().lower() == "na":
                return default
            return s

        # Extract fields from Zotero format
        title = safe_str(row.get("title"), "Untitled")
        abstract = safe_str(row.get("abstractNote")) or safe_str(row.get("abstract"))

        # Parse authors (semicolon-separated in Zotero format: "Last1, First1; Last2, First2")
        authors = []
        author_field = safe_str(row.get("authors")) or safe_str(row.get("author"))
        if author_field:
            # Split by semicolon (handle both "; " and ";" separators)
            for author_str in author_field.replace("; ", ";").split(";"):
                author_str = author_str.strip()
                if not author_str:
                    continue
                # Zotero format is "Last, First"
                if "," in author_str:
                    parts = author_str.split(",", 1)
                    family = parts[0].strip()
                    given = parts[1].strip() if len(parts) > 1 else None
                    name = f"{given} {family}" if given else family
                else:
                    # Fallback: try to parse "First Last"
                    parts = author_str.rsplit(" ", 1)
                    if len(parts) == 2:
                        given = parts[0]
                        family = parts[1]
                        name = author_str
                    else:
                        name = author_str
                        given = None
                        family = None
                authors.append(Author(name=name, given=given, family=family))

        # Parse year from date
        year = None
        date_field = safe_str(row.get("date"))
        if date_field:
            with contextlib.suppress(ValueError, IndexError):
                year = int(date_field.split("-")[0])

        # Extract other fields
        doi = safe_str(row.get("DOI"))
        pmid = safe_str(row.get("pmid"))
        url = safe_str(row.get("url"))

        # Generate ID
        if doi:
            paper_id = f"doi:{doi}"
        elif pmid:
            paper_id = f"pmid:{pmid}"
        elif url:
            paper_id = url
        else:
            import hashlib
            paper_id = f"generated:{hashlib.md5(title.encode()).hexdigest()[:12]}"

        # Get citation count
        citation_count = None
        try:
            cit = row.get("citation_count", row.get("nb_citation"))
            if cit and not pd.isna(cit):
                citation_count = int(cit)
        except (ValueError, TypeError):
            pass

        return Paper(
            id=paper_id,
            title=title,
            authors=authors,
            abstract=abstract or None,
            year=year,
            journal=safe_str(row.get("publicationTitle")) or safe_str(row.get("journal")),
            doi=doi or None,
            pmid=pmid or None,
            url=url or None,
            pdf_url=safe_str(row.get("pdf_url")) or None,
            citation_count=citation_count,
            source=PaperSource.SCILEX,
            keywords=(
                [t.strip() for t in safe_str(row.get("tags")).split(", ")]
                if row.get("tags")
                else []
            ),
            metadata=(lambda _archive: {
                "archive": _archive,
                "type": safe_str(row.get("itemType")) or safe_str(row.get("type")),
                # Seed ``sources`` with the underlying SciLEx-internal API
                # (normalised: lowercase, "Semantic-Scholar" → "semantic_scholar").
                # The domain_aggregator will later append "scilex" to this list;
                # the UI strips "scilex" before rendering, so the user sees
                # the REAL upstream DB (pubmed / openalex / etc.) instead of
                # a useless "scilex" chip. When the same DOI is also returned
                # by a direct provider (europepmc, ads, ...), the merge in
                # domain_aggregator produces a true multi-DB ``sources_all``.
                "sources": (
                    [_archive.lower().replace("-", "_")]
                    if _archive and _archive != "unknown"
                    else []
                ),
            })(safe_str(row.get("archive"), "unknown")),
        )


    async def search_with_warnings(
        self,
        query: str,
        max_results: int = 50,
        year_min: int | None = None,
        year_max: int | None = None,
        article_type: str | None = None,
        apis: list[str] | None = None,
        databases: list[str] | None = None,
        collect_deadline_s: float | None = None,
    ) -> SciLExSearchResult:
        """Same as ``search`` but returns a structured result with warnings.

        Use this from MCP / API entry points where the caller benefits
        from knowing their api list was partially dropped. The plain
        ``search()`` method is unchanged for legacy callers that only
        want ``list[Paper]``.

        ``databases`` is the user-facing alias for ``apis`` used by the
        MCP surface; when both are passed, ``databases`` wins. Either is
        passed through to ``search`` which then filters to providers
        SciLEx actually dispatches to.
        """
        if databases is not None:
            apis = databases
        self._last_dropped_apis = []
        self._last_quota_warning = None
        self._last_rate_limit_block = None
        self._last_partial_collection = None
        self.last_warning = None
        papers = await self.search(
            query=query,
            max_results=max_results,
            year_min=year_min,
            year_max=year_max,
            article_type=article_type,
            apis=apis,
            collect_deadline_s=collect_deadline_s,
        )
        extra_warnings: list[dict] = []
        if self._last_quota_warning is not None:
            extra_warnings.append(self._last_quota_warning)
        if self._last_rate_limit_block is not None:
            extra_warnings.append(self._last_rate_limit_block)
        if self._last_partial_collection is not None:
            extra_warnings.append(self._last_partial_collection)
        if self.last_warning is not None:
            extra_warnings.append(self.last_warning)
        return SciLExSearchResult(
            papers=papers,
            dropped_apis=list(self._last_dropped_apis),
            warnings=extra_warnings,
        )


# For compatibility
SciLExSearchProvider = SciLExAdapter

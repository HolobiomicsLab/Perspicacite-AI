"""Domain-aware search aggregator with per-tier reliability policies."""

from __future__ import annotations

import asyncio
import time
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

from perspicacite.config.credentials import contact_email, get_credential, redact
from perspicacite.logging import get_logger
from perspicacite.search.article_types import check_article_type, is_of_type
from perspicacite.search.default_sources import default_databases
from perspicacite.search.domain_classifier import DomainClassifier
from perspicacite.search.source_pause import pause_remaining, paused_warning

if TYPE_CHECKING:
    from perspicacite.models.papers import Paper

logger = get_logger("perspicacite.search.domain_aggregator")

# SciLEx's own collection deadline must land inside the provider timeout that
# wraps it, or asyncio.wait_for cancels the call and the partial results it
# was meant to preserve are discarded anyway.
_SCILEX_DEADLINE_FRACTION = 0.8

# Sub-provider names SciLEx dispatches to internally. Exact standalone provider
# matches take precedence; SciLEx is the fallback for names without one.
_SCILEX_SUB_PROVIDERS = frozenset({
    "arxiv", "dblp", "pubmed", "semantic_scholar", "openalex", "ieee", "springer",
})

# Databases of ``search.enabled_providers``, under the names callers use.
_NOT_ENABLED = "is not in search.enabled_providers"
_CAN_BE_TURNED_OFF = ("europepmc", "core", "inspire", "pubchem", "ads", "google_scholar")

# The usual constant of reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009).
_RANK_CONSTANT = 60

# Public database names need not equal the implementation slot name.
_PROVIDER_NAME_ALIASES = {"dblp": "dblp_sparql"}
_SCILEX_NAME_ALIASES = {"dblp_sparql": "dblp"}

# Providers that already search PubMed. SciLEx's own PubMed route, slower and
# limited to exact phrases, is used in a search without named databases only
# when none of them runs.
_PUBMED_PROVIDERS = frozenset({"pubmed", "valency", "europepmc"})


def _default_scilex_apis(provider_names: set[str]) -> list[str]:
    """What SciLEx searches when no database is named.

    Semantic Scholar runs only when named: see ``default_sources``.
    """
    return ["openalex"] if provider_names & _PUBMED_PROVIDERS else ["openalex", "pubmed"]


class ProviderHealthTracker:
    """In-memory circuit breaker: skip providers with repeated failures."""

    FAILURE_THRESHOLD = 3
    COOLDOWN_S = 300.0  # 5 minutes

    def __init__(self) -> None:
        self._failures: dict[str, int] = {}
        self._tripped_at: dict[str, float] = {}

    def record_success(self, name: str) -> None:
        self._failures.pop(name, None)
        self._tripped_at.pop(name, None)

    def record_failure(self, name: str) -> None:
        self._failures[name] = self._failures.get(name, 0) + 1
        if self._failures[name] >= self.FAILURE_THRESHOLD and name not in self._tripped_at:
            self._tripped_at[name] = time.monotonic()
            logger.warning("provider_circuit_tripped", provider=name)

    def is_available(self, name: str) -> bool:
        if name not in self._tripped_at:
            return True
        if time.monotonic() - self._tripped_at[name] >= self.COOLDOWN_S:
            self._tripped_at.pop(name, None)
            self._failures.pop(name, None)
            logger.info("provider_circuit_reset", provider=name)
            return True
        return False


def _within_year_bounds(paper: Any, year_min: int | None, year_max: int | None) -> bool:
    """True if ``paper.year`` lies within [year_min, year_max].

    Papers with an unknown year are kept (missing publication metadata is common and
    dropping them would silently shrink recall). Used to enforce the year window on the
    merged results, since the window is not forwarded to the providers (see ``search``).
    """
    year = getattr(paper, "year", None)
    if year is None:
        return True
    if year_min is not None and year < year_min:
        return False
    return not (year_max is not None and year > year_max)


def _served_by(scilex: Any) -> frozenset[str]:
    """Databases that the SciLEx provider can search on this server."""
    return _SCILEX_SUB_PROVIDERS - set(getattr(scilex, "not_searchable", ()))


def _merge_by_rank(lists: list[list[Paper]]) -> list[Paper]:
    """Merge ranked lists with reciprocal rank fusion, and keep who found each paper.

    Lists put end to end showed only the first database as soon as it had enough papers.
    Here a paper that several databases rank high comes first. At equal scores, the
    databases take turns, in their order.
    """
    kept: dict[str, Paper] = {}
    scores: dict[str, float] = {}
    seen: list[set[str]] = [set() for _ in lists]
    for rank, row in enumerate(zip_longest(*lists), start=1):
        for paper, own in zip(row, seen, strict=True):
            if paper is None:
                continue
            key = paper.doi.lower().strip() if paper.doi else paper.title.lower().strip()[:80]
            first = kept.setdefault(key, paper)
            for source in paper.discovery_sources:
                if source not in first.discovery_sources:
                    first.discovery_sources.append(source)
            if key not in own:
                own.add(key)
                scores[key] = scores.get(key, 0.0) + 1 / (_RANK_CONSTANT + rank)
    return [kept[key] for key in sorted(kept, key=lambda key: -scores[key])]


class DomainAwareAggregator:
    """Routes queries to domain-appropriate providers and merges results."""

    def __init__(
        self,
        providers: list[Any],
        *,
        provider_timeout_s: float = 20.0,
        max_results_per_provider: int = 25,
        default_databases: list[str] | None = None,
        not_configured: dict[str, str] | None = None,
        always_ask: list[str] | None = None,
    ) -> None:
        self._providers = providers
        # What each database that this server cannot search needs.
        self._not_configured = not_configured or {}
        # Asked whatever the field of the question, when no database is named.
        self._always_ask = frozenset(always_ask or ())
        self._timeout_s = provider_timeout_s
        self._max_per = max_results_per_provider
        # ``search.default_databases``: replaces routing by domain when set.
        self._default_databases = list(default_databases or [])
        self._classifier = DomainClassifier()
        self._health = ProviderHealthTracker()
        self.last_warnings: list[dict[str, Any]] = []
        self.last_errors_by_database: dict[str, str] = {}

    @property
    def available(self) -> bool:
        return bool(self._providers)

    def _tier_timeout(self, tier: str) -> float:
        if tier == "external":
            return self._timeout_s * 1.5
        if tier == "flaky":
            return self._timeout_s * 2.25
        return self._timeout_s

    def _select_providers(self, domains: list[str]) -> list[Any]:
        domain_set = set(domains)
        selected = []
        for p in self._providers:
            p_domains = set(getattr(p, "domains", ["general"]))
            name = getattr(p, "name", repr(p))
            suits = "general" in p_domains or p_domains & domain_set or name in self._always_ask
            if suits and self._health.is_available(name):
                selected.append(p)
        return selected

    def _select_requested_providers(
        self,
        requested_names: list[str],
    ) -> tuple[list[Any], list[str], dict[str, str]]:
        """Resolve an explicit database filter without domain-based fallback.

        Returns selected providers, SciLEx sub-APIs, and the reason why each of
        the others is unavailable.
        An exact provider (including a declared alias) wins over SciLEx so a
        database is queried through only one path.
        """
        requested = list(dict.fromkeys(requested_names))
        selected: list[Any] = []
        selected_ids: set[int] = set()
        scilex_apis: list[str] = []
        unavailable: dict[str, str] = {}

        def add_provider(provider: Any) -> None:
            if id(provider) not in selected_ids:
                selected.append(provider)
                selected_ids.add(id(provider))

        for database in requested:
            provider_name = _PROVIDER_NAME_ALIASES.get(database, database)
            exact = [
                provider
                for provider in self._providers
                if getattr(provider, "name", "") == provider_name
                and self._health.is_available(provider_name)
            ]
            if exact:
                for provider in exact:
                    add_provider(provider)
                continue

            scilex = next(
                (
                    provider
                    for provider in self._providers
                    if getattr(provider, "name", "") == "scilex"
                    and self._health.is_available("scilex")
                ),
                None,
            )
            api = _SCILEX_NAME_ALIASES.get(database, database)
            if scilex is not None and api in _served_by(scilex):
                add_provider(scilex)
                scilex_apis.append(api)
            else:
                unavailable[database] = self._why_not(database)

        return selected, scilex_apis, unavailable

    def _why_not(self, database: str) -> str:
        slot = _PROVIDER_NAME_ALIASES.get(database, database)
        if any(getattr(provider, "name", "") == slot for provider in self._providers):
            return "failed several times in a row and is left out for a few minutes"
        api = _SCILEX_NAME_ALIASES.get(database, database)
        return self._not_configured.get(api, "is not a database of this server")

    def unavailable(self, databases: list[str]) -> dict[str, str]:
        """Say why each of these databases cannot be searched now. Leave out the others."""
        reasons = self._select_requested_providers(databases)[2]
        for database in databases:
            source = _PROVIDER_NAME_ALIASES.get(database, database)
            if database not in reasons and (left := pause_remaining(source)) is not None:
                reasons[database] = f"refused a recent call and is not asked for {left} s"
        return reasons

    def _leave_out_paused(
        self, providers: list[Any], scilex_apis: list[str]
    ) -> tuple[list[Any], list[str]]:
        """Drop the sources that refused a recent call, and record them."""
        names = [getattr(p, "name", "") for p in providers]
        paused = {
            name: left
            for name in [*names, *scilex_apis]
            if (left := pause_remaining(name)) is not None
        }
        if not paused:
            return providers, scilex_apis
        self.last_warnings.append(paused_warning(paused))
        for name, left in paused.items():
            self.last_errors_by_database[name] = (
                f"not asked: it refused a recent call ({left} s left)"
            )
        logger.info("search_sources_left_out", paused=paused)
        apis = [api for api in scilex_apis if api not in paused]
        kept = [
            p
            for p, name in zip(providers, names, strict=True)
            if name not in paused and (name != "scilex" or apis)
        ]
        return kept, apis

    def _keep_type(
        self, article_type: str, providers: list[Any], lists: list[list[Paper]]
    ) -> list[list[Paper]]:
        """Keep the papers of one type, and tell how many each database lost."""
        kept = [[p for p in papers if is_of_type(p, article_type)] for papers in lists]
        lost = {
            getattr(provider, "name", "unknown"): len(papers) - len(left)
            for provider, papers, left in zip(providers, lists, kept, strict=True)
            if len(left) < len(papers)
        }
        if lost:
            unknown = (
                "A paper whose type nothing states is kept as an article."
                if article_type == "article"
                else "So was a paper whose type nothing states."
            )
            self.last_warnings.append(
                {
                    "kind": "article_type_filter",
                    "article_type": article_type,
                    "left_out": lost,
                    "advice": (
                        "These databases also returned papers of another type, which were "
                        f"left out. {unknown}"
                    ),
                }
            )
        return kept

    async def _call_provider(
        self,
        provider: Any,
        query: str,
        max_results: int,
        year_min: int | None,
        year_max: int | None,
        extra_kwargs: dict[str, Any],
    ) -> list[Paper]:
        name = getattr(provider, "name", repr(provider))
        tier = getattr(provider, "tier", "reliable")
        retry = getattr(provider, "retry", 0)
        timeout = self._tier_timeout(tier)
        backoffs = [2.0, 5.0]

        last_error: str | None = None
        for attempt in range(retry + 1):
            try:
                papers = await asyncio.wait_for(
                    provider.search(
                        query=query,
                        max_results=max_results,
                        year_min=year_min,
                        year_max=year_max,
                        **extra_kwargs,
                    ),
                    timeout=timeout,
                )
                self._health.record_success(name)
                return papers
            except TimeoutError:
                logger.warning("provider_timeout", provider=name, attempt=attempt)
                last_error = "timeout"
            except Exception as exc:
                logger.warning("provider_error", provider=name, error=str(exc), attempt=attempt)
                last_error = redact(f"{type(exc).__name__}: {exc}")
            if attempt < retry:
                await asyncio.sleep(backoffs[min(attempt, len(backoffs) - 1)])
        # Count one logical failure regardless of how many retry attempts were made.
        self._health.record_failure(name)
        if last_error is not None:
            self.last_errors_by_database[str(name)] = last_error
        return []

    async def search(
        self,
        query: str,
        max_results: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        apis: list[str] | None = None,
        databases: list[str] | None = None,
        article_type: str | None = None,
        **kwargs: Any,
    ) -> list[Paper]:
        """Search all domain-appropriate providers and merge results.

        ``apis`` and ``databases`` are aliases: the MCP surface uses
        ``databases`` as the user-facing name, while ``apis`` is the
        legacy name retained for backward compat with search_to_kb.py.
        When provided, the aggregator restricts its provider fan-out to
        the named entries (matched against ``provider.name``), and
        forwards the filter down to SciLEx so it can restrict its own
        sub-providers too.

        ``article_type`` keeps one type of paper: review, article, conference
        or preprint. ValueError for another word.
        """
        article_type = check_article_type(article_type)
        # ``databases`` and ``apis`` are aliases; databases wins when both
        # are set, otherwise fall back to whichever is provided.
        selected_names: list[str] | None
        if databases is not None:
            selected_names = list(databases)
        elif apis is not None:
            selected_names = list(apis)
        else:
            selected_names = self._default_databases or None

        self.last_warnings = []
        self.last_errors_by_database = {}
        scilex_apis: list[str] | None = None
        if selected_names is not None:
            providers, scilex_apis, unavailable = self._select_requested_providers(
                selected_names
            )
            if unavailable:
                self.last_warnings.append(
                    {
                        "kind": "requested_databases_unavailable",
                        "databases": list(unavailable),
                        "reasons": unavailable,
                        "advice": (
                            "These explicitly requested databases were not searched, "
                            "for the reasons given. No fallback databases were substituted."
                        ),
                    }
                )
                logger.warning("requested_databases_unavailable", reasons=unavailable)
        else:
            domains = self._classifier.classify(query)
            providers = self._select_providers(domains)

        names = {getattr(p, "name", "") for p in providers}
        if "scilex" in names and not scilex_apis:
            scilex = next(p for p in providers if getattr(p, "name", "") == "scilex")
            scilex_apis = [a for a in _default_scilex_apis(names) if a in _served_by(scilex)]
        providers, scilex_apis = self._leave_out_paused(providers, scilex_apis or [])

        if not providers:
            logger.warning(
                "no_providers_selected",
                query=query[:80],
                databases=selected_names,
            )
            return []

        tasks = []
        for p in providers:
            extra: dict[str, Any] = {"article_type": article_type} if article_type else {}
            if getattr(p, "name", "") == "scilex":
                # SciLEx is itself a multi-API, multi-year fan-out; a single
                # rate-limited backend (Semantic Scholar's public tier) can run
                # past our per-provider ``wait_for`` budget below. ``wait_for``
                # would then cancel and return [] — discarding the results the
                # *fast* backends already collected. Hand SciLEx a soft deadline
                # safely under that budget so it abandons stragglers and returns
                # partial results instead of nothing. Without this, a query
                # narrowed to only SciLEx sub-providers returns 0 hits even when
                # SciLEx collected hundreds.
                tier = getattr(p, "tier", "reliable")
                extra["collect_deadline_s"] = (
                    self._tier_timeout(tier) * _SCILEX_DEADLINE_FRACTION
                )
                extra["apis"] = scilex_apis
            tasks.append(
                self._call_provider(
                    p,
                    query=query,
                    max_results=max(self._max_per, max_results),
                    # SciLEx now bounds no-year fan-out and caps arXiv inside
                    # its deadline, so explicit bounds can retain their intended
                    # provider-side semantics. The post-merge filter below remains
                    # a defense for providers that ignore these arguments.
                    year_min=year_min,
                    year_max=year_max,
                    extra_kwargs=extra,
                )
            )

        results_per_provider: list[list[Paper]] = await asyncio.gather(*tasks)

        # Annotate each paper with the name of its source provider, and surface
        # provider-level refusals (quota, auth) that come back as an empty list.
        for p, papers in zip(providers, results_per_provider, strict=True):
            provider_name = getattr(p, "name", "unknown")
            provider_errors = getattr(p, "last_errors_by_database", {})
            if isinstance(provider_errors, dict):
                self.last_errors_by_database.update(provider_errors)
            provider_warning = getattr(p, "last_warning", None)
            if isinstance(provider_warning, dict) and provider_warning:
                self.last_warnings.append({"database": provider_name, **provider_warning})
            for paper in papers:
                if provider_name not in paper.discovery_sources:
                    paper.discovery_sources.append(provider_name)

        if article_type:
            results_per_provider = self._keep_type(article_type, providers, results_per_provider)
        merged = _merge_by_rank(results_per_provider)
        if year_min is not None or year_max is not None:
            merged = [p for p in merged if _within_year_bounds(p, year_min, year_max)]
        return merged[:max_results]


def _did_not_start(exc: Exception) -> str:
    return redact(f"could not start on this server ({type(exc).__name__}: {exc})")


def build_aggregator(config: Any) -> DomainAwareAggregator:
    """Construct a DomainAwareAggregator from a Config object.

    Reads config.search for provider list and keys.
    Falls back gracefully when optional providers are unavailable.
    """
    search_cfg = getattr(config, "search", None)
    enabled_raw: list[str] = getattr(search_cfg, "enabled_providers", []) or []
    enabled: set[str] = set(enabled_raw) if enabled_raw else {
        "scilex", "pubmed", "europepmc", "pubchem", "core", "inspire", "ads", "valency"
    }
    timeout = float(getattr(search_cfg, "provider_timeout_s", 20.0))
    max_per = int(getattr(search_cfg, "max_results_per_provider", 25))

    providers: list[Any] = []
    # Why a database is missing, for the callers who ask for it.
    off = dict.fromkeys(
        (name for name in _CAN_BE_TURNED_OFF if name not in enabled),
        _NOT_ENABLED,
    )
    off["crossref"] = "gives the details of known papers and is not searched"

    # Standalone PubMed (biopython Entrez) is the baseline biomedical provider:
    # registered FIRST so it leads the fan-out (no API key needed, fast, reliable).
    # Wired in unconditionally when biopython + a real email are available, even
    # alongside SciLEx — the aggregator dedupes by DOI so the overlap is harmless
    # and we get robust PubMed coverage even when SciLEx's Semantic Scholar /
    # OpenAlex paths trip rate limits or return empty. To turn it off explicitly,
    # list ``enabled_providers`` with ``"-pubmed"`` as a sentinel entry.
    if "-pubmed" not in enabled_raw:
        try:
            from perspicacite.search.pubmed import PubMedSearchAdapter

            # contact_email() is the one placeholder check: empty and
            # placeholder addresses come back as None and PubMed is skipped.
            email = contact_email(config)
            if email:
                ncbi_api_key = get_credential("ncbi", config)
                logger.debug(
                    "build_aggregator_pubmed_api_key",
                    configured=bool(ncbi_api_key),
                )
                providers.append(
                    PubMedSearchAdapter(email=email, api_key=ncbi_api_key)
                )
            else:
                off["pubmed"] = "needs a contact address (keys.contact_email)"
                logger.info(
                    "build_aggregator_pubmed_skipped_no_email",
                    hint=(
                        "set keys.contact_email (or PERSPICACITE_CONTACT_EMAIL) "
                        "to a real address"
                    ),
                )
        except Exception as exc:
            logger.warning("build_aggregator_pubmed_unavailable", error=str(exc))
            off["pubmed"] = _did_not_start(exc)

    if "scilex" in enabled:
        try:
            from perspicacite.search.scilex_adapter import SciLExAdapter
            adapter = SciLExAdapter.from_config(config)
            providers.append(adapter)
            off = adapter.not_searchable | off
        except Exception as exc:
            logger.warning("build_aggregator_scilex_unavailable", error=str(exc))
            off = dict.fromkeys(_SCILEX_SUB_PROVIDERS, _did_not_start(exc)) | off
    else:
        off = dict.fromkeys(_SCILEX_SUB_PROVIDERS, "needs scilex in search.enabled_providers") | off

    if "europepmc" in enabled:
        try:
            from perspicacite.search.europepmc_search import EuropePMCSearchProvider
            providers.append(EuropePMCSearchProvider())
        except Exception as exc:
            logger.warning("build_aggregator_europepmc_unavailable", error=str(exc))
            off["europepmc"] = _did_not_start(exc)

    if "core" in enabled:
        try:
            from perspicacite.search.core_search import CORESearchProvider
            providers.append(
                CORESearchProvider(api_key=get_credential("core", config))
            )
        except Exception as exc:
            logger.warning("build_aggregator_core_unavailable", error=str(exc))
            off["core"] = _did_not_start(exc)

    if "inspire" in enabled:
        try:
            from perspicacite.search.inspire_search import INSPIREHEPSearchProvider
            providers.append(INSPIREHEPSearchProvider())
        except Exception as exc:
            logger.warning("build_aggregator_inspire_unavailable", error=str(exc))
            off["inspire"] = _did_not_start(exc)

    if "ads" in enabled:
        try:
            from perspicacite.search.ads_search import ADSSearchProvider
            ads_key = get_credential("ads", config)
            if ads_key:
                providers.append(ADSSearchProvider(api_key=ads_key))
            else:
                off["ads"] = "needs a key (keys.ads)"
                logger.info("build_aggregator_ads_skipped_no_key")
        except Exception as exc:
            logger.warning("build_aggregator_ads_unavailable", error=str(exc))
            off["ads"] = _did_not_start(exc)

    if "-valency" not in enabled_raw:
        # Registered whenever a token exists, even with an explicit
        # ``enabled_providers`` list. ``"-valency"`` turns it off.
        try:
            from perspicacite.search.valency_search import ValencySearchProvider

            valency = ValencySearchProvider(api_key=get_credential("valency", config) or None)
            if valency.available:
                providers.insert(0, valency)
            else:
                off["valency"] = "needs a key (keys.valency)"
                logger.info("build_aggregator_valency_skipped_no_key")
        except Exception as exc:
            logger.warning("build_aggregator_valency_unavailable", error=str(exc))
            off["valency"] = _did_not_start(exc)

    if "pubchem" in enabled:
        try:
            from perspicacite.search.pubchem_search import PubChemSearchProvider
            providers.append(
                PubChemSearchProvider(
                    ncbi_email=contact_email(config),
                    ncbi_api_key=get_credential("ncbi", config),
                )
            )
        except Exception as exc:
            logger.warning("build_aggregator_pubchem_unavailable", error=str(exc))
            off["pubchem"] = _did_not_start(exc)

    if "google_scholar" in enabled:
        try:
            scholar_cfg = getattr(config, "google_scholar", None)
            if scholar_cfg is not None and getattr(scholar_cfg, "enabled", False):
                from perspicacite.search.google_scholar_playwright import (
                    GoogleScholarPlaywrightProvider,
                )
                from perspicacite.search.serpapi_scholar import (
                    GoogleScholarChainProvider,
                    SerpApiScholarProvider,
                )

                # google_scholar slot = ordered chain: SerpApi (reliable,
                # structured, gives citation counts) first, Playwright
                # (which itself falls back to OpenRouter/Exa) as backup so a
                # SerpApi outage / quota exhaustion still returns Scholar hits.
                _backends: list[Any] = []
                _serp = SerpApiScholarProvider(
                    api_key=get_credential("serpapi", config) or ""
                )
                if _serp.available:
                    _backends.append(_serp)
                else:
                    logger.info("build_aggregator_serpapi_no_key")
                _backends.append(GoogleScholarPlaywrightProvider(
                    delay_seconds=float(getattr(scholar_cfg, "delay_seconds", 2.0)),
                    headless=bool(getattr(scholar_cfg, "headless", True)),
                    user_agent=str(getattr(
                        scholar_cfg, "user_agent",
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36",
                    )),
                    openrouter_fallback_enabled=bool(
                        getattr(scholar_cfg, "openrouter_fallback_enabled", False)
                    ),
                    openrouter_api_key=get_credential("openrouter", config) or "",
                    openrouter_fallback_model=str(
                        getattr(scholar_cfg, "openrouter_fallback_model",
                                "deepseek/deepseek-chat")
                    ),
                    openrouter_fallback_domains=list(
                        getattr(scholar_cfg, "openrouter_fallback_domains", [])
                    ) or None,
                ))
                providers.append(GoogleScholarChainProvider(_backends))
            else:
                off["google_scholar"] = "needs google_scholar.enabled: true"
                logger.info("build_aggregator_scholar_skipped_not_enabled")
        except Exception as exc:
            logger.warning("build_aggregator_scholar_unavailable", error=str(exc))
            off["google_scholar"] = _did_not_start(exc)

    if "dblp_sparql" in enabled:
        try:
            from perspicacite.search.dblp_sparql_search import DBLPSPARQLSearchProvider
            providers.append(DBLPSPARQLSearchProvider())
        except Exception as exc:
            logger.warning("build_aggregator_dblp_sparql_unavailable", error=str(exc))
            off["dblp"] = _did_not_start(exc)

    logger.info(
        "build_aggregator_ready",
        n_providers=len(providers),
        names=[getattr(p, "name", "?") for p in providers],
    )
    return DomainAwareAggregator(
        providers,
        provider_timeout_s=timeout,
        max_results_per_provider=max_per,
        default_databases=getattr(search_cfg, "default_databases", None),
        not_configured=off,
        always_ask=default_databases(config),
    )

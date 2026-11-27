"""Offline regressions for bounded SciLEx collection and OpenAlex quota data."""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

from perspicacite.search import scilex_adapter as sx
from perspicacite.search.scilex_adapter import (
    SciLExAdapter,
    _collapse_year_queries,
    _QuotaLogCapture,
)


def _install_search_imports(monkeypatch, collector_factory) -> None:
    aggregate = MagicMock()
    for name in (
        "ArxivtoZoteroFormat",
        "DBLPtoZoteroFormat",
        "IEEEtoZoteroFormat",
        "OpenAlextoZoteroFormat",
        "PubMedtoZoteroFormat",
        "SemanticScholartoZoteroFormat",
        "SpringertoZoteroFormat",
    ):
        setattr(aggregate, name, MagicMock())
    aggregate.deduplicate = lambda frame: frame
    collection_module = MagicMock()
    collection_module.CollectCollection = collector_factory
    monkeypatch.setitem(sys.modules, "scilex", MagicMock())
    monkeypatch.setitem(sys.modules, "scilex.crawlers", MagicMock())
    monkeypatch.setitem(
        sys.modules, "scilex.crawlers.aggregate", aggregate
    )
    monkeypatch.setitem(
        sys.modules,
        "scilex.crawlers.collector_collection",
        collection_module,
    )


def test_no_year_search_keeps_the_25_year_window(monkeypatch):
    """B-3: an unbounded caller still covers foundational literature."""
    seen_configs = []

    class FakeCollection:
        def __init__(self, main_config, api_config):
            seen_configs.append(main_config)

        def queryCompositor(self):
            return {}

    _install_search_imports(monkeypatch, FakeCollection)
    adapter = SciLExAdapter()
    adapter._scilex_available = True
    adapter._scilex_search_sync("general query", 10, None, None, ["openalex"])
    years = seen_configs[0]["years"]
    assert len(years) == 26
    assert years[-1] == datetime.now().year


def test_range_backends_send_one_ranged_query_instead_of_one_per_year():
    """S2 and OpenAlex accept YYYY-YYYY: 26 per-year queries become one."""
    years = list(range(2001, 2027))
    composed = {
        api: [{"keyword": ["q"], "year": y, "max_articles_per_query": 20} for y in years]
        for api in ("SemanticScholar", "OpenAlex", "Arxiv", "DBLP")
    }
    out = _collapse_year_queries(composed, years, collect_deadline_s=36.0)
    assert out["SemanticScholar"] == [
        {"keyword": ["q"], "year": "2001-2026", "max_articles_per_query": 20}
    ]
    assert [q["year"] for q in out["OpenAlex"]] == ["2001-2026"]
    # Per-year backend: most recent years that fit 36 s at ~4 s per query.
    assert [q["year"] for q in out["Arxiv"]] == list(range(2018, 2027))
    # Unknown backends are left untouched.
    assert len(out["DBLP"]) == 26


def test_single_year_range_backend_keeps_plain_year():
    composed = {"OpenAlex": [{"keyword": ["q"], "year": 2024}]}
    out = _collapse_year_queries(composed, [2024], collect_deadline_s=None)
    assert out["OpenAlex"] == [{"keyword": ["q"], "year": 2024}]


def test_explicit_year_bounds_still_expand_every_year(monkeypatch):
    """The no-year optimization must not change explicit B-3/B-4 ranges."""
    seen_configs = []

    class FakeCollection:
        def __init__(self, main_config, api_config):
            seen_configs.append(main_config)

        def queryCompositor(self):
            return {}

    _install_search_imports(monkeypatch, FakeCollection)
    adapter = SciLExAdapter()
    adapter._scilex_available = True
    adapter._scilex_search_sync(
        "general query", 10, 2022, 2025, ["semantic_scholar"]
    )
    assert seen_configs[0]["years"] == [2022, 2023, 2024, 2025]


def test_arxiv_queries_are_capped_to_collection_deadline(monkeypatch):
    """A long explicit arXiv range must fit its three-second courtesy delay."""
    captured: dict = {}

    class FakeCollection:
        def __init__(self, main_config, api_config):
            self.main_config = main_config
            self.api_config = api_config

        def queryCompositor(self):
            return {
                "Arxiv": [{"year": year} for year in range(2000, 2026)]
            }

    _install_search_imports(monkeypatch, FakeCollection)
    adapter = SciLExAdapter()
    adapter._scilex_available = True

    def capture_collect(*, queries_by_api, **kwargs):
        captured.update(queries_by_api)
        return [], []

    monkeypatch.setattr(adapter, "_collect_all_backends", capture_collect)
    adapter._scilex_search_sync(
        "general query",
        10,
        2000,
        2025,
        ["arxiv"],
        collect_deadline_s=12.0,
    )

    assert len(captured["Arxiv"]) == 3
    assert [query["year"] for query in captured["Arxiv"]] == [2023, 2024, 2025]


def test_cancellation_is_checked_between_backend_requests(monkeypatch):
    """A deadline signal stops a real-style collector before another request."""
    request_started = threading.Event()
    request_count = 0
    backend_instances = []

    class FakeSession:
        def get(self, url, **kwargs):
            nonlocal request_count
            request_count += 1
            request_started.set()
            time.sleep(0.02)
            return SimpleNamespace(status_code=200, headers={})

        def close(self):
            return None

    class FakeBackend:
        def __init__(self, query, repo, api_key):
            self.rate_limit = 10.0
            self.session = FakeSession()
            backend_instances.append(self)

        def api_call_decorator(self, url, max_retries=3, headers=None):
            return self.session.get(url, headers=headers, timeout=30)

        def runCollect(self):
            try:
                while True:
                    self.api_call_decorator("https://example.invalid")
            except TimeoutError:
                return None

        def close_session(self):
            self.session.close()

    collection_module = SimpleNamespace(
        api_collectors={"SemanticScholar": FakeBackend}
    )
    monkeypatch.setitem(
        sys.modules,
        "scilex.crawlers.collector_collection",
        collection_module,
    )
    collector = SimpleNamespace(
        main_config={},
        api_config={},
        get_current_repo=lambda: "/tmp/not-used",
    )
    cancel = threading.Event()
    adapter = SciLExAdapter()
    result: list[bool] = []
    worker = threading.Thread(
        target=lambda: result.append(
            adapter._run_collect_queries(
                collector,
                "SemanticScholar",
                [{"query": {}}],
                cancel,
                None,
                None,
            )
        )
    )
    worker.start()
    assert request_started.wait(timeout=1)
    cancel.set()
    worker.join(timeout=1)
    assert not worker.is_alive()
    assert result == [False]
    assert request_count <= 2
    assert backend_instances[0].rate_limit == 1.0


def test_openalex_429_warning_carries_credit_headers_and_sets_cooldown():
    capture = _QuotaLogCapture()
    response = SimpleNamespace(
        status_code=429,
        headers={
            "retry-after": "3600",
            "x-ratelimit-limit": "1000",
            "x-ratelimit-remaining": "0",
            "x-ratelimit-credits-required": "10",
            "x-ratelimit-remaining-usd": "0.0",
            "x-ratelimit-prepaid-remaining-usd": "0",
        },
    )
    try:
        capture.capture_response("OpenAlex", response)
        sx._set_backend_cooldown("OpenAlex", capture.openalex_quota or {})
        warning = SciLExAdapter._build_throttle_warning(
            capture.throttled_providers,
            openalex_quota=capture.openalex_quota,
        )
        assert warning["kind"] == "openalex_quota_exhausted"
        assert warning["retry_after_s"] == 3600
        assert warning["remaining_credits"] == 0
        assert warning["credits_required"] == 10
        assert sx._get_backend_cooldown("OpenAlex") is not None
    finally:
        with sx._BACKEND_COOLDOWNS_LOCK:
            sx._BACKEND_COOLDOWNS.pop("OpenAlex", None)


# --- adaptive pacing (Semantic Scholar) --------------------------------------

import threading as _threading  # noqa: E402
import time as _time  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402

from perspicacite.search import scilex_adapter as _sa  # noqa: E402


def _resp(code, retry_after=None):
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    return _NS(status_code=code, headers=headers)


def test_pacer_doubles_on_throttle_and_decays_on_success():
    p = _sa.AdaptivePacer(min_interval=1.0, max_interval=8.0, decay=0.5)
    assert p.on_throttle() == 2.0
    assert p.on_throttle() == 4.0
    p.on_throttle(); p.on_throttle()
    assert p.interval == 8.0  # capped
    p.on_success()
    assert p.interval == 4.0
    for _ in range(10):
        p.on_success()
    assert p.interval == 1.0  # floor


def test_pacer_honours_a_longer_retry_after():
    p = _sa.AdaptivePacer(min_interval=1.0, max_interval=4.0)
    assert p.on_throttle(retry_after_s=10) == 10.0


def test_paced_get_retries_429_until_success(monkeypatch):
    pacer = _sa.AdaptivePacer(min_interval=0.0, max_interval=0.01)
    pacer.interval = 0.0
    replies = iter([_resp(429), _resp(429), _resp(200)])
    calls = []

    def send(url, **kw):
        calls.append(url)
        return next(replies)

    out = _sa._paced_get(pacer, "SemanticScholar", send, "u", {}, cancel_event=_threading.Event(), deadline_at=None)
    assert out.status_code == 200
    assert len(calls) == 3


def test_paced_get_returns_the_429_when_retries_run_out(monkeypatch):
    monkeypatch.setattr(_sa, "_ADAPTIVE_MAX_RETRIES", 2)
    pacer = _sa.AdaptivePacer(min_interval=0.0, max_interval=0.001)
    calls = []

    def send(url, **kw):
        calls.append(url)
        return _resp(429)

    out = _sa._paced_get(pacer, "SemanticScholar", send, "u", {}, cancel_event=_threading.Event(), deadline_at=None)
    assert out.status_code == 429
    assert len(calls) == 3


def test_paced_get_stops_when_the_backoff_exceeds_the_deadline():
    pacer = _sa.AdaptivePacer(min_interval=1.0, max_interval=16.0)
    calls = []

    def send(url, **kw):
        calls.append(url)
        return _resp(429)

    deadline = _time.monotonic() + 1.5
    t0 = _time.monotonic()
    out = _sa._paced_get(pacer, "SemanticScholar", send, "u", {}, cancel_event=_threading.Event(), deadline_at=deadline)
    assert out.status_code == 429
    assert _time.monotonic() - t0 < 1.5
    assert len(calls) == 1


def test_semantic_scholar_has_a_pacer_and_openalex_does_not():
    assert "SemanticScholar" in _sa._ADAPTIVE_PACERS
    assert "OpenAlex" not in _sa._ADAPTIVE_PACERS

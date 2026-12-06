"""Offline contract tests for the direct OpenAlex search client."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from perspicacite.models.papers import PaperSource
from perspicacite.search.openalex_search import (
    OpenAlexSearchResult,
    search_openalex,
)


class _FakeResponse:
    def __init__(
        self,
        payload: Any = None,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        json_error: Exception | None = None,
    ) -> None:
        self._payload = payload
        self._json_error = json_error
        self.status_code = status_code
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._payload


@pytest.mark.asyncio
async def test_search_uses_one_free_text_request_and_maps_complete_paper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.search.openalex_search as module

    config = object()
    registry_calls: list[Any] = []
    requests: list[tuple[str, dict[str, Any]]] = []
    work = {
        "id": "https://openalex.org/W123",
        "title": None,
        "display_name": "A mapped OpenAlex paper",
        "authorships": [
            {"author": {"display_name": "Ada Lovelace"}},
            {"author": {"display_name": "Alan Turing"}},
        ],
        "publication_year": 2024,
        "doi": "https://doi.org/10.1234/ABC.DEF",
        "primary_location": {
            "landing_page_url": "https://journal.example/article",
            "pdf_url": "https://journal.example/article.pdf",
            "source": {
                "display_name": "Journal of Reliable Mapping",
                "type": "journal",
            },
        },
        "best_oa_location": {
            "landing_page_url": "https://repository.example/article",
            "pdf_url": "https://repository.example/article.pdf",
        },
        "abstract_inverted_index": {
            "OpenAlex": [1],
            "rebuilds": [2],
            "abstracts.": [3],
            "This": [0],
        },
        "cited_by_count": 17,
        "type": "article",
    }

    def fake_openalex_params(received_config: Any = None) -> dict[str, str]:
        registry_calls.append(received_config)
        return {"mailto": "researcher@example.org", "api_key": "registry-secret"}

    async def fake_get(
        _client: httpx.AsyncClient, url: str, **kwargs: Any
    ) -> _FakeResponse:
        requests.append((url, kwargs))
        return _FakeResponse(
            {"results": [None, work, {"id": None, "display_name": None}]},
            headers={"X-RateLimit-Remaining": "99"},
        )

    monkeypatch.setattr(module, "openalex_params", fake_openalex_params)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    result = await search_openalex(
        "microbiome causal inference",
        999,
        2020,
        2025,
        config=config,
    )

    assert isinstance(result, OpenAlexSearchResult)
    assert registry_calls == [config]
    assert len(requests) == 1
    url, request = requests[0]
    assert url == "https://api.openalex.org/works"
    assert request["params"] == {
        "mailto": "researcher@example.org",
        "api_key": "registry-secret",
        "search": "microbiome causal inference",
        "filter": "publication_year:2020-2025",
        "per-page": 200,
    }
    assert "title_and_abstract.search" not in str(request["params"])
    assert "\"microbiome causal inference\"" not in str(request["params"])
    assert request["headers"] == {
        "User-Agent": "Perspicacite/2.0 (mailto:researcher@example.org)"
    }

    assert result.error is None
    assert result.status_code == 200
    assert result.headers == {"x-ratelimit-remaining": "99"}
    assert len(result.papers) == 1
    paper = result.papers[0]
    assert paper.id == "10.1234/abc.def"
    assert paper.title == "A mapped OpenAlex paper"
    assert [author.name for author in paper.authors] == ["Ada Lovelace", "Alan Turing"]
    assert paper.year == 2024
    assert paper.doi == "10.1234/abc.def"
    assert paper.journal == "Journal of Reliable Mapping"
    assert paper.abstract == "This OpenAlex rebuilds abstracts."
    assert paper.citation_count == 17
    assert paper.url == "https://repository.example/article"
    assert paper.pdf_url == "https://repository.example/article.pdf"
    assert paper.source is PaperSource.OPENALEX
    assert paper.discovery_sources == ["openalex"]
    assert paper.metadata == {
        "openalex_id": "https://openalex.org/W123",
        "openalex_type": "article",
        "type": "journalArticle",
    }


@pytest.mark.asyncio
async def test_search_uses_plain_user_agent_without_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.search.openalex_search as module

    requests: list[dict[str, Any]] = []

    async def fake_get(
        _client: httpx.AsyncClient, _url: str, **kwargs: Any
    ) -> _FakeResponse:
        requests.append(kwargs)
        return _FakeResponse({"results": []})

    monkeypatch.setattr(module, "openalex_params", lambda _config=None: {})
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    await search_openalex("unquoted terms", 12, 2019, 2021)

    assert requests[0]["params"]["per-page"] == 12
    assert requests[0]["headers"] == {"User-Agent": "Perspicacite/2.0"}


@pytest.mark.asyncio
async def test_http_error_preserves_quota_headers_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.search.openalex_search as module

    secret = "openalex-secret-value"

    async def fake_get(
        _client: httpx.AsyncClient, _url: str, **_kwargs: Any
    ) -> _FakeResponse:
        return _FakeResponse(
            {"error": f"request contained {secret}"},
            status_code=429,
            headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
        )

    monkeypatch.setattr(
        module,
        "openalex_params",
        lambda _config=None: {"api_key": secret},
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    result = await search_openalex("sensitive query", 5, 2022, 2025)

    assert result.papers == []
    assert result.error == "OpenAlex request failed with HTTP 429"
    assert secret not in (result.error or "")
    assert result.status_code == 429
    assert result.headers == {
        "retry-after": "60",
        "x-ratelimit-remaining": "0",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        (
            httpx.ReadTimeout("timed out with api_key=transport-secret"),
            "OpenAlex request timed out",
        ),
        (
            httpx.ConnectError("failed with api_key=transport-secret"),
            "OpenAlex request failed",
        ),
    ],
)
async def test_transport_errors_are_stable_and_secret_free(
    monkeypatch: pytest.MonkeyPatch,
    failure: httpx.RequestError,
    expected_error: str,
) -> None:
    async def fake_get(
        _client: httpx.AsyncClient, _url: str, **_kwargs: Any
    ) -> _FakeResponse:
        raise failure

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    result = await search_openalex("query", 5, 2020, 2025)

    assert result.papers == []
    assert result.error == expected_error
    assert "transport-secret" not in (result.error or "")
    assert result.status_code is None
    assert result.headers == {}


@pytest.mark.asyncio
async def test_malformed_json_is_stable_and_preserves_response_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_get(
        _client: httpx.AsyncClient, _url: str, **_kwargs: Any
    ) -> _FakeResponse:
        return _FakeResponse(
            status_code=200,
            headers={"X-RateLimit-Remaining": "42"},
            json_error=ValueError("invalid body containing api_key=json-secret"),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    result = await search_openalex("query", 5, 2020, 2025)

    assert result.papers == []
    assert result.error == "OpenAlex returned invalid JSON"
    assert "json-secret" not in (result.error or "")
    assert result.status_code == 200
    assert result.headers == {"x-ratelimit-remaining": "42"}

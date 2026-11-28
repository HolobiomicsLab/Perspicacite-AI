"""discover_paper_sources applies one contact-e-mail rule to both lookups.

An explicit ``unpaywall_email`` argument wins over the registry
(``credentials.contact_email()``) for the OpenAlex ``mailto`` and the
Unpaywall ``email`` parameter alike; without it, both use the registry.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from perspicacite.config import credentials

# Non-reserved domains: the registry treats reserved ones as unset.
REGISTRY_CONTACT = "registry@university.edu"
EXPLICIT_CONTACT = "caller@university.edu"
OPENALEX_KEY = "test-openalex-key"


async def _discover(tmp_path, doi: str, **kwargs: Any) -> list[tuple[str, Any]]:
    from perspicacite.pipeline.download import discovery

    calls: list[tuple[str, Any]] = []

    async def fake_get(url, params=None, **_kw):
        calls.append((url, params))
        return Mock(status_code=404, json=Mock(return_value={}))

    client = AsyncMock()
    client.get = AsyncMock(side_effect=fake_get)
    with patch.object(discovery, "_CACHE_DIR", tmp_path):
        await discovery.discover_paper_sources(doi, client, **kwargs)
    return calls


def _contacts(calls: list[tuple[str, Any]]) -> tuple[str | None, str | None]:
    openalex = next(params for url, params in calls if "api.openalex.org" in url)
    unpaywall = next(url for url, _ in calls if "api.unpaywall.org" in url)
    return (openalex or {}).get("mailto"), unpaywall.rsplit("?email=", 1)[1]


@pytest.fixture
def registry_contact(monkeypatch):
    credentials.set_active_config(None)
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", REGISTRY_CONTACT)
    monkeypatch.setenv("OPENALEX_API_KEY", OPENALEX_KEY)
    return REGISTRY_CONTACT


@pytest.mark.asyncio
async def test_explicit_email_wins_for_openalex_and_unpaywall(tmp_path, registry_contact):
    calls = await _discover(tmp_path, "10.1/prec-a", unpaywall_email=EXPLICIT_CONTACT)
    assert _contacts(calls) == (EXPLICIT_CONTACT, EXPLICIT_CONTACT)
    # The OpenAlex key still comes from the registry.
    openalex = next(params for url, params in calls if "api.openalex.org" in url)
    assert openalex["api_key"] == OPENALEX_KEY


@pytest.mark.asyncio
async def test_registry_contact_used_for_both_without_argument(tmp_path, registry_contact):
    calls = await _discover(tmp_path, "10.1/prec-b")
    assert _contacts(calls) == (registry_contact, registry_contact)


@pytest.mark.asyncio
async def test_blank_argument_falls_back_to_registry(tmp_path, registry_contact):
    calls = await _discover(tmp_path, "10.1/prec-c", unpaywall_email="   ")
    assert _contacts(calls) == (registry_contact, registry_contact)


@pytest.mark.asyncio
async def test_explicit_email_used_when_registry_has_none(tmp_path):
    credentials.set_active_config(None)
    calls = await _discover(tmp_path, "10.1/prec-d", unpaywall_email=EXPLICIT_CONTACT)
    assert _contacts(calls) == (EXPLICIT_CONTACT, EXPLICIT_CONTACT)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "placeholder", ["you@example.com", "your.email@domain.com", "your@email.com", "test@test.com"]
)
async def test_placeholder_argument_falls_back_to_registry(tmp_path, registry_contact, placeholder):
    calls = await _discover(tmp_path, f"10.1/prec-e-{placeholder}", unpaywall_email=placeholder)
    assert _contacts(calls) == (registry_contact, registry_contact)


@pytest.mark.asyncio
async def test_placeholder_argument_without_registry_sends_no_contact(tmp_path):
    credentials.set_active_config(None)
    calls = await _discover(tmp_path, "10.1/prec-f", unpaywall_email="your@email.com")
    assert not any("api.unpaywall.org" in url for url, _ in calls)
    openalex = next(params for url, params in calls if "api.openalex.org" in url)
    assert "mailto" not in (openalex or {})

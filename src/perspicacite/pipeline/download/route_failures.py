"""Remember, per DOI and per route, that a full-text route just failed.

Without this, every retrieval of a paper retries the same bot walls and
404s. A record names the route, why it failed and when it expires; a
caller that opts in skips the route until then. Records live next to the
discovery cache, one JSON file per DOI, and are deleted by a refresh.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from perspicacite.logging import get_logger

from . import discovery

logger = get_logger("perspicacite.pipeline.download.route_failures")

ROUTE_FAILURE_SCHEMA_VERSION = 1
# A refusal (404, no entitlement, bot wall) rarely changes within a day.
DEFINITIVE_FAILURE_TTL = timedelta(hours=24)
# A timeout, a 5xx or a miss with no stated cause may pass: retry sooner.
TRANSIENT_FAILURE_TTL = timedelta(minutes=30)

DISCOVERY_SUFFIX = "_discovery.json"
FAILURES_SUFFIX = "_route_failures.json"


def _failures_path(doi: str) -> Path:
    """File holding the failure records of `doi`, beside its discovery cache."""
    cache_path = discovery._discovery_cache_path(doi)
    return cache_path.with_name(cache_path.name.replace(DISCOVERY_SUFFIX, FAILURES_SUFFIX))


def _read_routes(doi: str) -> dict[str, dict[str, str]]:
    """Every stored record of `doi`, expired or not; {} when unreadable."""
    try:
        data = json.loads(_failures_path(doi).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("schema_version") != ROUTE_FAILURE_SCHEMA_VERSION:
        return {}
    routes = data.get("routes")
    return routes if isinstance(routes, dict) else {}


def _is_active(record: object, now: datetime) -> bool:
    """Whether `record` is well formed and not yet expired at `now`."""
    if not isinstance(record, dict):
        return False
    expires_at = discovery._parse_utc_timestamp(record.get("expires_at"))
    return expires_at is not None and expires_at > now


def active_failures(doi: str, *, now: datetime | None = None) -> dict[str, dict[str, str]]:
    """Unexpired failure records of `doi`, keyed by route.

    Inputs: the bare DOI, and `now` for tests. Each record carries
    ``reason``, ``recorded_at`` and ``expires_at`` (ISO 8601, UTC). Returns
    {} when nothing is recorded or the file is unreadable.
    """
    moment = now or datetime.now(UTC)
    return {
        route: record
        for route, record in _read_routes(doi).items()
        if _is_active(record, moment)
    }


def record_failure(
    doi: str,
    route: str,
    reason: str,
    ttl: timedelta = DEFINITIVE_FAILURE_TTL,
) -> None:
    """Record that `route` failed for `doi`, to be skipped for `ttl`.

    Inputs: the bare DOI, the route label, a short reason and how long the
    record lasts. Expired records of the DOI are dropped in the same write.
    """
    now = datetime.now(UTC)
    routes = active_failures(doi, now=now)
    routes[route] = {
        "reason": reason,
        "recorded_at": now.isoformat(),
        "expires_at": (now + ttl).isoformat(),
    }
    payload = {"schema_version": ROUTE_FAILURE_SCHEMA_VERSION, "doi": doi, "routes": routes}
    path = _failures_path(doi)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written aside then renamed, so a parallel reader never sees half a file.
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)
    logger.info("route_failure_recorded", doi=doi, route=route, reason=reason)


def clear_failures(doi: str) -> None:
    """Forget every failure recorded for `doi`, so each route is tried again."""
    _failures_path(doi).unlink(missing_ok=True)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as smoke_dir:
        discovery._CACHE_DIR = Path(smoke_dir)
        record_failure("10.1/x", "wiley_pdf", "miss")
        assert active_failures("10.1/x")["wiley_pdf"]["reason"] == "miss"
        expired = datetime.now(UTC) + DEFINITIVE_FAILURE_TTL + timedelta(seconds=1)
        assert active_failures("10.1/x", now=expired) == {}
        clear_failures("10.1/x")
        assert active_failures("10.1/x") == {}
    print("route_failures.py smoke checks passed")

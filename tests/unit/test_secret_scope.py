"""One log record reads the known secrets once, not once per field.

Before secret_scope(), every key and value of a structlog event, plus the
rendered line, called secret_values(), which reads every alias of every
credential from the environment: about 50 ms per record, enough to time
out a test that logs 1500 lines once the CLI had configured logging.
"""

import io
import logging

import structlog

from perspicacite.config import credentials as cred
from perspicacite.config.schema import LoggingConfig

FAKE = "test-fake-openai-scope-0201"


def test_scope_reuses_one_lookup_and_still_masks(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE)
    calls = []
    real = cred.secret_values

    def counting(config=None):
        calls.append(config)
        return real(config)

    monkeypatch.setattr(cred, "secret_values", counting)
    with cred.secret_scope():
        texts = [cred.redact(f"field {i} carries {FAKE}") for i in range(20)]
    assert len(calls) == 1
    assert all(FAKE not in t and cred.MASK in t for t in texts)
    # Outside a scope, each call looks the secrets up again.
    cred.redact(FAKE)
    assert len(calls) == 2


def test_explicit_config_bypasses_the_scope(monkeypatch):
    from perspicacite.config.schema import Config

    with cred.secret_scope():
        cfg = Config(auth={"token": "test-fake-token-in-config-0202"})
        assert "test-fake-token-in-config-0202" not in cred.redact(
            "t=test-fake-token-in-config-0202", cfg
        )


def test_a_logged_record_looks_secrets_up_a_few_times_only(monkeypatch):
    from perspicacite import logging as plog

    monkeypatch.setenv("OPENAI_API_KEY", FAKE)
    stream = io.StringIO()
    plog.setup_logging(LoggingConfig(level="INFO", format="json"), stream=stream)
    calls = []
    real = cred.secret_values
    monkeypatch.setattr(
        cred, "secret_values", lambda config=None: calls.append(1) or real(config)
    )
    log = structlog.get_logger("perspicacite.test.scope")

    def lookups(n_fields):
        calls.clear()
        log.info("many_fields", **{f"k{i}": f"value {i} {FAKE}" for i in range(n_fields)})
        return len(calls)

    try:
        few, many = lookups(2), lookups(40)
    finally:
        logging.getLogger().handlers.clear()
    assert FAKE not in stream.getvalue()
    # A fixed number per record (one per redaction stage), not one per field.
    assert few == many, (few, many)
    assert many <= 8, many

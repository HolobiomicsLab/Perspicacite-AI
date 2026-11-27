"""Unit tests run with no credential in the environment, even after LiteLLM loads.

LiteLLM loads a ``.env`` on import (found from its own install directory,
not the test's working directory). tests/unit/conftest.py disables that, and
these tests fail if a credential reappears. Only names are reported.
"""

from __future__ import annotations

import os

from perspicacite.config import credentials


def _present_credential_names() -> list[str]:
    names = {credentials.AUTH_TOKEN_ENV}
    for spec in credentials.CREDENTIALS:
        names.update(spec.env)
    return sorted(name for name in names if name in os.environ)


def test_no_credential_in_environment():
    assert _present_credential_names() == []


def test_litellm_dotenv_load_is_disabled():
    # LiteLLM runs dotenv.load_dotenv() on import only when LITELLM_MODE is
    # "DEV" (its default).
    assert os.environ.get("LITELLM_MODE", "DEV") != "DEV"
    import litellm  # noqa: F401

    assert _present_credential_names() == []

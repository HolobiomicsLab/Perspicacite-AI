# Testing

Perspicacité's test suite is organized into three tiers, each with different
dependencies and gate conditions.

---

## Test tiers

### Unit tests (`tests/unit/`)

No external services, no API keys, no running server. Run fast; always run in CI.

```bash
uv run pytest tests/unit/ -v
```

**Offline guard.** An autouse fixture in `tests/unit/conftest.py` (`_offline_socket_guard`)
blocks every connection to a non-loopback address and every DNS lookup of a non-local name.
A blocked attempt raises `RealNetworkAccessError` and fails the test at teardown, even when
the code under test swallowed the error. Loopback, Unix sockets, `localhost`, `*.localhost`
and `testserver` are allowed; tests marked `live` are exempt. Mock HTTP instead (`respx`,
`httpx.MockTransport`, `monkeypatch`). A test that expects a blocked attempt can request the
fixture by name and `clear()` the list it yields.

**Credentials in tests.** Never read a real key. Set fake values with
`monkeypatch.setenv("NCBI_API_KEY", "test-ncbi-key")` or pass a config with
`keys: {ncbi: "test-ncbi-key"}`; resolve them through `perspicacite.config.credentials`
(`get_credential`, `contact_email`, `download_kwargs`), never `os.environ` directly. A
companion autouse fixture restores the active config after each test.
`tests/unit/test_credentials_docs_drift.py` fails when `config.example.yml`,
`.env.example` or the Keys tables in `docs/reference/` drift from the registry.

Unit tests cover:
- Config parsing and validation (`config/schema.py`)
- Paper model validation and PaperSource enum
- BibTeX parser edge cases
- Chunking strategy logic
- BM25 scoring
- Snowball deduplication and filter logic
- Provider client mocking

### Integration tests (`tests/integration/`)

Require at least one live API key. Marked with `@pytest.mark.live`.

```bash
# Run all integration tests (keys in the shell environment; export them, or run
# from a shell that sourced .env — pytest does not load .env itself)
uv run pytest tests/integration/ -v

# Skip tests requiring live keys (safe for offline dev)
uv run pytest tests/ -m "not live" -v
```

**API key gates:**

| Test group | Required key / condition |
|-----------|--------------------------|
| Embedding tests | `OPENAI_API_KEY` or a local embedding model |
| Codestral embedding (`test_codestral_embed_live.py`) | `MISTRAL_API_KEY` |
| LLM synthesis / provider matrix | `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY` or `GOOGLE_API_KEY` (each provider skips without its key) |
| Semantic Scholar fallback | `SEMANTIC_SCHOLAR_API_KEY` or `SCILEX_SEMANTIC_SCHOLAR_API_KEY` (optional; tests run without it but at lower rate limit) |
| arXiv fetch | No key needed (arXiv is open) |
| PMC JATS fetch | No key needed (Europe PMC is open) |

Key names follow the credential registry; see the Keys table in
[`docs/reference/config.md`](../reference/config.md#keys).

Tests that require keys check for them at the start of the test function and skip with
a clear message if the key is not set.

### Audit tests (`tests/audit/`)

End-to-end harnesses that run against a live server and real databases. These are
used to validate that a code change has not broken the live pipeline for a set of
representative papers. Not run in CI by default.

```bash
# Run the full pipeline audit (requires a running server + Anthropic key)
uv run python tests/audit/run_audit.py
```

Results are written to `tests/audit/results/` as JSON and Markdown.

---

## Running the full suite

```bash
# Full suite with coverage report
uv run pytest --cov=src/perspicacite --cov-report=term-missing

# Coverage XML for CI upload
uv run pytest --cov=src/perspicacite --cov-report=xml:coverage.xml
```

---

## Test structure

```
tests/
  unit/
    test_config.py              # Config parsing + validation
    test_models.py              # Paper, PaperSource, Author models
    test_bibtex.py              # BibTeX parser edge cases
    test_chunking.py            # Chunking strategies
    test_screening.py           # BM25 + LLM screen logic
    test_snowball.py            # Citation-graph filter + dedup
    test_provenance.py          # ProvenanceRecord construction
    test_zotero.py              # Zotero client mocking
  integration/
    test_content_pipeline.py    # PMC, arXiv, Crossref, Unpaywall live fetchers
    test_rag_modes.py           # All 6 RAG modes with a live LLM
    test_mcp_live.py            # MCP tool calls against a running server
    test_kb_lifecycle.py        # Create → ingest → query → delete
  audit/
    run_audit.py                # Full pipeline audit harness
    results/                    # Audit output (JSON + Markdown, git-ignored)
```

---

## CI configuration

CI runs are defined in `.github/workflows/ci.yml`. The CI matrix:
- Runs `uv run pytest tests/unit/ -m "not live"` on every push and PR
- Uses Python 3.12
- Does not run integration or audit tests (no API keys in CI)

---

## Writing new tests

For unit tests:
- Use `pytest` fixtures in `tests/conftest.py` for shared mocks (config, AppState,
  Chroma collection, etc.)
- Mock external HTTP calls with `respx` or `httpx` test clients
- Do not use `asyncio.run` in tests — use `pytest-asyncio` with `@pytest.mark.asyncio`

For integration tests:
- Use `@pytest.mark.live` to gate on API key availability
- Check for the key at the top of the test: `if not os.getenv("OPENAI_API_KEY"): pytest.skip(...)`
- Keep the test focused: one external service call per test function

---

## Related topics

- [development/contributing.md](contributing.md) — setting up the dev environment
- [MANUAL_QA.md](https://github.com/HolobiomicsLab/Perspicacite-AI/blob/main/MANUAL_QA.md) — manual QA checklist for UI features

# Configuration Reference

Perspicacité is configured via a YAML file. Copy `config.example.yml` to `config.yml`
and edit from there. The file path is passed with the `-c` flag:

```bash
perspicacite -c config.yml serve
```

This document covers the most important configuration sections. The definitive source
of truth is the Pydantic model in `src/perspicacite/config/schema.py`.

---

## Top-level

```yaml
version: "2.0.0"        # must start with "2."
config_name: "default"  # arbitrary label for your config
```

---

## `keys`

Every credential — API keys, tokens and the contact e-mail — has one field under `keys:` and
one or more environment variables. **The environment wins**: a variable set in the shell or
in `.env` (loaded from the working directory at start-up) overrides `keys.<name>`. Empty
values count as unset. The older per-section fields (`pdf_download.*_api_key`,
`search.ads_api_key`, `zotero.api_key`, …) still work as deprecated fallbacks and log
`credential_legacy_path_used` once.

```yaml
keys:
  contact_email: "you@example.org"   # replace: placeholder addresses count as unset
  ncbi: ""
  semantic_scholar: ""
  # ... one field per row of the table below; unknown names are a validation error
```

```bash
uv run perspicacite -c config.yml keys          # name and source of each key, never the value
uv run perspicacite -c config.yml keys --json
```

<!-- keys-table:start -->
| Config field | Environment (canonical first; the environment wins) | Deprecated config path (still read) | What it unlocks |
|---|---|---|---|
| `keys.contact_email` | `PERSPICACITE_CONTACT_EMAIL`, `UNPAYWALL_EMAIL`, `OPENALEX_MAILTO`, `CROSSREF_MAILTO`, `PERSPICACITE_NCBI_EMAIL` | `pdf_download.unpaywall_email`, `scilex.pubmed_email` | Contact address for the polite pools: Unpaywall, Crossref, OpenAlex (`mailto=`), NCBI Entrez, PubChem. The standalone PubMed adapter and Unpaywall OA discovery need it. Placeholder addresses (`example.com`, `*.example`, `*.invalid`, `*.test`) count as unset. |
| `keys.ncbi` | `NCBI_API_KEY`, `PUBMED_API_KEY`, `SCILEX_PUBMED_API_KEY` | — | NCBI E-utilities at 10 requests/s instead of 3: Entrez search, PMC efetch, SciLEx PubMed. |
| `keys.semantic_scholar` | `SEMANTIC_SCHOLAR_API_KEY`, `SCILEX_SEMANTIC_SCHOLAR_API_KEY` | `pdf_download.semantic_scholar_api_key` | Semantic Scholar search and citation fallback above the public throttle. |
| `keys.openalex` | `OPENALEX_API_KEY`, `SCILEX_OPENALEX_API_KEY` | — | OpenAlex key, sent as `api_key=` on SciLEx and direct OpenAlex calls; prepaid credits beyond the free daily budget. |
| `keys.valency` | `VALENCY_API_KEY` | — | Bearer token for the Valency MCP server (`https://mcp.valency.io/`). |
| `keys.serpapi` | `SERPAPI_API_KEY`, `SERPAPI_KEY` | `google_scholar.serpapi_api_key` | Google Scholar through SerpApi instead of a browser. SerpApi has a small free tier and paid plans. |
| `keys.openrouter` | `OPENROUTER_API_KEY`, `OR_API_KEY` | `google_scholar.openrouter_api_key` | OpenRouter LLM provider, free-tier rotation and the Google Scholar CAPTCHA fallback. Exported to the environment when set only in config. |
| `keys.browser_endpoint` | `PERSPICACITE_BROWSER_ENDPOINT` | — | Address, with its token, of a running browser to use instead of Google Chrome for the general web search and Google Scholar. See [Browser](search-backends.md#browser). |
| `keys.ads` | `ADS_API_KEY` | `search.ads_api_key` | NASA ADS provider (free token; skipped without it). |
| `keys.core` | `CORE_API_KEY` | `search.core_api_key` | CORE provider at a higher rate limit (optional). |
| `keys.springer` | `SPRINGER_API_KEY`, `SCILEX_SPRINGER_API_KEY` | `pdf_download.springer_api_key` | Springer Nature full text and the SciLEx Springer collector. |
| `keys.elsevier` | `ELSEVIER_API_KEY` | `pdf_download.elsevier_api_key` | Elsevier ScienceDirect full text. |
| `keys.wiley_tdm` | `WILEY_TDM_TOKEN` | `pdf_download.wiley_tdm_token` | Wiley TDM (text and data mining) PDFs. |
| `keys.aaas` | `AAAS_API_KEY` | `pdf_download.aaas_api_key` | AAAS (Science journals) PDFs. |
| `keys.rsc` | `RSC_API_KEY` | `pdf_download.rsc_api_key` | Royal Society of Chemistry PDFs. |
| `keys.ieee` | `IEEE_API_KEY`, `SCILEX_IEEE_API_KEY` | — | SciLEx IEEE Xplore collector. |
| `keys.zotero` | `ZOTERO_API_KEY`, `PERSPICACITE_ZOTERO_API_KEY` | `zotero.api_key` | Zotero web API (cloud library). Not needed for the desktop local API. |
| `keys.github` | `GITHUB_TOKEN`, or the variable named by `github.token_env_var` | — | GitHub repository and skill-bundle ingest (higher rate limit, private repositories). |
| `keys.openai` | `OPENAI_API_KEY` | — | OpenAI LLM and `text-embedding-3-*` embeddings. Exported. |
| `keys.anthropic` | `ANTHROPIC_API_KEY` | — | Anthropic LLM. Exported. |
| `keys.deepseek` | `DEEPSEEK_API_KEY` | — | DeepSeek LLM. Exported. |
| `keys.minimax` | `MINIMAX_API_KEY` | — | MiniMax LLM. Exported. |
| `keys.gemini` | `GEMINI_API_KEY`, `GOOGLE_API_KEY` | — | Google Gemini LLM. Exported. |
| `keys.mistral` | `MISTRAL_API_KEY` | — | Mistral LLM and `codestral-embed`. Exported. |
| `keys.huggingface` | `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | — | Hugging Face Hub: gated models, higher rate limits. Exported. |
<!-- keys-table:end -->

Resolution order: the environment variables in the order listed, then `keys.<name>`, then
the deprecated path. "Exported" keys are copied into the environment at start-up when they
are set only in `config.yml`, because LiteLLM and Hugging Face read them from there; a
variable already in the shell is never overwritten. `config.example.yml` and `.env.example`
list the same names; `tests/unit/test_credentials_docs_drift.py` keeps them in step.

---

## `server`

```yaml
server:
  host: "0.0.0.0"
  port: 5468
  reload: false         # enable uvicorn hot-reload (development only)
  cors_origins:
    - "http://localhost:3000"
    - "http://localhost:5173"
    - "http://localhost:5468"
```

---

## `mcp`

```yaml
mcp:
  enabled: true
  host: "0.0.0.0"
  port: 5001            # port for dedicated MCP server (when separate from web)
  transport: "streamable-http"  # streamable-http | sse | stdio
```

In the default configuration, the MCP server is merged into the web server at
`/mcp` on the same port. A separate `mcp.port` is only used when the MCP transport
is configured as a standalone process.

---

## `database`

```yaml
database:
  path: "~/.local/share/perspicacite/memory.db"   # SQLite
  chroma_path: "~/.local/share/perspicacite/chroma"
```

Both paths support `~` expansion.

---

## `knowledge_base`

```yaml
knowledge_base:
  embedding_model: "all-MiniLM-L6-v2"   # local, no key; text-embedding-3-* needs keys.openai
  chunk_size: 1000
  chunk_overlap: 200
  chunking_method: "token"          # token | semantic | agentic
  default_top_k: 10
  similarity_threshold: 0.7
  use_two_pass: true
  markdown_heading_aware: true      # heading-aware chunking for .md files
  code_language_aware: true         # language-aware chunking for code files
  code_chunking: "auto"             # auto | ast | splitter
  contextual_retrieval_tier: "none" # none | abstract | summary | chunk
  contextual_retrieval_model: "claude-haiku-4-5"
  contextual_retrieval_provider: "anthropic"
  contextual_retrieval_max_chars: 400
```

---

## `llm`

```yaml
llm:
  # Schema default: deepseek. config.example.yml ships anthropic. Reports and the
  # web chat need the key of this provider (see `keys`); the search tools do not.
  default_provider: "deepseek"       # deepseek | openai | anthropic | openrouter | minimax | ollama | agent_cli
  default_model: "deepseek-chat"

  # Per-stage model overrides (optional; all default to default_model)
  models:
    routing:    "claude-haiku-4-5"   # KB router (auto mode)
    screening:  "claude-haiku-4-5"   # paper relevance screen
    rephrase:   "claude-haiku-4-5"   # query rephrasing
    contextual: "claude-haiku-4-5"   # contextual retrieval prefix

  # Per-stage provider overrides (optional)
  providers_per_stage:
    screening: "ollama"

  # MCP sampling — use the connected client's credentials instead of direct API
  use_mcp_sampling: false

  # Agent CLI routing (for claude, codex, openclaw, hermes, etc.)
  providers:
    agent_cli:
      executable: "claude"
      # ... see configs/llm/claude_code.yml
```

---

## `rag_modes`

```yaml
rag_modes:
  # KB auto-routing
  route_method: "bm25"       # bm25 | llm
  route_top_k: 3
  route_threshold: 0.1

  # Agentic mode
  max_iterations: 5

  # Profound mode
  profound_max_cycles: 3

  # Screening defaults (overridable per-call)
  screen_method: "bm25"
  screen_threshold: 0.3
```

---

## `scilex`

```yaml
scilex:
  enabled: true
  apis:                          # per-backend switches and rate limits
    semantic_scholar: {enabled: true, rate_limit: 100}
    openalex:         {enabled: true, rate_limit: 100}
    pubmed:           {enabled: true, rate_limit: 10}
    arxiv:            {enabled: true, rate_limit: 100}
  # Deprecated: pubmed_email -> keys.contact_email
```

SciLEx takes its keys from the registry: `keys.semantic_scholar`, `keys.openalex`,
`keys.ncbi`, `keys.ieee` and `keys.springer`. There is no `scilex.semantic_scholar_api_key`.

---

## `pdf_download`

```yaml
pdf_download:
  timeout: 30.0
  max_retries: 3
  cache_pdfs: true
  cache_dir: "data/papers"

  # Browser-cookie institutional access
  cookies_path: null           # path to Netscape cookies.txt
  cookie_domains: []           # domains to attach cookies to (empty = all)
  browser_pages_per_day: 0     # article pages opened in Chrome, for each publisher (0 = none)

  # Credentials live under keys: (see above). Deprecated fallbacks, still read:
  #   unpaywall_email -> keys.contact_email    elsevier_api_key -> keys.elsevier
  #   springer_api_key -> keys.springer         wiley_tdm_token -> keys.wiley_tdm
  #   semantic_scholar_api_key -> keys.semantic_scholar
  #   rsc_api_key -> keys.rsc                   aaas_api_key -> keys.aaas
```

Unpaywall OA discovery needs a real `keys.contact_email`. Publisher keys are optional; a
missing key skips that publisher.

---

## `zotero`

```yaml
zotero:
  enabled: false
  library_id: ""           # or PERSPICACITE_ZOTERO_LIBRARY_ID env var
  library_type: "user"     # user | group
  base_url: "http://localhost:23119/api"   # default: desktop local API; "" = cloud api.zotero.org
  # Deprecated: api_key -> keys.zotero (env ZOTERO_API_KEY)
```

The default talks to the Zotero desktop app's local API and needs no key. For the cloud
API set `base_url: ""`, `library_id` and `keys.zotero`.

---

## `cite_graph`

```yaml
cite_graph:
  min_year_offset: 7       # drop papers older than now - offset years
  min_citations: 1
  max_papers: 50
  venue_denylist: []
  w_citations: 0.30        # scoring weights for candidate ranking
  w_recency:   0.20
  w_oa:        0.20
  w_match:     0.30
```

---

## `capsule`

```yaml
capsule:
  auto_build_on_ingest: true  # build the capsule of each paper added
```

---

## `multimodal`

```yaml
multimodal:
  mode: "auto"             # auto | force | off
  show_code: false         # include AST code excerpts in RAG responses
```

---

## `local_docs`

```yaml
local_docs:
  allowed_roots:
    - "/Users/you/Documents/papers"
    - "/home/user/research"
```

Only paths under these roots can be ingested via `ingest-local` or the MCP
`ingest_local_documents` tool.

---

## `logging`

```yaml
logging:
  level: "INFO"     # DEBUG | INFO | WARNING | ERROR
  format: "json"    # json | text
```

---

## `auth`

```yaml
auth:
  enabled: true
  token: null   # set via PERSPICACITE_AUTH_TOKEN env var; protects /api/* and /mcp
  allow_insecure_network_bind: false
```

With no `token` the API is unauthenticated, so the server refuses to bind a
non-loopback `server.host` (or `mcp.host`) — an open `/api/llm/proxy` spends
your LLM credits for anyone who can reach it. Set a token to serve on a routable
interface, or set `allow_insecure_network_bind: true` when something in front of
the process already authenticates callers.

---

## `ui`

```yaml
ui:
  theme: "system"          # light | dark | system
  citation_format: "nature"  # nature | apa | mla | ieee
```

---

## Environment variable overrides

Credentials are read from the environment at call time; their variables are listed in the
[`keys`](#keys) table. The variables below override non-credential settings:

| Variable | Config field |
|----------|-------------|
| `PERSPICACITE_AUTH_TOKEN` | `auth.token` |
| `PERSPICACITE_AUTH_ENABLED` | `auth.enabled` |
| `PERSPICACITE_SERVER_HOST` / `PERSPICACITE_SERVER_PORT` | `server.host` / `server.port` |
| `PERSPICACITE_MCP_ENABLED` / `PERSPICACITE_MCP_PORT` | `mcp.enabled` / `mcp.port` |
| `PERSPICACITE_DB_PATH` / `PERSPICACITE_DB_CHROMA_PATH` | `database.path` / `database.chroma_path` |
| `PERSPICACITE_LLM_DEFAULT_PROVIDER` / `PERSPICACITE_LLM_DEFAULT_MODEL` | `llm.default_provider` / `llm.default_model` |
| `PERSPICACITE_LOG_LEVEL` | `logging.level` |
| `PERSPICACITE_ZOTERO_LIBRARY_ID` | `zotero.library_id` |
| `PERSPICACITE_ZOTERO_LIBRARY_TYPE` | `zotero.library_type` |
| `PERSPICACITE_ZOTERO_BASE_URL` | `zotero.base_url` |
| `PERSPICACITE_CONFIG_PATH` | path of the config file to load when `-c` is not given |

---

## Related topics

- [Installation](../start/installation.md) — minimal config to get started
- [guides/institutional-pdf-access.md](../guides/institutional-pdf-access.md) —
  `pdf_download.cookies_path` setup
- [guides/zotero-integration.md](../guides/zotero-integration.md) — `zotero.*` config
- [reference/paper-source-enum.md](paper-source-enum.md) — `PaperSource` values that
  appear in provenance and stats

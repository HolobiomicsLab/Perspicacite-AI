# Search backends: keys, quotas and warnings

This page covers what each `search_literature` database needs, what its free tier allows,
and how to read an empty result. It is the living reference. The dated pages
`docs/archive/rate-limit-handling-2026-05-14.md` and `docs/archive/provider-matrix-status-2026-05-14.md`
are snapshots about LLM providers, not search backends.

## Reading an empty result

An empty result is not evidence that no literature exists until the `warnings` list has been
checked. Every throttled, abandoned or refused database is reported there:

| `warnings[].kind` | Meaning | What to do |
|---|---|---|
| `openalex_quota_exhausted` | OpenAlex refused the call because the daily credit budget is spent. `retry_after_s`, `remaining_credits`, `credits_required` and `prepaid_remaining_usd` come from OpenAlex's own headers. OpenAlex is then skipped for the rest of the process until `retry_after_s` has passed. | Wait for the reset (00:00 UTC) or query other databases. |
| `rate_limit_blocked` | One or more databases answered HTTP 429 and contributed nothing. | Wait, add a key, or query other databases. |
| `rate_limit_low` | A database's remaining quota is low; the next calls may be throttled. | Space out calls. |
| `partial_results_timeout` | A database did not finish within the collection deadline. Its collector is stopped, so it does not keep using the quota after the call returns. | Narrow the year range or query one database. |
| `requested_databases_unavailable` | Named databases were not searched. `reasons` says why for each: a key, a contact address, a setting, the `scilex` extra, or repeated failures. Nothing else is substituted. | Give what is missing, or name others. |
| `unknown_apis_dropped` | Names passed to SciLEx that it does not handle. | Informational. |
| `source_paused` | The named databases refused a recent call (HTTP 429, or a spent Valency quota). They were not asked this time. `retry_after_s` tells when they will be. | Nothing: the other databases answered. Name others if you need more. |
| `valency_quota_exhausted`, `valency_auth_failed`, `valency_error`, `valency_notice` | Valency refused the call (quota, token) or returned a notice. `database` is `valency`. | Wait for the quota reset, check the token, or query other databases. |

## Default databases

A search that names no database asks:

1. `valency` when its key is set, otherwise `europepmc`;
2. `openalex`;
3. `pubmed`, when a contact address is set (`keys.contact_email`).

`search_literature` also adds the databases of the question's field: `europepmc` for life
sciences, `pubchem` for chemistry, `inspire` for particle physics, `dblp_sparql` for computer
science when it is enabled. `search.default_databases` replaces the whole list. `GET /api/databases` and
the `suggest_databases` tool give what applies on your server, and what each of the other
databases needs.

The lists are merged by adding ranks (reciprocal rank fusion): a paper that several databases
rank high comes first, and each database has its place in a short list. Measured on 26 December
2026 with twelve topics, mostly in metabolomics, and a language model as judge: 12.3 of the
first 20 papers were about the topic with Valency, OpenAlex and PubMed, 10.5 without any key.

With `article_type`, the search keeps reviews, articles, conference papers or preprints only.
OpenAlex, PubMed and Europe PMC take this type in the request. The papers of the other databases
are sorted by the type they state, their DOI or their title, and `warnings` counts those left out.

`semantic_scholar`, `arxiv` and `core` are searched only when named. Measured on 24 December 2026 with
seven questions from different fields: Valency gave 20 papers with their abstracts in 2 to 4 s
each time, OpenAlex 20 in 1 to 3 s; Semantic Scholar without a key and arXiv gave none, after
about 30 s. The arXiv route matches the whole query as one exact phrase, so it suits a term of
one to three words.

A database that answers HTTP 429 is not asked again for five minutes (longer if it says so).

## Per database

| `databases=` | Route | Key | Free allowance and behaviour |
|---|---|---|---|
| `pubmed` | Standalone Entrez adapter | `keys.ncbi` (optional). The adapter needs a real `keys.contact_email`; without one it is skipped, and SciLEx's PubMed answers instead when the extra is installed. | 3 requests/s without a key, 10 with one. Results are sorted by relevance. When this adapter runs, SciLEx's own PubMed backend is not queried, so one call never hits NCBI twice. |
| `europepmc` | Europe PMC REST | none | Searches titles and abstracts, then the full text when they give too few papers. A query with its own fields, as in `AUTH:"Huber F"`, is sent as it is. |
| `arxiv` | SciLEx | none | arXiv asks for a 3 s gap between requests, so only the most recent years that fit the collection deadline are queried, one query per year (about 9 years at the default 36 s deadline). |
| `semantic_scholar` | SciLEx | `keys.semantic_scholar` (optional) | Without a key, the public tier throttles almost immediately. With a key, requests start 1 s apart and the pacing adapts: each 429 doubles the gap (up to 16 s, or the server's `Retry-After`) and the request is retried while the collection deadline allows; successes shorten the gap again. A contended key makes searches slower, not empty. When the last retry is refused too, the database is paused for five minutes. The whole year span is sent as one ranged query (`year=2001-2026`). Do not share a key between two running servers: they share its rate limit. |
| `openalex` | Direct | `keys.openalex` (optional), sent as `api_key=`; `keys.contact_email` is sent as `mailto=`. | Credit-based since 2026: the free tier is 1,000 credits ($0.10) a day and a search costs 10, so about 100 searches a day, reset at 00:00 UTC. KB builds, DOI discovery and citation snowballing call OpenAlex too and draw on the same budget. The whole year span is sent as one ranged query. |
| `google_scholar` | SerpApi, else a [browser](#browser) | `keys.serpapi` (SerpApi has a small free tier and paid plans); `keys.openrouter` for the CAPTCHA fallback | Needs `google_scholar.enabled: true` and `google_scholar` in `search.enabled_providers`. Without SerpApi, Google answers a headless browser with a CAPTCHA; with `google_scholar.openrouter_fallback_enabled: true` and an OpenRouter key (`OPENROUTER_API_KEY` alone is enough), an OpenRouter web search answers instead. Perspicacité never solves or bypasses a CAPTCHA. |
| `valency` | Valency MCP server (`semantic_search_papers`, streamable HTTP) | `keys.valency` / `VALENCY_API_KEY` (bearer token from valency.io) | Asked first by default whenever a token is set (list `"-valency"` in `search.enabled_providers` to turn it off). Free tier: 100 calls a day, 1,000 a week for a verified account. Semantic search over PubMed, arXiv, bioRxiv, medRxiv, ChemRxiv and other preprint servers; results carry DOI, abstract, authors and date; an arXiv paper gets the DOI that arXiv registers. **Each query is sent to Valency Systems, Inc. (United States), which logs the queries of free accounts.** Its [terms](https://www.valency.io/legal/terms/) limit a free account to personal, non-commercial research and forbid giving third parties access through your token: do not set one on a server that you open to others. Quota or auth refusals come back as a `valency_quota_exhausted` / `valency_auth_failed` warning. |
| `ads` | NASA ADS | `keys.ads` (free token) | Skipped without a token. |
| `core` | CORE | `keys.core` (optional) | Works without a key at a lower rate limit. |
| `ieee`, `springer` | SciLEx | `keys.ieee`, `keys.springer` | Left out without a key. |
| `dblp` | SciLEx, or DBLP's SPARQL service with `dblp_sparql` in `search.enabled_providers` | none | Computer science. |
| `pubchem`, `inspire` | Standalone providers | none | Usual courtesy limits. PubChem's PubMed hop uses `keys.contact_email` and `keys.ncbi`. |
| `crossref` | Accepted name, but no search provider is configured | — | Returns `requested_databases_unavailable`. Crossref is still used for DOI metadata during ingestion. |

Each key above is a `keys.<name>` field of `config.yml` with one or more
environment-variable aliases (table below). Keys go in the server's environment (the shell
or `.env`) or in the git-ignored `config.yml`, never in Git; the environment wins over
`config.yml`. The server reads `.env` and `config.yml` at start-up and only sees variables
present in the shell that started it, so restart it after adding a key.
`uv run perspicacite -c config.yml keys` shows where each key comes from, never its value.

## Keys

One row per entry of the credential registry (`src/perspicacite/config/credentials.py`).
Resolution order: the environment variables in the order listed, then `keys.<name>`, then the
deprecated config path (logged once as `credential_legacy_path_used`). Empty values count as
unset. Keys marked "Exported" are copied into the environment at start-up when they are set
only in `config.yml`, because LiteLLM and Hugging Face read them from there; the shell always
wins. A unit test (`tests/unit/test_credentials_docs_drift.py`) keeps this table,
`config.example.yml` and `.env.example` in step with the registry.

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
| `keys.browser_endpoint` | `PERSPICACITE_BROWSER_ENDPOINT` | — | Address, with its token, of a running browser to use instead of Google Chrome for the general web search and Google Scholar. See [Browser](#browser). |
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

## OpenAlex keys

OpenAlex issues API keys and sells prepaid credits. When `keys.openalex` (`OPENALEX_API_KEY`)
is set, it is sent as `api_key=`, both by SciLEx searches and by the direct OpenAlex calls in
the download pipeline, citation snowballing and the agentic fallback search. The contact
e-mail (`keys.contact_email`) travels separately as `mailto=`. Logged URLs are redacted, so
neither value appears in the server log.

## Browser

The general web search (`general_web_search`), Google Scholar without SerpApi and the last tier of
the title → DOI lookup read their pages in a browser. They need the `browser` extra
(`uv sync --extra browser`) and use the first of these:

1. the browser of `keys.browser_endpoint`, when it is set;
2. Google Chrome, when it is installed, in a session of its own, without your profile;
3. Playwright's Chromium, which `uv run playwright install chromium` downloads.

`keys.browser_endpoint` is the address of a browser that already runs and speaks the Chrome
DevTools Protocol. When it does not answer, the search is an error: Chrome does not replace it.

[blood-browser](https://github.com/context-dot-dev/blood-browser) is one, much lighter than Chrome.
Its authors call it pre-alpha and say that nobody has audited its security, so give it a container
without access to your files (version 0.1.12 was tested):

```bash
TOKEN=$(openssl rand -hex 16)
docker run -d --name blood-browser --restart unless-stopped --init --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges --memory 1g -p 127.0.0.1:9222:9222 \
  -e BLOOD_BROWSER_TOKEN="$TOKEN" ghcr.io/context-dot-dev/blood-browser:0.1.12
echo "PERSPICACITE_BROWSER_ENDPOINT=ws://127.0.0.1:9222/?token=$TOKEN" >> .env
```

The server reads `.env` at start-up, so restart it. To go back to Google Chrome, remove the line.

The pages of articles that are
[opened with your cookies](../guides/institutional-pdf-access.md#publishers-that-refuse-programs)
never go to that browser: they stay in the one installed on the computer.

DuckDuckGo refuses the browsers that it takes for robots. The general web search is then an error,
not zero results. It answered Google Chrome, Playwright's Chromium and blood-browser on 29 December
2026.

## How searches fan out

- With no `year_min`/`year_max`, the default window is the last 25 years.
- Semantic Scholar and OpenAlex receive the window as a single ranged query. arXiv and
  SciLEx's PubMed backend need one query per year and are capped to fit the deadline.
- An explicit `databases` list selects exactly those databases. It never falls back to the
  full provider set.
- When a collection deadline passes, the abandoned collectors receive a stop signal checked
  before each request. An HTTP request already in flight may finish (its timeout is cut to the
  remaining budget), but no further request is made.

## Checks from the shell

```bash
# OpenAlex credit state (a 429 here means today's free budget is spent)
curl -s -D - -o /dev/null "https://api.openalex.org/works?search=test&per-page=1" | grep -iE "^HTTP|retry-after|x-ratelimit-remaining"
# PubMed reachability
curl -s "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=molecular+networking&retmode=json" | head -c 200
```

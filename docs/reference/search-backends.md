# Search backends: keys, quotas and warnings

This page covers what each `search_literature` database needs, what its free tier allows,
and how to read an empty result. It is the living reference. The dated pages
`docs/rate-limit-handling-2026-05-14.md` and `docs/provider-matrix-status-2026-05-14.md`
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
| `requested_databases_unavailable` | An explicitly requested database is unknown, not configured, or circuit-broken. Nothing else is substituted. | Check the name and the configuration below. |
| `unknown_apis_dropped` | Names passed to SciLEx that it does not handle. | Informational. |

## Per database

| `databases=` | Route | Key | Free allowance and behaviour |
|---|---|---|---|
| `pubmed` | Standalone Entrez adapter | `NCBI_API_KEY` (environment, optional). The adapter needs a real `pdf_download.unpaywall_email`. | 3 requests/s without a key, 10 with one. Results are sorted by relevance. When this adapter runs, SciLEx's own PubMed backend is not queried, so one call never hits NCBI twice. |
| `europepmc` | Europe PMC REST | none | Selected whenever it is named, whatever the query's domain. |
| `arxiv` | SciLEx | none | arXiv asks for a 3 s gap between requests, so only the most recent years that fit the collection deadline are queried, one query per year (about 9 years at the default 36 s deadline). |
| `semantic_scholar` | SciLEx | `pdf_download.semantic_scholar_api_key` in `config.yml`, or `SEMANTIC_SCHOLAR_API_KEY` / `SCILEX_SEMANTIC_SCHOLAR_API_KEY` | Without a key, the public tier throttles almost immediately. With a key, requests are paced to 1/s. The whole year span is sent as one ranged query (`year=2001-2026`). Do not share a key between two running servers: they share its rate limit. |
| `openalex` | SciLEx | **No key is sent yet** (see below). | Credit-based since 2026: the free tier is 1,000 credits ($0.10) a day and a search costs 10, so about 100 searches a day, reset at 00:00 UTC. KB builds, DOI discovery and citation snowballing call OpenAlex too and draw on the same budget. The whole year span is sent as one ranged query. |
| `google_scholar` | SerpAPI, else headless Chromium | `SERPAPI_API_KEY` (paid) | Without SerpAPI, Google answers headless browsing with a CAPTCHA. Perspicacité never solves or bypasses a CAPTCHA. |
| `ads` | NASA ADS | `search.ads_api_key` (free token) | Skipped without a token. |
| `pubchem`, `inspire`, `dblp` | Standalone providers | none | Usual courtesy limits. |
| `crossref` | Accepted name, but no search provider is configured | — | Returns `requested_databases_unavailable`. Crossref is still used for DOI metadata during ingestion. |

Keys go in the server's environment or in the git-ignored `config.yml`, never in Git. The
server only sees environment variables present in the shell that started it, so restart it
after adding one.

## Known limitation: OpenAlex keys

OpenAlex now issues API keys and sells prepaid credits, but Perspicacité does not send a key
yet. SciLEx passes its configured OpenAlex value as `mailto=` (the old polite-pool
convention), and the direct OpenAlex calls in `pipeline/` (`download/discovery.py`,
`download/openalex_oa.py`, `download/title_resolver.py`, `snowball.py`, `cite_graph.py`,
`orcid.py`, `external_id_resolver.py`) and in `rag/agentic/orchestrator.py` and
`integrations/zotero_license.py` send none. A key would raise nothing until that is wired.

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

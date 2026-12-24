# Using Perspicacité from an AI agent

This guide is for people who connect an agent (Claude Code, Codex, Cursor, Mimosa-AI and others)
to Perspicacité over MCP, and for the agents themselves. It covers the first workflow to run,
how to read results, quotas and time budgets.

Connect the harness first: [Connect an AI harness](../start/index.md#connect-an-ai-harness).
Every tool and its parameters are listed in [MCP tools](../reference/mcp-tools.md), generated
from the code.

## Start with `get_usage_guide`

Call `get_usage_guide` before a multi-step task. It takes no arguments and returns the server's
own guidance, built from the running code:

- `capabilities`: what this server can do;
- `decision_rules`: translate non-English queries, when to set `optimize_query`, when to call
  `suggest_databases`, which tool and mode to pick, how to read the envelope;
- `tools`: one entry per registered tool, with `name`, `purpose`, `when_to_use` and `key_knobs`;
- `knob_defaults`: recommended parameter values.

When this page, the `perspicacite-mcp` skill and `get_usage_guide` disagree, `get_usage_guide`
is right: it describes the server you are talking to.

For Claude Code, the
[`perspicacite-mcp` skill](https://github.com/HolobiomicsLab/Perspicacite-AI/blob/main/.claude/skills/perspicacite-mcp/SKILL.md)
carries the same guidance in more detail (query shaping, multi-KB routing, embedding-aware
retrieval settings, a troubleshooting table). Install it as shown on the
[Claude Code page](../start/harnesses/claude-code.md#add-the-skill).

## A first workflow

The usual path goes from a question to a knowledge base to a grounded answer.

### 1. Search

```text
search_literature(query="ion identity molecular networking", max_results=20)
```

Pass the user's words largely as they are; the server rewrites the query once for search
(`optimize_query`, on by default). For author searches, set `optimize_query=False`: the rewrite
can drop a surname it does not recognize as a scientific term. For an unfamiliar field, call
`suggest_databases(query)` first and pass its `recommended` list as `databases=[...]`.

The result holds `papers`, `warnings`, `errors_by_database` and `searched_query`. Read
`warnings` before you conclude anything from an empty or short list
([Reading results](#reading-results)).

### 2. Build or extend a knowledge base

Pick one:

- **From a search, in one call:** `build_kb_from_search(query=..., kb_name=..., max_results=20)`.
  It searches, filters, downloads full text and ingests, and creates the KB if needed. Use
  `dry_run=True` to see the selected DOIs first. It can take many minutes.
- **From DOIs you already chose:** `create_knowledge_base(name=...)`, then
  `add_dois_to_kb(kb_name=..., dois=[...])` (up to 200 DOIs per call). Use this after
  `search_literature`, after `screen_papers`, or with DOIs the user gave you.
- **For one paper:** `ensure_kb(doi=...)` creates and fills a per-paper KB named
  `asb-paper-<doi-slug>`, or returns it at once if it already has content. ASB uses it for
  grounding; `ground_paper(doi, question)` asks a question against that KB.

Then check that the KB has content. `add_dois_to_kb` returns `added_papers`,
`added_with_full_text`, `added_metadata_only`, `added_chunks`, `skipped_duplicates`, `failed`
and `warnings`. `build_kb_from_search` returns a report with `searched`, `filter_reasons`,
`added_papers`, `added_chunks` and `failed`. When `added_papers` is 0, stop and find out why
(paywall, no open-access copy, all duplicates) before querying: an empty KB returns no passages
and no error, which looks like a retrieval failure.

Papers without reachable full text are indexed from their abstract as a single chunk. They are
searchable but rarely win against full-text papers on specific questions.

### 3. Answer

- **A written, cited answer:** `generate_report(query=..., kb_name=..., mode="advanced")`.
  Start with `basic` or `advanced`. Use `agentic`, `literature_survey` or `contradiction` only
  when the task asks for a survey or an agreement check: they take several times longer. `max_total_seconds` bounds the whole call in
  every mode. A timeout is a failed envelope that retains retrieved `sources`. If
  `truncated=true` and `completion_reason="max_tokens"`, the cited answer reached its output cap
  and its `warnings` describe the cut. Modes: [RAG modes](../concepts/rag-modes.md).
- **A deep research over several papers:** the agent carries it out itself. The recipe is in the
  skill (`references/deep-research.md`), in the MCP prompt `deep_research`, and in the answer of
  `generate_report(mode="deep_research")`, which is off by default on the server.
  [More](../concepts/rag-modes.md#deep-research-in-your-own-agent).
- **Raw passages for the agent to reason over:**
  `get_relevant_passages(query=..., kb_name=..., k=8, adaptive=True)`. With `adaptive=True` the
  server rephrases and retries once when the first attempt finds nothing; `attempts` and
  `refined_query` show whether it did.
- **Advanced-selected passages for self-synthesis:** `search_fused_passages` takes the original
  question plus the agent's own rephrasings and returns their fused Advanced-mode selection
  without calling the server LLM; set `paper_context_chars=12000` to also read the per-paper text
  the mode writes its answer from, when the agent writes the synthesis itself.
- **Passages similar to a sentence you already hold:** `search_by_passage` with the literal
  text, not a rewrite.
- **The complete text of one retrieved paper:** `get_paper_content(doi=...,
  kb_name=passage["kb_name"])`. For a paper found by a knowledge-base search, pass that
  passage's `kb_name`: the tool reads the KB's full-text chunks first and only tries the
  network when the KB has no full-text copy. With `kb_names=[...]`, the first KB holding full
  text wins.

Pass `passages` from `get_relevant_passages` unchanged to `extract_parameters_from_passages` or
`extract_failure_modes_from_passages`. A stringified or reshaped list is rejected.

Several KBs: pass `kb_names=[...]` instead of `kb_name`. They must share one embedding model;
name a KB directly when you know it. Otherwise use `list_knowledge_bases(name_contains=...)`,
follow `next_offset` while `has_more` is true, or use `route_kbs(query)` to rank candidates by
topic. The listing shows each KB's `embedding_model`. See
[Embeddings and reranking](../concepts/embeddings-and-reranking.md).

## Reading results

Every tool returns a JSON string.

Success:

```json
{"success": true, "ok": true, "...": "tool-specific keys"}
```

Failure:

```json
{"success": false, "ok": false, "error": "human-readable message"}
```

Check `success` first. `ok` is a deprecated alias kept for older clients; use `success`. Some
responses also carry `usage` (tokens and cost), `attempts` and `query_rephrasings` or
`refined_query`.

`success: true` does not mean the result is complete. Look at:

- **`warnings` in `search_literature`.** A list of objects, each with a `kind`, for every
  database that was throttled, out of quota, timed out, refused or not configured. For example
  `openalex_quota_exhausted` (with `retry_after_s`), `rate_limit_blocked`,
  `partial_results_timeout` and `requested_databases_unavailable`. The full table is in
  [Search backends](../reference/search-backends.md#reading-an-empty-result).
- **`errors_by_database` in `search_literature`.** One entry per database queried; `null` means
  it ran cleanly, a string is its error. When every database fails, the call returns
  `success: false`.
- **`query_optimization` and `warnings` in `web_search`.** They show whether the rewrite was
  applied or fell back, which providers failed and when no provider returned a paper. Papers
  from providers that did answer are still returned.
- **`warnings` in `add_dois_to_kb`.** Plain sentences for the cases where nothing or only part
  was added: all DOIs failed, all were already in the KB, or some failed. The KB can be
  unchanged while `success` is `true`.

An empty search is evidence that no paper matches only when `warnings` is empty and
`errors_by_database` is all `null`. Otherwise report which database did not answer, and why.

## Quotas and keys

Free tiers are small and shared by every search, KB build and citation walk on the server:

- **OpenAlex:** about 100 searches a day on the free daily credits, reset at 00:00 UTC.
- **Valency:** 100 calls a day with a free account, 1,000 a week once verified. Asked first by
  default when its key is set.
- **Semantic Scholar:** throttles almost at once without a key. Searched only when you name it.
- **PubMed:** 3 requests per second, 10 with `NCBI_API_KEY`.

Keys belong to the person running the server, in `.env` or `config.yml`, never in a prompt or a
tool argument. `uv run perspicacite -c config.yml keys` shows which keys are set, by name only.
Per-database keys, quotas and behavior: [Search backends](../reference/search-backends.md).

A database that refuses a call is left alone for five minutes: the next searches skip it and
report `source_paused` with the seconds left.

Habits that save quota: query a KB you already built before searching again, name the databases
you need instead of fanning out to all of them, and use `dry_run=True` before a large
`build_kb_from_search`.

## Time budgets

Typical durations from the tool docstrings:

| Tool | Typical time |
|---|---|
| `search_knowledge_base`, `get_relevant_passages` | under a few seconds |
| `search_literature` | 5 to 15 s, up to about 50 s |
| `get_paper_content` | under a few seconds from a KB; 5 to 30 s from the network |
| `verify_quotes` | the time to read each paper once |
| `generate_report` (`basic`, `advanced`) | 30 to 120 s; 180 s default hard budget |
| `add_dois_to_kb` | 5 to 30 s per paper |
| `build_kb_from_search` | minutes to tens of minutes |

Set the client's tool timeout to at least several minutes. `cancel_task(task_id)` stops a
cancellable tool (`generate_report`, `web_search` and the search-to-KB path) at its next safe
point.

## Resources and prompts

Besides tools, the server exposes MCP resources (`perspicacite://info`, `perspicacite://kbs`,
`perspicacite://kb/{name}`, `perspicacite://kb/{name}/papers`, `perspicacite://kb/{name}/log`)
and prompts for common tasks (deep research, literature review, comparing two papers, summarizing a KB,
ingesting DOIs, screening a topic). Clients that show resources and prompts let you browse KBs
without calling a tool.

## Security

Without a token, anyone who can reach the port can read and change every KB and spend the
server's LLM credits, so the server binds only `127.0.0.1` unless a token is set. With
`auth.token` (or `PERSPICACITE_AUTH_TOKEN`), `/mcp` and `/api/*` both require
`Authorization: Bearer <token>`.

---
name: perspicacite-mcp
description: Use when searching the literature or a knowledge base through the Perspicacité MCP server — shaping the query, choosing databases, tool and report mode, reading the result envelope — when a question needs a deep research over several papers, which you then carry out yourself — and when a tool answers llm_failed, a report comes back empty or as an error text, or an extraction comes back empty, so that the answer has to be written from the server's search results.
---

# Goal

Drive the Perspicacité MCP server well: translate and shape queries, pick the
right database fan-out, choose the correct tool and report mode, and read the
`{success, ...}` response envelope. By default the server retrieves and you
write the answer (§10). This file is a stable snapshot; for the
authoritative, current tool index call `get_usage_guide` (see Live reference).
If a `LEARNINGS.md` sits next to this file, read it too: it holds notes
specific to the installation at hand.

# 1. Translate non-English queries

The pipeline is tuned for English. Translate any non-English user query to
English before searching, but keep the original wording for display and for the
citation/quote you show back to the user.

# 2. Query shaping

- Pass the user's text through largely **verbatim**. Do not pre-rephrase it.
- For literature search, leave `optimize_query` on (default) so the server runs
  its own one-shot LLM rewrite; set `optimize_query=False` only when you need an
  exact verbatim query. The response surfaces `fallback_reason` if the rewrite
  failed and the verbatim query was used.
- **Author searches:** set `optimize_query=False`, or better, resolve the author
  to an ORCID/OpenAlex id and filter by it. The rewrite is tuned for topical
  recall and may drop a bare surname it does not recognise as a scientific term
  (e.g. "Libis" → dropped), turning an author search into a topic search.
- For passage search (`search_by_passage`), pass the **raw** sentence/paragraph
  text — that tool matches on the literal input, so do not rewrite it.

# 3. Database selection

`suggest_databases` runs a fast deterministic heuristic (no LLM, ~25ms) —
always worth calling when the domain is unfamiliar. Pass its `recommended`
list directly as `databases=[...]` to `search_literature` or `generate_report`.
Known databases: `valency`, `openalex`, `pubmed`, `europepmc`, `pubchem`,
`inspire`, `arxiv`, `semantic_scholar`.

- Without `databases`, a search asks `valency` when the server has its key,
  then OpenAlex and PubMed. `valency` covers PubMed, arXiv and the preprint
  servers and searches by meaning: write a short sentence, not keywords. It
  sends the query to a company in the United States, so name other databases
  for a confidential subject.
- `semantic_scholar` without a key and `arxiv` often take 30 s for nothing.
  Name them only for a reason. `arxiv` matches the whole query as one phrase.
- A `source_paused` warning names databases that refused a recent call. They
  were skipped; go on with the others.

# 4. Tool-choice decision table

| You want | Call |
|----------|------|
| A synthesized, cited answer | the search tools, then your own synthesis (§10); `generate_report` in the cases §10 lists |
| A raw list of candidate papers | `search_literature` |
| Passages similar to a sentence/paragraph you hold | `search_by_passage` |
| Which papers of a KB matter for a question | `search_knowledge_base`: each paper once, with its best passage |
| Keyword passages from a KB | `get_relevant_passages(adaptive=True)`: 3 passages of each paper, then more if `k` is not reached; `max_per_paper` sets a strict limit |
| What one paper of a KB says on a point | `get_relevant_passages(query, kb_name, paper_doi=...)`; for a table or a whole section, `get_paper_content` |
| What the `advanced` mode retrieves, without its synthesis | `search_fused_passages` (newer servers; `get_usage_guide` lists it) |
| Structured numeric parameters from passages | `extract_parameters_from_passages` |
| Documented failure modes / limitations from passages | `extract_failure_modes_from_passages` |
| Ambiguous or multi-step research | the `agentic` recipe (§10.3); `generate_report(mode="agentic")` in the cases §10 lists |
| Which of my KBs is most relevant to a query | `route_kbs` |
| Grow a KB by following citation edges | `expand_kb_via_citations` |
| Search a skill KB with EDAM IRI pre-filter (L2 skill routing) | `search_skill_kb` |
| Extract typed claims (Bucur SuperPattern) from passages | `extract_claims_from_passages` |
| Build then query a reasoning graph of claims across a KB | `build_claim_graph` → `query_claim_graph` (`claim_graph_export` → JSON-LD; `claim_graph_status` to poll) |

The claim tools (`extract_claims_from_passages`, the `*_claim_graph` family) require the
`indicium` package (public; `uv pip install indicium-standard indicium-adapters`); they return
a clear error when it isn't installed. `export_astra` does **not** — it projects any claim
set onto an ASTRA Analysis with no extra dependency. The claim graph's RDF backend is
public (`uv sync --extra graph`).

Use `adaptive=True` on `get_relevant_passages` for terse or jargon-heavy
queries: the server runs the optimizer once and retries if the first pass
returns nothing. The response `attempts` array and `refined_query` field show
whether the retry fired.

**Extraction tools (`extract_*_from_passages`) — critical:**  
Pass the `passages` list returned by `get_relevant_passages` **as-is** — do
not serialise it to a string, truncate it, or restructure it. The tool
validates the list structure on arrival; a stringified or restructured payload
causes an immediate error (~100ms). The correct call pattern is:

```
result = get_relevant_passages(query=..., kb_name=..., k=8)
extract_failure_modes_from_passages(
    passages=result["passages"],   # exact list, not str(result["passages"])
    context="<domain description>"
)
```

# 5. KB management pitfalls

**Paywalled or inaccessible DOIs silently produce empty KBs.**  
`add_dois_to_kb` gracefully skips papers it cannot retrieve (no OA PDF, no
PMC XML, no arXiv). The response shows `added` / `skipped` / `errored`
counts. Always check that `added >= 1` before calling `search_by_passage`,
`get_relevant_passages`, or `expand_kb_via_citations` on that KB — operating
on an empty KB returns zero results without an error, which can look like a
retrieval failure when it is really an ingestion failure.

**Abstract-only papers produce one chunk, not paragraph-level chunks.**  
When full text cannot be fetched, Perspicacité indexes the paper as a single
metadata chunk: `Title / Authors / Year / DOI / Abstract`. This chunk IS
searchable and will appear in `search_by_passage` results — but a paper with
full text produces many more chunks, so full-text papers dominate ranked
results. Expect lower recall from abstract-only papers on specific passage
queries.

**Multi-KB retrieval uses `kb_names` (list), not `kb_name` (string).**  
`search_by_passage`, `get_relevant_passages`, and `generate_report` accept
either `kb_name="single_kb"` or `kb_names=["kb_a", "kb_b"]` — never both.
When passing `kb_names`, all KBs must share the same embedding model; the
server checks compatibility and errors if they differ. Each result hit carries
`kb_name` identifying its origin KB.

**KB routing before blind multi-KB search.**  
When you hold several KBs and are unsure which is most relevant, call
`route_kbs(query=..., candidate_kbs=[...])` first. It returns a ranked list so
you can target `search_by_passage` at the winner rather than fan-out across
all KBs.

**Full compatible-routing workflow (do this for multi-KB setups):**

1. `list_knowledge_bases` → each KB carries `embedding_model` and a
   `retrieval_hint` (`embedding_strength`, `recommended_reranker`,
   `recommended_hybrid`). Newer servers return 100 knowledge bases per call:
   filter with `name_contains`, and page with `next_offset` while
   `has_more` is true. An installation can hold thousands, so filter first.
2. `route_kbs(query, candidate_kbs=[...])` → rank the KBs you kept by relevance
   to the query. Without `candidate_kbs` every KB is ranked, on name and
   description first; read `warnings` to see how many had their titles read.
3. **Group the chosen KBs by identical `embedding_model`** before passing them
   as `kb_names`. Mixed-embedding groups are rejected by the server (you'll get
   an embedding-compat error). If the top hits span two embeddings, query each
   compatible group separately and merge yourself.
4. Set `use_hybrid` / `use_reranker` for the call from the winning KB's
   `retrieval_hint` (see §6.1).

# 6. Modes and screening

A mode is a recipe: you follow it yourself with the search tools (§10.3), or
the server runs it for you (`generate_report(mode=...)`, in the cases §10
lists). The policy below holds either way; the latencies are those of
`generate_report`.

**Default policy — prefer `basic` (standard RAG) or `advanced`.** These two cover
the large majority of queries at low latency. Use `advanced` as the standing
default (best single-claim retrieval); drop to `basic` for a fast answer from a
well-targeted KB. **Use `agentic`, `literature_survey` or `contradiction` only
when the task explicitly asks for it** (e.g. "survey the field", "do these
papers agree/refute X?") **or genuinely requires agreement analysis** — those
modes cost ~3–10× the latency, so do not reach for them by default.

**Deep research is yours to carry out.** When a question splits into several
parts and needs several papers combined, follow
[references/deep-research.md](references/deep-research.md) with the search
tools. Never call `generate_report(mode="deep_research")` for it: the server
mode is off by default, and slow and costly where it is on.

- `basic` — quick single-pass retrieval + synthesis, no rerank. Lowest latency
  (~12s). Good for a fast factual answer from a well-targeted KB.
- `advanced` — query expansion + WRRF fusion + screening (default). Use this
  unless you have a specific reason not to.
- `deep_research` — a recipe you follow, not a server mode (see above). A
  server that has it off answers `mode_disabled: true` with the same recipe.
- `contradiction` — surfaces agreement / disagreement / open questions across
  papers. Use for "does the literature support/refute X?" questions.
- `agentic` — multi-step, intent-driven orchestration with tool use. For
  ambiguous, multi-step tasks where the path isn't known up front.
- `literature_survey` — broad survey with theme clustering + recommendations.
  Broad-scope, **not retrieval-tuned** — don't use it to find a specific paper.

**Mode quick-pick:** specific factual answer → `basic` or `advanced`; best
recall/quality single claim → `advanced`; agree/refute survey → `contradiction`;
deep multi-paper synthesis → the deep research recipe; open-ended/tooling →
`agentic`.

When precision matters, set `screen_method` (`bm25` | `rerank` | `llm`) and a
`screen_threshold` in [0, 1]. Use `max_papers_to_download` to cap full-text
fetches, `recency_weight` (>0) to bias toward recent work, and `kb_names` to
fan across several knowledge bases (they must share an embedding model).

# 6.1 Embedding-aware retrieval tuning (advanced)

A KB search ranks by words and by meaning together, whatever the embedding
model: leave `use_hybrid` alone. The reranker depends on the **strength of the
KB's embedding model** — read it from `list_knowledge_bases` →
`embedding_model` / `retrieval_hint`. Per-request knobs let you adapt without
reconfiguring the server:

| KB embedding | `use_hybrid` | `use_reranker` | Why |
|--------------|--------------|----------------|-----|
| Weak/local (`all-MiniLM-L6-v2`, base BGE, SPECTER2, PubMedBERT) | leave default (on) | leave default (on) | The words find papers that the vectors miss, and the cross-encoder rerank adds ~10pp on SciFact. |
| Strong instruction-tuned (`Qwen3-Embedding`, `codestral-embed`, `text-embedding-3-large`, `gemini-embedding`) | leave default (on) | **`False`** | A general cross-encoder *demotes* correct hits (measured: −1 to −5pp). The words do not: on 216 questions about 525 papers with `text-embedding-3-large`, the right paper comes first for 91 % of them, against 71 % by meaning alone. Not measured with the other models of this row. |

Rule of thumb: **`retrieval_hint.recommended_hybrid` → `use_hybrid`** and
**`retrieval_hint.recommended_reranker` → `use_reranker`**. Both default to
`None` (= the server's configured behaviour), so omit them unless you're
overriding. A server older than 2.3.0 had another rule for the words, and does
not recommend them for a strong embedder: follow its hint.

Finer control: `bm25_weight` / `vector_weight` set the blend explicitly
(`vector_weight=1.0, bm25_weight=0.0` = meaning only). The default is equal
halves; in `generate_report(mode="advanced")` the server's LLM chooses them for
each question.

**KB-compatibility constraint:** the embedding model is fixed at ingest time —
you cannot embed a query with a different model than the KB was built with
(dimension mismatch → silent zero results). So choose the *embedding per KB*,
and per query choose only the *KB*, the *mode*, and these *retrieval knobs*.

# 7. Reading results

- Every tool returns a JSON string with a `{success: true/false, ...}`
  envelope. Check `success` before using the payload; on failure read `error`.
- Some responses append `META: {...}` telemetry tails and embed fields such as
  `usage` (tokens/cost), `attempts` (passage-retrieval tries), and
  `query_rephrasings` / `refined_query`. Use these to see whether a retry fired
  or the query was rewritten.
- A result with a `retraction` field was retracted or is under an expression of
  concern. Say so where you cite it, with its notice
  (`https://doi.org/<notice_doi>`). `match: title` means that only the title
  agrees, to be checked. No field does not mean a sound paper: the list may
  lack it, or the server may not check.
- `add_dois_to_kb` response carries `added`, `skipped`, and `errored` counts.
  Treat `added == 0` as a signal to investigate access before proceeding.
- A failed call to the server's LLM answers `success: false` with
  `llm_failed: true`. On an older server `success: true` only means the tool
  ran: a failed LLM call comes back there as a successful envelope with an
  error text, an empty report or an empty list inside (§10.1).

# 8. Perspicacité-deeper-work principle

Perspicacité KB is used **after** the L1/L2 router has identified a relevant
skill — for deeper work *within* that skill's domain. Not as primary
search-from-cold-start.

The four-layer routing architecture (ASB-Skills release design §6):

| Layer | Mechanism | When it fires |
|-------|-----------|---------------|
| **L0** | Plugin README + router SKILL.md description | Session start |
| **L1** | `_router/SKILL.md` (auto-generated per collection), loaded by default; calls `search_skill_kb` | First domain mention |
| **L2** | `search_skill_kb(query, edam_topics?)` — EDAM-pre-filtered → embed-ranked | Router invokes it |
| **L3** | Load specific SKILL.md body via Read tool | After top-k decision |
| **L4** | Indicium claim verification | On-demand, accuracy-critical |

**When to use Perspicacité KB (correct):**
- The router has identified a relevant skill domain (L1 has fired)
- You need parameter ranges, failure modes, or related papers for *that* skill's domain
- You need claim evidence against the original literature

**When NOT to use Perspicacité KB as primary search:**
- Cold-start: user asks a question with no prior domain routing
- Use `search_literature` or `generate_report` from the live database instead

**`search_skill_kb` vs `search_knowledge_base`:**
Use `search_skill_kb` (not `search_knowledge_base`) when searching a KB that was
ingested from an ASB-Skill collection (`source_format=asb-skill-collection-v1`).
It adds an EDAM IRI pre-filter that cuts the candidate set ~10× before embedding
ranking — the precision multiplier that makes large skill libraries scale. Pass
`edam_topics` from the collection's known topics for best results.

# 9. Troubleshooting / failure diagnosis

| Symptom | Most likely cause | What to check / do |
|---------|-------------------|--------------------|
| Zero results, no error | Empty KB (ingestion failed) **or** embedding mismatch | Re-check `add_dois_to_kb` `added>=1`; confirm you queried the KB with its own embedding (single-KB path or same-embedding `kb_names`). |
| Zero results on multi-KB | Mixed embeddings in `kb_names` | `list_knowledge_bases` → group by `embedding_model`; query compatible groups separately. |
| Author search returns topic papers | `optimize_query` dropped the surname | Set `optimize_query=False` or filter by ORCID/OpenAlex id (§2). |
| Strong-embedder KB recall feels off after a rerank | Cross-encoder demoting good hits | Set `use_reranker=False` for that call (§6.1). |
| `extract_*_from_passages` errors instantly | `passages` was stringified/restructured | Pass `result["passages"]` verbatim (§4). |
| `agentic` / `deep_research` return ERR for every claim | `llm_cache.db` is a 0-byte file | Recreate the `llm_cache` table (see Perspicacité CLAUDE.md Gotcha 5). |
| A tool answers `llm_failed: true`; on an older server `report` is an error text or empty, an extraction returns `[]`, LLM screening scores everything 0.0 | The server's LLM is unavailable (no credit, bad key, provider outage) | Keep the search tools and do the reasoning yourself (§10). |
| `mode_disabled: true` from `generate_report` | The server's `deep_research` mode is off, as intended | Follow the `recipe` of the answer, the same text as `references/deep-research.md`. |
| Very high latency | Large `max_papers_to_download`, or a server that still runs `deep_research` | Prefer `advanced`; cap `max_papers_to_download`; set `max_total_seconds`. |
| Low recall from some papers | They're abstract-only (one chunk) | Expected; full-text papers dominate ranked results (§5). |

To localise a retrieval miss: run `search_fused_passages` as it is, then with
`use_hybrid=False` (meaning only). If only the second finds the passage, words of
the question pull other papers up: rephrase it, or lower `bm25_weight`.

# 10. Search with Perspicacité, write the answer yourself

Search and retrieval need no LLM on the server. Synthesis, extraction, LLM
screening and query rewriting use the server's own LLM: often a smaller model
than the one you run on, billed to the server's owner per call, and able to
fail on its own. So the default division of work is this: Perspicacité
supplies the passages, papers and DOIs, and you do the reasoning, with the
recipe of the mode (§10.3) and under the rules of §10.4.

Ask the server for the synthesis instead (`generate_report`, the `extract_*`
tools, `method="llm"`) in these cases:

| Case | Why the server's LLM |
|------|----------------------|
| The user asks for the server's report, or the output has to be the server's (testing a mode, comparing runs) | the modes are fixed; your synthesis is not |
| The user asks for a quick or a cheap answer | one call, a report of a few thousand characters |
| A bulk step: LLM screening of dozens of papers, extraction over dozens of passages, a survey of 50 to 100 abstracts | it would fill your context |
| You cannot hold the passages: little context left, or a small model | the passages of one question run to tens of thousands of characters |

What the choice costs, from a comparison on twelve questions over two
knowledge bases, between an agent on a mid-size model following the `advanced`
recipe and `generate_report(mode="advanced")`. Both cited the paper that holds
the answer every time, and both declined the question the knowledge base
cannot answer. The agent's answers were fully right slightly more often, drew
on two to four times as many papers for the broad questions, and held no
figure that was not in the retrieved passages. They took about two and a half
times as long and several times as many tokens. Once, the server had read
further into a paper than the agent's searches reached (step 3 of the
`advanced` recipe is there for that).

When the server's LLM is down (§10.1) there is no choice left: everything is
done as described here. Make that switch on your own, without asking the user
first.

## 10.1 Recognise a failed server LLM

A server that reports LLM failures (its `get_server_info` has an `llm` block)
says so in the envelope:

| Call | What a failed LLM looks like |
|------|------------------------------|
| `generate_report`, any mode | `success: false`, `llm_failed: true`, `completion_reason: "llm_error"`, `error` starting with `LLM synthesis failed:`; `sources` still lists what retrieval found. Without a key, the `error` starts with `No key for the language model` and comes at once, without `sources` |
| `extract_*_from_passages`, `screen_papers(method="llm")` | `success: false`, `llm_failed: true`; when only some batches failed, `success: true` with a `warnings` list |
| LLM relevance scoring in `search_literature` / `web_search` | the papers are kept with `relevance_score: null`, and `warnings` says so |
| `route_kbs(method="llm")` | `method_used: "bm25"` and a `warnings` entry |
| `search_literature` | still returns papers; `query_optimization.fallback_reason` is `timeout` or `llm_error`, and the call is slower |
| `get_server_info` | `llm.missing_key` names the variable to set when the model has no key; `llm.last_call.ok` is `false` after a failed call (`last_call` is `null` before any call) |

An older server returns the same failures with `success: true`:

| Call | What a failed LLM looks like |
|------|------------------------------|
| `generate_report`, `basic` / `advanced` | `report` starts with `Error generating response:`; `sources` is still filled (retrieval worked) |
| `generate_report`, `contradiction` | `report` is `(Synthesis failed: …)`, after a long wait |
| `generate_report`, `deep_research` / `agentic` | `report` is `""` and `papers_used` is 0 |
| `extract_parameters_from_passages`, `extract_failure_modes_from_passages` | an empty list, although the passages plainly contain such content |
| `screen_papers(method="llm")` | every `score` is 0.0, `kept` false, `reason` empty: it screens out everything |
| `route_kbs(method="llm")` | the same ranking as `bm25`, with no `reason` |

One such result is enough to switch. Then:

- Make no further call that needs the server's LLM in this task: no retry in
  another mode, no `method="llm"`. Each one waits for the same failure.
- The `sources` of a failed report name the papers retrieval found. Fetch
  their passages with the search tools (§10.2) and start from there.
- Never report "nothing found" from an empty extraction, an all-zero screening
  or a `null` score. Read the passages yourself first.
- On an older server, `get_server_info` does not report the LLM's health:
  the signatures above are the test.
- A report that fails without `llm_failed` (`error` starting with
  `Report generation failed:`, `completion_reason: "error"`) stopped on
  something else, often the embedding service. Run one KB search before you go
  on: if it fails too, see the end of §10.2.

## 10.2 What works without the server's LLM

| Need | Call | Setting |
|------|------|---------|
| KB passages | `search_knowledge_base`, `search_by_passage`, `get_relevant_passages`, `search_fused_passages` | none; they need the KB's embedding provider, not the LLM |
| Candidate papers | `search_literature` | `optimize_query=False`; write the keyword query yourself; `relevance_method="bm25"` or `"rerank"` |
| Full text, metadata, references | `get_paper_content`, `get_paper_references` | for a long paper, `outline_only=True`, then `sections=[...]` |
| Checking exact words | `verify_quotes` (newer servers) | the wording only, not that the quote supports your sentence |
| Screening | `screen_papers` | `method="bm25"`, then judge the borderline papers yourself |
| KB routing | `route_kbs` | `method="bm25"` |
| Building a KB | `add_dois_to_kb`, `build_kb_from_search`, `expand_kb_via_citations` | no `screen_method="llm"` |

If KB search itself returns an error, the embedding provider is down too. Only
`search_literature` and `get_paper_content` remain; tell the user that the
knowledge bases cannot be searched for now.

## 10.3 Follow the recipe of the mode

A report mode is retrieval followed by reasoning. Do the same retrieval with
the search tools and the same reasoning yourself. Read
[references/harness-side-modes.md](references/harness-side-modes.md) for the
steps and constants of the mode before you start, and
[references/deep-research.md](references/deep-research.md) for a deep research;
the summary below only tells
you which recipe to open.

| Mode | Retrieval you run | Reasoning you do |
|-----------------------|-------------------|------------------|
| a precise question (a value, a condition, a table) | ten passages, at most three per paper; or the named paper only | answer from the passage that states it |
| `basic` | one query | answer from the top passages |
| `advanced` | the question plus three rephrasings, fused; then more of each kept paper | answer from what you read |
| `contradiction` | 25 passages, at most two per paper, grouped by paper | claims per paper, then agree / disagree / open |
| `deep_research` | a plan of sub-questions, each retrieved, with a literature search where the KB falls short, then a search for contrary evidence | an evidence table, checked, then a synthesis |
| `literature_survey` | a broad `search_literature` over several databases | themes from the abstracts, then papers to read |
| `agentic` | whatever the plan needs | plan, act, summarise per paper, replan |
| `extract_*_from_passages` | the passages you already hold | the same structured list, written by you |

The default of §6 holds here too: the `advanced` recipe unless the task asks
for more.

## 10.4 Rules for the answer

- Cite only papers and DOIs that a tool returned in this task, and state only
  what the retrieved passages or full texts say. Nothing from memory.
- Say whose work is whose, in one line: retrieval by Perspicacité (name the KB
  or the databases), synthesis by you. If the server's LLM failed on the way,
  say that too.
- When a server call failed, tell the user once what failed, quoting the
  error text, so that the server can be repaired.
- Google Scholar: a CAPTCHA is never solved or bypassed. When
  `google_scholar` returns nothing, use the other databases. Candidates from
  your own web search may be added only after `get_paper_content` or
  `search_literature` confirms each one (the DOI resolves and the title
  matches).

# 11. Live reference

Treat this file as a snapshot. For the authoritative current capabilities,
decision rules, full tool index, and knob defaults, call `get_usage_guide` —
prefer it over trusting this snapshot when planning a multi-step task.

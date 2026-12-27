# RAG Modes

Perspicacité offers five RAG modes, plus deep research carried out by your own agent. They
trade off cost, depth, and latency against each other. Choosing the right mode for your
question type is the single biggest lever on answer quality.

---

## Overview

| Mode | CLI value | Description | Best for | Typical LLM calls |
|------|-----------|-------------|----------|-------------------|
| Basic | `basic` | One search by meaning and by words + synthesis | Well-curated KB, quick factual questions | 1 |
| Advanced | `advanced` | Query expansion, hybrid scores and rank fusion | Broader KB search, precision over recall | 2-3 |
| Deep research | none, see [below](#deep-research-in-your-own-agent) | Your own agent, with the search tools and a recipe | Complex questions that need several papers combined | none on the server |
| Agentic | `agentic` | Intent-based agent with tool use, up to 5 iterations | Questions needing live discovery beyond the KB | 5-15 |
| Literature Survey | `literature_survey` | Broad search, theme clustering, AI recommendations | Mapping a research field, exploring a new topic | 10-50+ |
| Contradiction | `contradiction` | Multi-paper claim clustering into agreement / disagreement / open | Comparing conflicting findings | 3-8 |

---

## Basic

Basic mode searches the selected KB once, by meaning and by the words of the question
([how](embeddings-and-reranking.md#4-words-and-vectors-together)), keeps the best five papers, and
synthesizes an answer in one LLM call. It reads up to 8,000 characters of each paper
(see [What the model reads of a paper](#what-the-model-reads-of-a-paper)).

Use this when:
- Your KB is well-curated and focused on the topic
- You want a fast answer and the question is specific
- You are running a high-volume pipeline and cost matters

Do not use when:
- The question requires synthesizing across many loosely related papers
- The KB is broad and the question would benefit from query expansion
- You need to find papers that are topically adjacent but not obviously related

---

## Advanced

Advanced mode applies query expansion before retrieval: the original query is
rephrased into multiple sub-queries that target different aspects of the topic.
Each sub-query is scored by vectors and by words (BM25), and the results are merged using
Weighted Reciprocal Rank Fusion (WRRF). This improves precision for broad KBs where a single
query vector may not surface the most relevant papers. It reads up to 12,000 characters of
each paper.

Use this when:
- Your KB contains more than ~50 papers on a broad topic
- The question has multiple facets (e.g., "what are the effects of X on Y in the
  context of Z?")
- Basic mode returns obviously relevant papers alongside many off-topic ones

---

## What the model reads of a paper

A paper runs to 40,000 characters and more. A paper within the limit is read whole. Of a longer
one, the model reads the record, the abstract, and the pieces of about 150 words that are closest
to the question. Two orders are merged: the words that a piece shares with the question, and the
likeness of their vectors. A part of a table comes with its caption and its headings. The parts
keep the order of the paper, and `[...]` marks a cut.

An agent reads the same text with `search_fused_passages(paper_context_chars=12000)`.

The vectors of the pieces are computed the first time a paper is read, with the embedding model of
the KB. For five papers this takes about one second with the default local model, and two or three
with a remote one. They are then kept in the embedding cache
(`knowledge_base.embedding_cache_enabled`). When the model cannot answer, the rank of the
1,000-word passages gives the second order.

---

## Deep research, in your own agent

A question that splits into several parts and needs several papers combined is best carried
out by the agent you already use: Claude Code, Codex, Vibe or another MCP client. The agent
plans, searches with Perspicacité's tools, records each finding with its source, looks for
contrary evidence, checks the sources and writes the answer. You can follow it and redirect it.

The recipe is the same text everywhere:

- in the `perspicacite-mcp` skill, `references/deep-research.md`;
- in the MCP prompt `deep_research`, for clients that show prompts;
- in the answer of `generate_report(mode="deep_research")`, for an agent without the skill.

In the web app, **🔬 Deep research…** gives the request to paste into your agent. Without an
agent, use Advanced for one question or Literature Survey to map a field.

The server's own `deep_research` mode, formerly `profound`, is off by default. It planned,
searched and rewrote over several cycles, and sent whole papers to the model at each step: one
answer could take more than an hour. To reproduce earlier results, turn it on with
`rag_modes.deep_research_enabled: true`.

---

## Agentic

Agentic mode uses an intent-based agent that can call tools: it can run KB searches,
download full texts for papers it finds interesting, and (if SciLEx is installed)
search the live academic databases. The agent runs up to 5 tool-use cycles.

Use this when:
- The question requires papers outside the current KB
- You want the system to autonomously expand its evidence base
- You are comfortable with variable cost (5-15 LLM calls per answer)

Note: agentic mode works best with direct LLM API access (Anthropic, OpenAI). With
Ollama or agent-CLI routing, tool-use reliability degrades — stick to basic / advanced
/ profound modes for local-model deployments.

---

## Literature Survey

Literature Survey is designed for systematic field mapping. It runs a broad multi-pass
search, clusters the retrieved papers by theme, asks the LLM to recommend which
clusters are most central to the topic, and generates a structured survey report.

Use this when:
- You are entering a new research area and want a landscape overview
- You need to identify the key themes and open questions in a field
- You are willing to wait several minutes and spend 10-50+ LLM calls

Literature Survey supports **checkpoint/resume**: the intermediate state (retrieved
papers, clustered themes) is persisted to SQLite and can be resumed if the run is
interrupted. See `GET /api/survey/{session_id}` for status polling.

---

## Contradiction

Contradiction mode retrieves papers related to the question, extracts specific claims,
and groups them into three buckets: agreement, disagreement, and open questions. The
output is a structured view of the evidential landscape rather than a narrative answer.

Use this when:
- You are comparing conflicting findings across papers (e.g., meta-analytic questions)
- You want to understand which claims have strong consensus vs. which are contested
- You are doing a systematic review and need to map the disagreement space

---

## Selecting a mode

### CLI

```bash
perspicacite -c config.yml query "your question" --kb my-kb --mode basic
# modes: basic | advanced | contradiction
```

(Literature Survey and Agentic modes are available via the REST API and web UI; the
CLI `query` command covers basic, advanced and contradiction.)

### REST API

```bash
curl -sN -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "your question", "kb_name": "my-kb", "mode": "literature_survey", "stream": true}'
```

Mode values: `basic`, `advanced`, `agentic`, `literature_survey`, `contradiction`.

### MCP

Use the `generate_report` tool, which accepts the same mode strings.

---

## LLM tiering across modes

Each mode uses different LLM stages that can be routed to different models:

```yaml
llm:
  models:
    routing:    "claude-haiku-4-5"   # KB router (auto mode)
    screening:  "claude-haiku-4-5"   # paper relevance screen
    rephrase:   "claude-haiku-4-5"   # query rephrasing (advanced / profound)
    contextual: "claude-haiku-4-5"   # contextual retrieval prefix generation
  default_model: "claude-sonnet-4-5" # synthesis (all modes)
```

Leaving `models` empty routes all stages to `default_model` — the safe default.

---

## Related topics

- [concepts/knowledge-bases.md](knowledge-bases.md) — selecting and routing KBs
- [concepts/provenance.md](provenance.md) — how the retrieval trace is recorded per mode
- [reference/config.md](../reference/config.md) — `rag_modes.*` config keys

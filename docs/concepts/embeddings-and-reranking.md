# Embedding Provider × Reranker Policy

**Status:** active guidance for choosing embeddings, providers, and reranking.
**Last validated:** 2026-05-28 (Perspicacité-eval SciFact/NFCorpus + Qwen3 reranker probe).

This document answers three practical questions:

1. Which embedding model / provider should a KB use?
2. When should the cross-encoder reranker be ON vs OFF?
3. Why the two choices are coupled, and what the KB-compatibility constraint is.

---

## 1. TL;DR decision table

| KB content | Recommended embedding | Provider | Reranker | Hybrid (BM25) |
|------------|----------------------|----------|----------|---------------|
| **Biomedical / scientific (default)** | `all-MiniLM-L6-v2` | local | **ON** (ms-marco) | **ON** |
| Biomedical, higher recall | `BAAI/bge-m3` | local | ON (bge-reranker-v2-m3) | ON |
| Code | `openrouter/mistralai/codestral-embed-2505` | OpenRouter | **OFF** | ON |
| Hard / asymmetric retrieval | `openrouter/qwen/qwen3-embedding-8b` | OpenRouter | **OFF** | ON |
| General, hosted | `openrouter/openai/text-embedding-3-large` | OpenRouter | **OFF** | **ON** |

**The rule in one line:** *the reranker only helps when it adds signal the embedder lacks: ON
with a weak local embedder, OFF with a strong one. The words of the question help both.* See §3
(reranker) and §4 (words) for the measured evidence.

---

## 2. Using OpenRouter for embeddings

OpenRouter exposes an OpenAI-compatible `/embeddings` endpoint. Perspicacité reaches
it through the existing `LiteLLMEmbeddingProvider` — no code change needed, just a
model string with the `openrouter/` prefix and an `OPENROUTER_API_KEY` in `.env`
(the same key already used for LLM routing when `default_provider: openrouter`).

```yaml
# config.yml — a code knowledge base
knowledge_base:
  embedding_model: "openrouter/mistralai/codestral-embed-2505"   # 1536-dim, code-specialised
  similarity_threshold: 0.0          # API embeddings score lower than MiniLM; don't over-filter

rag_modes:
  reranker_enabled: false            # strong embedder → no cross-encoder (see §3)
```

Verified working via litellm on 2026-05-28 (`openrouter/` route, dims confirmed):

| Model | Dim | Note |
|-------|-----|------|
| `openrouter/mistralai/codestral-embed-2505` | 1536 | Mistral code embedding — best for code KBs |
| `openrouter/qwen/qwen3-embedding-8b` | 4096 | strongest general retriever we measured |
| `openrouter/qwen/qwen3-embedding-4b` | 2560 | smaller Qwen3 |
| `openrouter/baai/bge-m3` | 1024 | multilingual |
| `openrouter/openai/text-embedding-3-large` | 3072 | hosted general |
| `openrouter/google/gemini-embedding-001` | 3072 | hosted general |

Dimensions are registered in `LiteLLMEmbeddingProvider._get_dimension()`; add new
slugs there if you use a model not in the list (it defaults to 1536 otherwise).

> **Caution — local fallback dimension mismatch.** `create_embedding_provider(..., use_local_fallback=True)`
> wraps API embeddings with a local `all-MiniLM-L6-v2` (384-dim) fallback. If the
> OpenRouter call fails mid-ingest, the fallback emits 384-dim vectors that are
> incompatible with the KB's real dimension. For production API-embedding KBs,
> prefer a config that does not silently fall back, or monitor
> `fallback_triggered_count`.

---

## 3. The reranker switch (`reranker_enabled`)

Perspicacité's cross-encoder reranker runs on **web-search results** (the
`resolve_papers` enrich→rerank pipeline) and on **agentic relevance scoring** — it
does **not** rerank a search in a KB, which ranks by words and vectors (section 4). The
new `rag_modes.reranker_enabled` flag (default `True`) is the master switch; setting
it `False` (or leaving `reranker_model` empty) disables reranking everywhere and
skips the boot-time model prewarm.

### Why disable it for strong embedders — the data

SciFact dev (n=188), Qwen3-Embedding-8B first-stage retrieval, then rerank the
top-20 with a cross-encoder (`perspicacite-eval/scripts/qads_qwen3_rerank_probe.py`):

| First stage | + ms-marco CE | + bge-reranker-v2-m3 |
|-------------|---------------|----------------------|
| full (NDCG@10 0.906) | 0.892 (**−1.4 pp**) | 0.896 (**−1.0 pp**) |
| QADS topk_1024 (0.944) | 0.897 (**−4.7 pp**) | 0.901 (**−4.3 pp**) |

**Both a weak (ms-marco) and a strong (bge-reranker-v2-m3) cross-encoder DEGRADE a
SOTA instruction-tuned embedder.** Qwen3-8B already puts the gold doc in the top-5
~97–99% of the time (R@5 ≈ 0.97–0.99); a general cross-encoder reorders that
near-perfect list and demotes correct hits. The reranker is simply a worse relevance
judge than the embedder for this domain.

Contrast — `all-MiniLM-L6-v2` on SciFact: the ms-marco cross-encoder adds **+10.6 pp**
NDCG@10 (0.745 → 0.851). A weak bi-encoder leaves real headroom for a cross-encoder.

### Rule of thumb

- **Local weak embedder** (MiniLM 384-dim) → `reranker_enabled: true`.
- **Strong instruction-tuned / hosted embedder** (Qwen3, codestral-embed,
  text-embedding-3-large, bge-m3 at full strength) → `reranker_enabled: false`.
- On topically-uniform corpora (e.g. NFCorpus medical topics) the cross-encoder is a
  no-op even for MiniLM — disabling it costs nothing and saves latency.

---

## 4. Words and vectors together

A search looks in the whole KB for the chunks closest to the question by meaning, and for those
that hold its words. It ranks both together. Half of the score is the cosine. The other half is the
share of the question's words that the chunk holds, rare words counting more (BM25).

A name that only one paper uses, such as that of a tool, thus finds this paper even when the vectors
miss it. The words of a question in another language than the papers are mostly absent from the KB,
so they count for little.

What the words change, compared with vectors alone:

| Questions | Embedding | Vectors | Words and vectors |
|---|---|---|---|
| 216 on one of 525 metabolomics papers, right paper first / among five | text-embedding-3-large | 71 / 87 % | **91 / 99 %** |
| The same | MiniLM, chunks read whole | 64 / 81 % | **86 / 94 %** |
| The same, translated into French | text-embedding-3-large | 65 / 85 % | **77 / 91 %** |
| SciFact, 188 claims, NDCG@10 | text-embedding-3-large | 0.882 | 0.878 |
| SciFact | MiniLM | 0.796 | **0.853** |
| NFCorpus, 323 questions, NDCG@10 | MiniLM | 0.319 | **0.353** |
| NFCorpus | bge-small-en-v1.5 | 0.339 | **0.351** |
| SciDocs, 1,000 titles, NDCG@10 | MiniLM | 0.215 | 0.209 |

180 of the 216 questions were written by a language model from the papers, and they name the tools:
they favour words. NFCorpus and SciDocs were used only to check the rule once it was fixed.

- `rag_modes.<mode>.use_hybrid: false`, or `use_hybrid=False` in a request, leaves the words out.
- `bm25_weight` and `vector_weight` change the two halves. In the advanced mode, the LLM chooses them
  for each question. On these sets its choice does slightly better than two halves.
- The first search after a change reads the words of the KB, about 0.4 s for 1,000 chunks. They are
  then kept in memory.

An earlier rule re-ranked only the chunks that the vectors had found. With Qwen3-8B on SciFact, equal
weights then lost 1.4 points. The present rule has not been measured with Qwen3 or codestral.

| Stage | Weak embedder (MiniLM) | Strong embedder (Qwen3/codestral/OpenAI) |
|-------|------------------------|------------------------------------------|
| Cross-encoder reranker | ON (+~10 pp on SciFact) | OFF (−1 to −5 pp) |
| Words of the question | ON | ON |
| QADS topk dim mask | n/a (low-dim) | helps (+3.8 pp at top-1024 of 4096) |

## 6. KB compatibility constraint (why you can't swap embeddings per query)

The embedding model is **baked into the KB at ingest time**: ChromaDB stores vectors
of a fixed dimension produced by one model. Queries, and the papers added later, **must** be
embedded by the *same* model, or cosine search is meaningless. The server does this: it loads
the model of the KB when it is not the one of `knowledge_base.embedding_model`, which only
serves new KBs. A hosted model needs its key.

Consequences for agentic / MCP routing:

- An agent **cannot** freely pick an embedding model per query against one KB.
- `MultiKBRetriever.check_embedding_compat()` already refuses to fan a query across
  KBs that were embedded with different models — respect that error rather than
  working around it.
- What an agent **can** select per query: the **reranker** (text-based, KB-agnostic),
  the **RAG mode** (basic/advanced/…), and **which KB to route to** (if several exist).

### Recommended topology for mixed domains

Maintain one KB per (domain, embedding) pair and route by domain:

```
kb_biomed   → embedding: all-MiniLM-L6-v2          reranker: ON
kb_code     → embedding: codestral-embed-2505      reranker: OFF
kb_general  → embedding: text-embedding-3-large    reranker: OFF
```

Each KB advertises its embedding model in `kb_metadata`; the skill/MCP layer picks
the KB (and therefore the embedding) by the query's domain, and sets the reranker
per the §3 rule. Embedding choice is an **ingest-time, per-KB** decision; reranker is
the **cheap per-query knob**.

### How an agent discovers compatibility (MCP)

`list_knowledge_bases` returns, per KB: `embedding_model` and a `retrieval_hint`
(`embedding_strength`, `recommended_reranker`, `recommended_hybrid`). The agent
workflow:

1. `list_knowledge_bases` → see each KB's `embedding_model` + hint.
2. `route_kbs(query)` → rank KBs by relevance to the query.
3. Group the chosen KBs **by identical `embedding_model`** before passing as
   `kb_names` (mixed-embedding groups are rejected by `check_embedding_compat`).
4. Set reranker/hybrid from the `retrieval_hint`.

> **One server is enough:** it reads and fills each KB with the KB's own model. It keeps two
> such models loaded, besides its own.
>
> **Per-request override (no reconfig needed):** `generate_report` /
> `RAGRequest` accept `use_hybrid` and `use_reranker` (both `bool | None`,
> default `None` = config). So even on a single server an agent can flip them
> per call: set `use_reranker=False` when querying a strong-embedder KB. Effective for
> `basic`/`advanced`/`contradiction`; `deep_research`'s internal web step still
> uses the server default. Pull the recommendation straight from
> `list_knowledge_bases` → `retrieval_hint`.

---

## 7. Pointers

- Config field: `RAGModesConfig.reranker_enabled` (`src/perspicacite/config/schema.py`).
- Gate sites: `rag/resolve_papers.py` (web-search rerank), `web/state.py` (prewarm),
  `rag/agentic/orchestrator.py` (relevance rerank).
- Embedding dims: `llm/embeddings.py` `LiteLLMEmbeddingProvider._get_dimension()`.
- Evidence: `perspicacite-eval/docs/findings_2026_05_27.md` (Qwen3 QADS + reranker
  appendix), `perspicacite-eval/docs/sota_benchmarks_2026_05_27.md`.
- Tests: `tests/unit/test_reranker_enabled_flag.py`.

# Your first question

You need a running server and a KB with papers in it ([First knowledge base](first-knowledge-base.md)).

## In the web app

1. Start `./dev.sh` and open `http://localhost:3000`.
2. Select your KB.
3. Choose a mode. Start with **Basic**: it is the fastest and makes one LLM call for the answer.
4. Type the question and press Enter.

The answer streams in with its sources: one card per cited paper, which opens the abstract in a
side panel. The conversation is saved locally with its retrieval trace (the passages used and
the content level reached for each paper: structured full text, PDF text or abstract), and can
be exported ([Provenance](../concepts/provenance.md)).

The built-in page at `http://127.0.0.1:8000/` (served by `perspicacite serve` alone) offers the
same chat in a simpler interface.

## From the CLI

```bash
uv run perspicacite -c config.yml query "What methods are used for diamond magnetometry?" \
  --kb my-kb --mode basic
```

The CLI accepts `basic`, `advanced`, `deep_research` and `contradiction`. Use the web app, the
REST API or MCP for `agentic` and `literature_survey`.

## From the REST API

```bash
curl -sN -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What methods are used?", "kb_name": "my-kb", "mode": "basic", "stream": true}'
```

The response is a stream of server-sent events. If `auth.token` (or `PERSPICACITE_AUTH_TOKEN`)
is set, add `-H "Authorization: Bearer $PERSPICACITE_AUTH_TOKEN"`. Endpoints:
[REST API](../reference/rest-api.md).

## Choosing a mode

| Mode | What it does | Use it for | Relative latency |
|---|---|---|---|
| `basic` | One retrieval pass (BM25 + vector) and one synthesis call. | A quick factual answer from a focused KB. | Lowest |
| `advanced` | Query expansion, hybrid retrieval with WRRF fusion, reranking. | The default for most questions; best single-claim retrieval. | Low |
| `deep_research` | Up to three retrieval and synthesis cycles with planning and reflection. `profound` is an alias. | Questions that need several papers combined. | High |
| `agentic` | An agent classifies the intent, plans, and calls tools, including live literature search. | Open-ended or multi-step questions that may need papers outside the KB. | High |
| `literature_survey` | Broad search, theme clustering and paper recommendations. | Mapping a field. Not tuned for finding one specific paper. | Highest |
| `contradiction` | Groups claims across papers into agreement, disagreement and open questions. Needs three or more papers; with fewer it returns a normal answer and a note. | "Does the literature support X?" | Medium |

Start with `basic` or `advanced`. Move to the other modes when the question asks for a survey,
a synthesis across many papers or an agreement check. A seventh mode, `reasoning`, works over a
claim graph and needs the `indicium` package (`uv pip install indicium-standard indicium-adapters`).

Details and per-mode settings: [RAG modes](../concepts/rag-modes.md).

## If the answer is thin

- Check the KB: `curl -s http://127.0.0.1:8000/api/kb/my-kb/stats`. Abstract-only papers give
  one chunk each and are rarely retrieved for specific questions.
- Try `advanced`: query expansion finds passages that use different words from the question.
- Widen the KB with a [search](../guides/search-to-kb.md) or by
  [following citations](../guides/expand-via-citations.md).

## Next

- [Connect an AI harness](index.md#connect-an-ai-harness)
- [Using Perspicacité from an AI agent](../guides/agents.md)

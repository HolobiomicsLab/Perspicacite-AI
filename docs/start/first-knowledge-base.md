# Your first knowledge base

A knowledge base (KB) is a named collection of papers, split into chunks, embedded and stored
locally in ChromaDB, with its metadata in SQLite. Questions are answered from the KBs you
select. Background: [Knowledge bases](../concepts/knowledge-bases.md).

Pick one of the four routes below. Each works from the CLI without the server running, and the
BibTeX and DOI routes also work from the web app. Commands assume you are in the repository root
with `config.yml` and `.env` in place ([Installation](installation.md)).

KB names use letters, digits, hyphens and underscores.

## From a BibTeX file

Export a `.bib` from your reference manager, then:

```bash
uv run perspicacite -c config.yml create-kb my-kb --from-bibtex refs.bib --description "First KB"
```

For each entry with a DOI, Perspicacité fetches the best content it can reach (structured full
text from PMC or arXiv, then open-access PDF, then the abstract), chunks it, embeds it and
indexes it. A 20-entry file takes one to two minutes, depending on PDF availability.

To add another `.bib` to an existing KB:

```bash
uv run perspicacite -c config.yml add-to-kb my-kb --from-bibtex more-refs.bib
```

Add `--ingest-mode abstract_only` to either command to skip full-text download; it is much faster
on large files. More: [Importing BibTeX](../guides/ingest-bibtex.md).

## From a list of DOIs

Create an empty KB, then add DOIs through the REST API (the server must be running):

```bash
uv run perspicacite -c config.yml create-kb my-kb --description "Diamond sensors"

curl -s -X POST http://127.0.0.1:8000/api/kb/my-kb/dois/async \
  -H "Content-Type: application/json" \
  -d '{"dois": ["10.1038/s41586-023-06924-6", "10.1103/PhysRevLett.131.013001"]}'
# {"job_id": "...", ...}

# Follow progress (server-sent events)
curl -sN http://127.0.0.1:8000/api/jobs/<job_id>/events
```

From an agent, the MCP tools `create_knowledge_base` and `add_dois_to_kb` do the same.

## From a literature search

`search-to-kb` runs a multi-database search, filters the hits and ingests them in one command.
It needs no extra. With `uv sync --extra scilex`, it can also search Semantic Scholar and arXiv.

```bash
uv run perspicacite -c config.yml search-to-kb \
  --query "nitrogen vacancy diamond magnetometry" \
  --kb diamond-sensors \
  --max-results 30 \
  --min-year 2020
```

The KB is created if it does not exist. Add `--dry-run` to see the selected DOIs without
downloading anything, `--screen bm25` (or `rerank`, `llm`) to drop off-topic hits, and
`-d openalex -d pubmed` to choose the databases. Read the report at the end: it lists how many
hits each filter removed and any database that did not answer. More:
[Search to KB](../guides/search-to-kb.md).

## From Zotero

Zotero is reached through its desktop app's local API by default, which needs no key. In Zotero
7, enable **Settings → Advanced → Allow other applications on this computer to communicate
with Zotero**, then set in `config.yml`:

```yaml
zotero:
  enabled: true
```

For the cloud library instead, set `base_url: ""` and `library_id`, and add `ZOTERO_API_KEY` to
`.env`.

With the server running, preview one KB per top-level collection, then build them:

```bash
curl -s http://127.0.0.1:8000/api/zotero/plan > plan.json
# {"library_name": "...", "plan": [{...one entry per collection...}]}

curl -s -X POST http://127.0.0.1:8000/api/zotero/build-kbs/async \
  -H "Content-Type: application/json" \
  -d @plan.json
# {"job_id": "...", "sse_url": "/api/jobs/<job_id>/events"}
```

Edit `plan.json` first to drop collections you do not want. From an agent, use
`zotero_list_collections` then `zotero_ingest_collection_to_kb`, or `build_kbs_from_zotero`.
There is no CLI command for Zotero. More: [Zotero integration](../guides/zotero-integration.md).

## In the web app

With `./dev.sh` running ([Installation](installation.md#6-optional-the-web-app)), open
`http://localhost:3000`, go to **Knowledge bases** and click **+ New KB**. Give it a name, then
open the KB and paste DOIs (one per line, **Add DOIs**) or choose a `.bib` file
(**Add from BibTeX**).

## Check the result

```bash
uv run perspicacite -c config.yml list-kb
curl -s http://127.0.0.1:8000/api/kb/my-kb/stats
```

`stats` shows paper and chunk counts and how many papers have full text versus abstract only.
A KB with zero chunks answers nothing: check that ingestion added papers before you query it.
Papers behind a paywall fall back to their abstract; see
[institutional PDF access](../guides/institutional-pdf-access.md) to reach them with your own
subscription.

## Next

[Ask your first question](first-question.md).

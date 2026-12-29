# Ingest a BibTeX File

This guide covers how to import a `.bib` file into a Perspicacité knowledge base,
what happens during ingestion, and how to handle common issues.

---

## Prerequisites

- Perspicacité installed and configured: an LLM key and a contact e-mail
  (`keys.contact_email` in `config.yml`, or `PERSPICACITE_CONTACT_EMAIL`)
- A `.bib` file in standard BibTeX format

No running server is required for `create-kb` — it runs as a standalone command.

---

## Basic import

```bash
perspicacite -c config.yml create-kb my-kb --from-bibtex refs.bib
```

With a description:

```bash
perspicacite -c config.yml create-kb my-kb \
  --from-bibtex refs.bib \
  --description "Diamond magnetometry papers 2020-2026"
```

If the KB name is already taken, the command exits with an error. To add papers to an
existing KB from a BibTeX file, use `add-to-kb`:

```bash
perspicacite -c config.yml add-to-kb my-kb --from-bibtex more-refs.bib
```

---

## What happens during ingest

For each entry in the `.bib` file, the pipeline runs:

1. **Parse** — extract title, authors, journal, year, DOI, PMID, URL and abstract. Entries of
   every type are read. LaTeX accents, symbols and braces become plain text. An entry without a
   `doi` field takes that of its `doi.org` address or of its arXiv number.
2. **Discover** — look up the DOI against OpenAlex and Unpaywall to get the PMCID,
   arXiv ID, open-access status, and publisher-PDF link.
3. **Fetch full text** — try the content pipeline in priority order:
   - PMC JATS XML (structured sections + references)
   - arXiv HTML
   - OA PDF via Unpaywall
   - Publisher PDF via publisher-specific API (ACS, Springer, Wiley, Elsevier)
   - Institutional-access PDF if browser cookies are configured
   - The page of the article in Google Chrome with your cookies, when you allow it (see
     [publishers that refuse programs](institutional-pdf-access.md#publishers-that-refuse-programs))
   - Abstract only (from Crossref / OpenAlex metadata)
4. **Cache PDF** — write the PDF bytes to `data/papers/<doi>.pdf` and a `.meta.json`
   sidecar (when `pdf_download.cache_pdfs: true`, the default).
5. **Chunk** — split the text into chunks according to the configured strategy (default:
   token-based, `chunk_size: 1000`, `chunk_overlap: 200`).
6. **Embed** — compute chunk embeddings using the configured model
   (`knowledge_base.embedding_model`; `perspicacite init` sets the local `all-MiniLM-L6-v2`).
7. **Index** — write chunks and embeddings to the ChromaDB collection.

A paper without a DOI skips steps 2-4. It is indexed on the abstract of its entry, if there is one,
or on the PDF named in its `file` field. An entry that gives neither text nor abstract is not added.

### Entries that are not added

The command names them at the end, with the reason:

```
   Not added: 3
     - smith2020: not readable: a comma, quote or brace is missing
     - A paper without a DOI: no text and no abstract found: the entry has no DOI
     - A closed paper: no text and no abstract found
```

The web page shows the first ones. The REST API lists them all in `failed`.

### Entries without a DOI

BibTeX entries copied from Google Scholar have no DOI, and so no text. Ask for a lookup from the
title:

```bash
perspicacite -c config.yml create-kb my-kb --from-bibtex refs.bib --resolve-missing-dois
```

A DOI is taken only when the title, an author and the year match. The command shows each one, so
that you can check it. A lookup takes a few seconds.

---

## Adding papers to an existing KB

```bash
# Via CLI
perspicacite -c config.yml add-to-kb my-kb --from-bibtex more-refs.bib

# Via REST API (synchronous, small sets)
curl -X POST http://127.0.0.1:8000/api/kb/my-kb/bibtex \
  -H "Content-Type: application/json" \
  -d '{"bibtex": "<bib content as string>"}'

# Via REST API (asynchronous, recommended for > 20 papers)
curl -X POST http://127.0.0.1:8000/api/kb/my-kb/bibtex/async \
  -H "Content-Type: application/json" \
  -d '{"bibtex": "<bib content as string>"}'
# → {"job_id": "..."}
# Then poll: curl -sN http://127.0.0.1:8000/api/jobs/<job_id>/events
```

Duplicate DOIs are detected at the KB level and skipped — safe to re-run with
overlapping `.bib` files.

---

## Handling paywalled papers

Papers behind a paywall with no open-access version are stored as abstracts. To reach
them via institutional access, set up browser cookie export:

```bash
uv sync --extra cookies
perspicacite import-browser-cookies \
  --browser brave \
  --domain nature.com \
  --domain sciencedirect.com \
  --output ~/.config/perspicacite/cookies.txt
```

Then in `config.yml`:

```yaml
pdf_download:
  cookies_path: "~/.config/perspicacite/cookies.txt"
  cookie_domains:
    - "nature.com"
    - "sciencedirect.com"
```

See [guides/institutional-pdf-access.md](institutional-pdf-access.md) for the full
walkthrough.

---

## Checking results

```bash
# Paper count, chunk count, year distribution, source breakdown
curl http://127.0.0.1:8000/api/kb/my-kb/stats

# List papers (JSON)
perspicacite list-kb --json
```

The `stats` response includes a `by_content_type` breakdown showing how many papers were
ingested at each level (`structured`, `full_text`, `abstract`).

---

## Related topics

- [concepts/knowledge-bases.md](../concepts/knowledge-bases.md) — KB storage
  internals
- [guides/search-to-kb.md](search-to-kb.md) — building a KB from a literature search
  without a pre-existing `.bib`
- [guides/institutional-pdf-access.md](institutional-pdf-access.md) — reaching
  paywalled PDFs
- [reference/cli.md](../reference/cli.md) — `create-kb` and `add-to-kb` flags

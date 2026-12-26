# Capsules

A capsule is a folder that Perspicacité keeps next to the text of a paper: its figures, the
code repositories, datasets and accessions that it cites, and the list of its supplementary
files. An answer can then show the figure that a passage mentions, and an agent can fetch the
code of a paper.

---

## What a capsule contains

```
data/capsules/<paper_id>/          # 10.1038__s41586-023-06924-6 for a DOI
    metadata.json                  # DOI, title, authors, year, build time
    text/
        blocks.jsonl               # the text by paragraph, with its section and its figures
        figure_mentions.jsonl      # which paragraph mentions which figure
    figures/
        index.json                 # page, number and caption of each figure
        fig_003_i01.png
    resources.json                 # GitHub, Zenodo, DOIs and accessions found in the text
    supplementary/
        index.json                 # supplementary files listed by PMC, Springer or ACS
        files/                     # those that fetch_supplementary downloaded
    external/github/<owner>__<repo>/   # what fetch-resources downloaded
```

- The figures come from the PDF. A paper read from its XML, or known by its abstract, has none.
- A figure is found from its legend, such as "Figure 2." or "Scheme 1", and cut out of the page with
  its axes and all its panels. On 546 PDFs of papers, 85 % of the figures that the texts cite were
  found. Those of manuscripts that give the drawings apart from the legends are missed.
- The text is that of the import. Without it, it is read in the PDF, then in the knowledge base.

---

## Building capsules

The imports of the web page and of the REST API, those from Zotero and the local PDFs build the
capsule of each paper they add (`capsule.auto_build_on_ingest`, on by default). For the other
papers, and after a change:

```bash
# One paper
perspicacite -c config.yml build-capsule --paper "10.1038/s41586-023-06924-6" --kb my-kb

# Every paper of a KB
perspicacite -c config.yml build-capsules --kb my-kb
```

With MCP: `build_capsule(paper_id="10.1038/s41586-023-06924-6", kb_name="my-kb")` and
`build_capsules_for_kb(kb_name="my-kb")`.

These commands and tools also mark, in the knowledge base, the chunks that mention a figure or a
resource. Nothing is embedded again. A paper whose text is not in the base gets the text of its
capsule. A capsule that has the text of its paper is kept, unless `--force` is given.

---

## Fetching external resources

The `fetch-resources` command mines external URLs from a paper's text (GitHub
repository links, Zenodo records, Crossref-linked datasets) and optionally downloads
the referenced files:

```bash
perspicacite -c config.yml fetch-resources \
  --paper "10.1038/s41586-023-06924-6" \
  --kb my-kb
```

The addresses are those of `resources.json`. Text files (`.py`, `.R`, `.md`, `.yml`, etc.)
within size limits are fetched, stored under `external/` and added to the knowledge base, unless
`--no-ingest` is given. Binary files and files exceeding
`external_resources.zenodo_max_bytes_per_file` are skipped.

Supplementary information files can be fetched separately:

```bash
# Via MCP
await fetch_supplementary(paper_id="10.1038/s41586-023-06924-6", kb_name="my-kb")
```

SI sources tried in order: PMC OA S3 → Springer ESM → ACS.

---

## Figures in the answers

In the web page, the figures that the passages read mention come under the answer, in the simple and
advanced modes. Those whose legends are closest to the question come first. Click on one to enlarge
it.

```yaml
capsule:
  auto_build_on_ingest: true  # build the capsule of each paper added

multimodal:
  enabled: true               # false: no figures in the answers
  max_images: 6               # figures for one answer
```

The model that writes the answer does not see them. In the `contradiction` and `deep_research` modes
only, a model of `multimodal.vision_allowlist` also receives the images of the passages that are
marked with a figure.

---

## Zotero attachment push with capsule SI

When pushing papers to Zotero, capsule supplementary files can be attached alongside
the cached PDF:

```python
await push_to_zotero(
    dois=["10.1038/s41586-023-06924-6"],
    attach_pdf=True,
    attach_supplementary=True,   # uploads data/capsules/<doi>/supplementary/files/*
)
```

This uses Zotero's 4-step Web API file-upload protocol and requires cloud API access
(`api.zotero.org`). See [guides/zotero-integration.md](../guides/zotero-integration.md).

---

## Related topics

- [guides/ingest-bibtex.md](../guides/ingest-bibtex.md) — ingesting papers that will
  have capsules built on them
- [concepts/provenance.md](provenance.md) — how capsule content appears in the
  retrieval trace
- [reference/cli.md](../reference/cli.md) — `build-capsule`, `build-capsules`,
  `fetch-resources` subcommand flags
- [reference/mcp-tools.md](../reference/mcp-tools.md) — `build_capsule`,
  `build_capsules_for_kb`, `fetch_paper_resources`, `fetch_supplementary` MCP tools

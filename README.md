<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/lockup-dark.svg">
  <img alt="Perspicacité" src="docs/assets/brand/lockup-light.svg" width="440">
</picture>

**Keep the papers. Follow the evidence.**

Literature search, knowledge bases and grounded answers, for you and your AI agents.

[![CI](https://github.com/HolobiomicsLab/Perspicacite-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/HolobiomicsLab/Perspicacite-AI/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-holobiomicslab.github.io-0a2238?style=flat-square)](https://holobiomicslab.github.io/Perspicacite-AI/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-ISWC--C%202025-blue?style=flat-square)](#citation)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24627158-1682d4?style=flat-square)](https://doi.org/10.5281/zenodo.24627158)

</div>

**Perspicacité** (French for "insight") searches the scholarly literature across a dozen
databases, builds knowledge bases from what you find (BibTeX, DOIs, Zotero, PDFs), and answers
research questions with every claim traced to a real paper. It runs on your machine: your
knowledge bases, conversations and PDFs stay local, and only the calls to the LLM provider you
choose leave it. You use it from a web app, a REST API, or as an **MCP server** that Claude Code,
Codex, Cursor, VS Code and other agent harnesses call directly.

**Documentation: [holobiomicslab.github.io/Perspicacite-AI](https://holobiomicslab.github.io/Perspicacite-AI/)**
(sources in [`docs/`](docs/index.md)).

---

## Install

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), one LLM provider key.

```bash
git clone https://github.com/HolobiomicsLab/Perspicacite-AI.git
cd Perspicacite-AI
uv sync
cp config.example.yml config.yml
cp .env.example .env      # fill the key of your LLM provider (ANTHROPIC_API_KEY by default)
uv run perspicacite -c config.yml serve
```

The server listens on `http://127.0.0.1:8000`, with the MCP endpoint at `/mcp`. The first start
takes about a minute (it loads the local embedding model). `uv run perspicacite -c config.yml keys`
shows which credentials are configured and where each one comes from, never its value.

Every key, free quota and polite-pool address is listed in
[`docs/reference/search-backends.md`](docs/reference/search-backends.md); set at least your contact
e-mail (`PERSPICACITE_CONTACT_EMAIL`), which Unpaywall, NCBI, OpenAlex and Crossref use.

## Connect your AI harness

With the server running, point your harness at `http://127.0.0.1:8000/mcp` (streamable HTTP):

| Harness | Command or config |
|---|---|
| **Claude Code** | `claude mcp add --transport http --scope user perspicacite http://127.0.0.1:8000/mcp` |
| **Codex CLI** | `codex mcp add perspicacite --url http://127.0.0.1:8000/mcp` |
| **VS Code / Copilot** | `code --add-mcp '{"name":"perspicacite","type":"http","url":"http://127.0.0.1:8000/mcp"}'` |
| **Cursor** | `.cursor/mcp.json`: `{"mcpServers": {"perspicacite": {"url": "http://127.0.0.1:8000/mcp"}}}` |
| **Gemini CLI** | `~/.gemini/settings.json`: `{"mcpServers": {"perspicacite": {"httpUrl": "http://127.0.0.1:8000/mcp"}}}` |
| **Claude Desktop** and other stdio-only clients | a stdio-to-HTTP bridge for now; a built-in `perspicacite mcp` bridge is planned for 2.2 |

One page per harness, with checks: [docs/start/](docs/start/installation.md). Agents get the most out of
the tools with the [`perspicacite-mcp` skill](.claude/skills/perspicacite-mcp/SKILL.md) or the
live `get_usage_guide` tool.

### If you are an AI assistant helping someone install Perspicacité

Follow [`INSTALL_AGENT.md`](INSTALL_AGENT.md): every step has a check to run and an expected
output, and you stop at the first mismatch. Three rules:

- Never print, paste or commit a key. Keys go in `.env` or under `keys:` in `config.yml`, which
  the person fills; `perspicacite keys` reports sources only.
- Non-interactive shells do not read `~/.zshrc`; put keys in `.env` at the repository root.
- An empty search result comes with a `warnings` list (quota, missing key, backend down). Read
  it before concluding that no paper exists.

## First run

```bash
# 1. a knowledge base from a live search (multi-database search needs the SciLEx extra)
uv sync --extra scilex
uv run perspicacite -c config.yml search-to-kb --query "ion identity molecular networking" --kb iin --max-results 20

# 2. or from your own references
uv run perspicacite -c config.yml create-kb my-kb --from-bibtex refs.bib

# 3. ask a question
uv run perspicacite -c config.yml query "What does ion identity networking add to GNPS?" --kb iin
```

For the web interface, run `./dev.sh` instead of `serve`: it starts the backend and the Next.js
app at `http://localhost:3000` (streaming chat, KB management, database picker). Walkthrough:
[first knowledge base](docs/start/first-knowledge-base.md) and [first question](docs/start/first-question.md).

---

## Preview local ASB search

Use the original question to rank local ASB v3 skills and locate their evaluation criteria.

Download the [offline demonstration in French](examples/asb12/index.html) and open it locally.
Explore 344 skills from 12 open papers and compare simulated revisions with the published passages.
The embedded collection and paper excerpts are credited under CC BY 4.0 in the Sources panel.

```bash
python -m perspicacite.asb search /path/to/collections/metabolomics/v3 "cosine similarity threshold" --limit 3
```

[Read skills and prepare a review](docs/guides/asb-v3.md) explains the optional
competency-question input and the distinction between an exact quotation and
scientific support. [Review a revision](docs/guides/revisions.md) explains how
to preserve two versions of an article with the same DOI. Editorial imports
require separate software. No published record is changed by either command.

## What makes it different

- **Answers grounded in papers.** Each answer carries its retrieval trail: the passages used, the
  paper they come from, and the content level reached (structured full text, PDF, abstract).
  Traces are stored and export as RO-Crate.
- **Warnings instead of silent zeros.** A backend that is rate-limited, out of quota or missing a
  key says so in the result, so an agent can tell "no paper" from "no answer from the database".
- **Many sources, one pipeline.** Semantic Scholar, OpenAlex, PubMed, Europe PMC, arXiv, HAL, DBLP,
  Crossref, PubChem, INSPIRE, ADS, Google Scholar and Valency for search; PMC JATS, arXiv HTML,
  bioRxiv, open-access PDFs, publisher APIs and your institutional access for full text.
- **RAG modes for different depths.** `basic`, `advanced` (query expansion, hybrid BM25 + vector),
  `deep_research` (planning and reflection over several cycles), `agentic` (tool use, live search),
  `literature_survey` (field mapping) and `contradiction` (agreement, disagreement, open questions).
- **Knowledge bases you keep.** BibTeX, DOIs, Zotero collections, local PDFs, GitHub repositories;
  citation-graph expansion; per-paper capsules (figures, references, code, supplementary files);
  export to BibTeX, Obsidian or back to Zotero.
- **Any LLM.** Anthropic, OpenAI, DeepSeek, Gemini, OpenRouter, Ollama (local), or an agent CLI
  (Claude Code, Codex) as the model; ready-made presets in [`configs/`](configs/README.md).
- **Local-first.** ChromaDB and SQLite on your disk, no telemetry.

## Interfaces

| Interface | Where | Reference |
|---|---|---|
| MCP server | `http://127.0.0.1:8000/mcp` | [MCP tools](docs/reference/mcp-tools.md) (generated from the code) |
| REST API | `http://127.0.0.1:8000/api` | [REST API](docs/reference/rest-api.md) |
| CLI | `perspicacite --help` | [CLI](docs/reference/cli.md) |
| Configuration | `config.yml` | [Configuration](docs/reference/configuration.md), [presets](configs/README.md) |

## Status and limits

Perspicacité is research software in active use in the lab, at version 2.1.0 (see
[`CHANGELOG.md`](CHANGELOG.md)). Known limits:

- Install is from source for now; PyPI, an MCP Registry entry, a Claude Code / Codex plugin and a
  container image are planned with the 2.2 release pipeline.
- Without `auth.token` the MCP endpoint is unauthenticated, so the server binds `127.0.0.1` only; with a token, `/mcp` requires it.
- The local embedding model pulls PyTorch, so the first install is large.
- Free API tiers (Semantic Scholar, OpenAlex, Valency) have quotas; Perspicacité paces itself and
  reports exhaustion, but heavy use needs your own keys.
- The claim-extraction tools need [`indicium`](https://github.com/HolobiomicsLab/indicium), which is not
  declared as an extra yet: install it into the environment with `uv pip install indicium-standard indicium-adapters`.

## Family

Perspicacité is part of the [HolobiomicsLab](https://holobiomicslab.cnrs.fr/) agentic science
ecosystem: **Studium** (learning with AI tutors), **ASB** (Agentic Science Builder, provenance of
agent runs), **Indicium** (typed scientific claims), **Mimosa-AI** (multi-agent experiments) and
**Magnolia**. ASB and Mimosa-AI call Perspicacité over MCP for literature grounding.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) (CLA workflow), the
[code of conduct](CODE_OF_CONDUCT.md) and the [security policy](.github/SECURITY.md).
Development setup, tests and architecture: [`docs/development/`](docs/development/).

## Citation

Cite the software with [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
Each release is archived on Zenodo. The concept DOI
[10.5281/zenodo.24627158](https://doi.org/10.5281/zenodo.24627158) always resolves to the latest
version; version 2.1.0 is [10.5281/zenodo.24627159](https://doi.org/10.5281/zenodo.24627159).

Cite the paper too:

> L. Pradi, T. Jiang, M. Feraud, M. Bekbergenova, Y. Taghzouti, L.-F. Nothias. *An AI Pipeline for
> Scientific Literacy and Discovery: a Demonstration of Perspicacité-AI Integration with Knowledge
> Graphs.* ISWC-C 2025.

```bibtex
@inproceedings{pradi2025perspicacite,
  title     = {An AI Pipeline for Scientific Literacy and Discovery: a Demonstration of Perspicacit\'{e}-AI Integration with Knowledge Graphs},
  author    = {Pradi, Lucas and Jiang, Tao and Feraud, Matthieu and Bekbergenova, Madina and Taghzouti, Yousouf and Nothias, Louis-Felix},
  booktitle = {ISWC-C 2025},
  year      = {2025}
}
```

Multi-database search runs on SciLEx:

```bibtex
@softwareversion{scilex2026,
  title  = {SciLEx, Science Literature Exploration Toolkit},
  author = {Ringwald, C\'{e}lian and Navet, Benjamin},
  url    = {https://github.com/Wimmics/SciLEx},
  year   = {2026}
}
```

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

## Acknowledgments

[SciLEx](https://github.com/Wimmics/SciLEx) (multi-database search), [ChromaDB](https://www.trychroma.com/)
(local vector storage), [OpenAlex](https://openalex.org/) and
[Semantic Scholar](https://www.semanticscholar.org/) (search and citation graphs),
[Unpaywall](https://unpaywall.org/) (open-access discovery), Valency (semantic search).

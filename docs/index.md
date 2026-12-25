# Perspicacité

Perspicacité is a literature research assistant that runs on your own machine. It searches
scholarly databases (Semantic Scholar, OpenAlex, PubMed, Europe PMC, arXiv and others), builds
knowledge bases from what you find or from your own references (BibTeX, DOIs, Zotero, local
PDFs), and answers research questions from those papers.

You can use it from a web app, from the command line, through a REST API, or as an MCP server
that AI agents call directly: Claude Code, Codex, VS Code, Cursor, Claude Desktop and any other
MCP client. All four surfaces share the same retrieval and answer engine.

## Where to go

**Start.** Install Perspicacité, build a first knowledge base and ask a first question:
[Installation](start/installation.md), [First knowledge base](start/first-knowledge-base.md),
[First question](start/first-question.md).

**Use it from an AI agent.** Connect your agent harness to the running server
([Claude Code](start/harnesses/claude-code.md), [Codex](start/harnesses/codex.md),
[VS Code](start/harnesses/vscode.md), [Cursor](start/harnesses/cursor.md),
[Claude Desktop](start/harnesses/claude-desktop.md), [others](start/harnesses/other.md)),
then follow the [agent guide](guides/agents.md).

**Reference.** Every MCP tool, CLI command, REST endpoint and configuration key, generated from
the code: [MCP tools](reference/mcp-tools.md), [CLI](reference/cli.md),
[REST API](reference/rest-api.md), [Configuration](reference/configuration.md).

## What makes it different

- **Answers traced to papers.** Each answer lists the passages it used and the paper each
  passage comes from, with the content level that was reached (structured full text, PDF text
  or abstract only). The retrieval trace is stored with the conversation and can be exported.
  See [Provenance](concepts/provenance.md).
- **Local-first.** Knowledge bases (ChromaDB), conversations (SQLite) and cached PDFs stay on
  your disk. The calls that leave your machine are the ones to the LLM provider you choose and
  to the literature databases you search. The default embedding model runs locally and needs no
  key.
- **Five RAG modes.** `basic`, `advanced`, `agentic`, `literature_survey` and `contradiction`
  trade latency for depth. Deep research runs in your own agent, with a recipe. See
  [RAG modes](concepts/rag-modes.md).
- **Warnings instead of silent empty results.** When a database is rate-limited, out of quota,
  missing a key or not configured, the result says so in a `warnings` list. An agent can tell
  "no paper matches" from "the database did not answer". See
  [Search backends](reference/search-backends.md).

## Family

Perspicacité is part of the [HolobiomicsLab](https://holobiomicslab.cnrs.fr/) agentic science
tools:

- [Studium](https://github.com/HolobiomicsLab/Studium): adaptive teaching built from a corpus.
- [ASB](https://github.com/HolobiomicsLab/asb-skill-collections) (Agentic Science Builder):
  evidence-grounded skill collections and the provenance of agent runs. ASB calls Perspicacité
  over MCP to ground skills in the literature.
- [Indicium](https://github.com/HolobiomicsLab/indicium): typed scientific claims. The
  claim-graph tools in Perspicacité need it: `uv pip install indicium-standard indicium-adapters`.

## Other pages

- Concepts: [knowledge bases](concepts/knowledge-bases.md),
  [embeddings and reranking](concepts/embeddings-and-reranking.md),
  [capsules](concepts/capsules.md), [citation graph](concepts/citation-graph.md)
- Guides: [BibTeX import](guides/ingest-bibtex.md), [search to KB](guides/search-to-kb.md),
  [Zotero](guides/zotero-integration.md), [PDF extraction](guides/pdf-extraction.md),
  [institutional PDF access](guides/institutional-pdf-access.md)
- [Development](development/contributing.md): contributing, architecture, tests
- [Archive](https://github.com/HolobiomicsLab/Perspicacite-AI/tree/main/docs/archive): dated notes in the repository, not maintained

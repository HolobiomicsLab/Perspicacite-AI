# Start

These pages take you from a fresh clone to a running server, a first knowledge base and a first
answered question, then show how to connect an AI agent to the server.

1. [Installation](installation.md): install, add one LLM key, start the server, check it.
2. [First knowledge base](first-knowledge-base.md): from BibTeX, DOIs, a live search or Zotero.
3. [First question](first-question.md): ask in the web app or the CLI, and pick a RAG mode.

## Connect an AI harness

Perspicacité serves MCP over streamable HTTP at `http://127.0.0.1:8000/mcp` while
`perspicacite serve` is running. Each page below gives the command, a check and the usual
problems.

| Harness | Page |
|---|---|
| Claude Code | [Claude Code](harnesses/claude-code.md) |
| Codex CLI | [Codex](harnesses/codex.md) |
| VS Code (GitHub Copilot agent mode) | [VS Code](harnesses/vscode.md) |
| Cursor | [Cursor](harnesses/cursor.md) |
| Claude Desktop | [Claude Desktop](harnesses/claude-desktop.md) |
| Gemini CLI, other MCP clients, plain HTTP | [Other clients](harnesses/other.md) |

Once connected, read [Using Perspicacité from an AI agent](../guides/agents.md) for the
recommended workflow.

A one-line install with `uvx` is planned. Until then, install from source as described in
[Installation](installation.md).

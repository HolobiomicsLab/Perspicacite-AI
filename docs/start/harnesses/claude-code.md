# Claude Code

Connect [Claude Code](https://code.claude.com/docs/en/mcp) to the Perspicacité server running on
your machine.

## Before you start

The server must be running: `uv run perspicacite -c config.yml serve`
([Installation](../installation.md)). Check it with:

```bash
curl -s http://127.0.0.1:8000/api/health
```

## Add the server

```bash
claude mcp add --transport http --scope user perspicacite http://127.0.0.1:8000/mcp
```

- `--transport http` is streamable HTTP, the transport Perspicacité serves.
- `--scope user` makes the server available in all your projects. Use `--scope project` to
  write it to `.mcp.json` in the current project instead (shared with anyone who clones it), or
  leave the flag out for the default `local` scope (this project, only you).

## Or let Claude Code start Perspicacité (stdio)

Instead of a running server and an HTTP URL, register the stdio bridge from your checkout:

```bash
claude mcp add --scope user perspicacite -- uv run --directory /path/to/Perspicacite-AI perspicacite mcp
```

The bridge proxies to the server at `/mcp` and starts it in the background (`perspicacite serve`,
logging to `~/.perspicacite/logs/serve.log`) when it is not running, so all sessions share one
server. The first start loads the models and takes about a minute; later sessions connect in a
few seconds. With no `config.yml` in the checkout, the bridge uses the data home
`~/.perspicacite` and creates it on first use (`perspicacite init`). If the first start exceeds Claude Code's server startup timeout,
start Claude Code with `MCP_TIMEOUT=180000`, or run `perspicacite serve` once beforehand.

## Check the connection

```bash
claude mcp list
# perspicacite: http://127.0.0.1:8000/mcp (HTTP) - ✔ Connected
```

Inside a Claude Code session, `/mcp` shows the same status and the tool list. Then ask:

> Call the perspicacite `get_usage_guide` tool and summarize what it says.

A JSON answer with `"success": true` and a `tools` list means the connection works.

## Add the skill

The `perspicacite-mcp` skill teaches Claude Code how to drive the tools: query shaping,
database choice, tool and mode choice, and how to read the result envelope. It lives in the
repository at
[`.claude/skills/perspicacite-mcp/SKILL.md`](https://github.com/HolobiomicsLab/Perspicacite-AI/blob/main/.claude/skills/perspicacite-mcp/SKILL.md).

- Inside the Perspicacité repository it loads as a project skill, with nothing to do.
- To use it in your other projects, copy it to your personal skills folder:

  ```bash
  mkdir -p ~/.claude/skills
  cp -R .claude/skills/perspicacite-mcp ~/.claude/skills/
  ```

The skill is a snapshot. The `get_usage_guide` tool returns the server's current guidance and
wins when the two differ.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `✘ Failed to connect` | The server is not running, or still starting. | Start it and wait for `/api/health` to return `"status":"healthy"`. The first start takes about a minute. |
| Connection refused on another port | The server runs on a different port (`--port`, or `server.port` in `config.yml`). | Use the same port in the URL: `claude mcp remove perspicacite`, then add it again. |
| Tools appear but every call fails | The server lost its LLM key or the KB is empty. | Read the `error` field of the result; run `uv run perspicacite -c config.yml keys`. |
| `401` from `/mcp` after you set `auth.token` | With a token configured, `/mcp` requires it, like `/api/*`. | Add `--header "Authorization: Bearer $PERSPICACITE_AUTH_TOKEN"` to `claude mcp add`, or use the stdio bridge, which sends it itself. |

Slow tools (`build_kb_from_search`, `generate_report` in `deep_research` mode) can run for
minutes. Claude Code's default tool timeout is long; if you set `MCP_TOOL_TIMEOUT`, keep it
above ten minutes.

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

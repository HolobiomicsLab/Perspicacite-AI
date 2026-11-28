# Codex

Connect the [Codex CLI](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) to the
Perspicacité server running on your machine.

## Before you start

The server must be running: `uv run perspicacite -c config.yml serve`
([Installation](../installation.md)). Check it with:

```bash
curl -s http://127.0.0.1:8000/api/health
```

## Add the server

Add this table to `~/.codex/config.toml`:

```toml
[mcp_servers.perspicacite]
url = "http://127.0.0.1:8000/mcp"
tool_timeout_sec = 600
```

`url` selects the streamable HTTP transport. `tool_timeout_sec` raises Codex's default tool
timeout of 60 seconds: `search_literature` can take close to a minute, and `build_kb_from_search`
or a `deep_research` report can take several.

Or from the command line, then add `tool_timeout_sec` to the table it writes:

```bash
codex mcp add perspicacite --url http://127.0.0.1:8000/mcp
```

## Or let Codex start Perspicacité (stdio)

Instead of a running server and a URL, register the stdio bridge from your checkout:

```toml
[mcp_servers.perspicacite]
command = "uv"
args = ["run", "--directory", "/path/to/Perspicacite-AI", "perspicacite", "mcp"]
startup_timeout_sec = 180
tool_timeout_sec = 600
```

The bridge proxies to the server at `/mcp` and starts it in the background (`perspicacite serve`,
logging to `~/.perspicacite/logs/serve.log`) when it is not running, so all sessions share one
server. The first start loads the models and takes about a minute; later sessions connect in a
few seconds. With no `config.yml` in the checkout, the bridge uses the data home
`~/.perspicacite` and creates it on first use (`perspicacite init`). `startup_timeout_sec` covers that first start; Codex's default is
10 seconds.

## Check the connection

```bash
codex mcp list
```

`perspicacite` should be listed with its URL. In the `codex` TUI, `/mcp` shows the active
servers and their tools. Then ask:

> Call the perspicacite `get_usage_guide` tool and summarize what it says.

A JSON answer with `"success": true` and a `tools` list means the connection works.

## Guidance for the agent

The `get_usage_guide` tool returns the server's own guidance: decision rules, every tool with
its purpose and main parameters, and recommended defaults. Ask Codex to call it at the start of
a research task. The same guidance, written for Claude Code, is in
[`.claude/skills/perspicacite-mcp/SKILL.md`](https://github.com/HolobiomicsLab/Perspicacite-AI/blob/main/.claude/skills/perspicacite-mcp/SKILL.md).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| The server is missing from `/mcp` or fails to start | The Perspicacité server is not running, or still starting. | Start it and wait for `/api/health` to return `"status":"healthy"`. |
| Tool calls time out after 60 seconds | Default `tool_timeout_sec`. | Set `tool_timeout_sec = 600` in the table above. |
| Connection refused | Different port. | Use the port the server prints at startup. |
| `401` from `/mcp` after you set `auth.token` | With a token configured, `/mcp` requires it, like `/api/*`. | Add `bearer_token_env_var = "PERSPICACITE_AUTH_TOKEN"` to the table and export the token, or use the stdio bridge, which sends it itself. |

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

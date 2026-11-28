# Claude Desktop

Connect Claude Desktop to the Perspicacité server running on your machine.

Claude Desktop starts local MCP servers from `claude_desktop_config.json` as commands that talk
over stdio
([Connect to local MCP servers](https://modelcontextprotocol.io/docs/develop/connect-local-servers)).
Its custom connectors (**Settings → Connectors**) are for remote servers at an `https://`
address on the internet
([Connect to remote MCP servers](https://modelcontextprotocol.io/docs/develop/connect-remote-servers)),
which does not fit a server on `127.0.0.1`. Until Perspicacité ships its own Claude Desktop
bundle (planned), use the [`mcp-remote`](https://github.com/geelen/mcp-remote) bridge: a small
stdio program that forwards to the HTTP endpoint.

## Before you start

- The server must be running: `uv run perspicacite -c config.yml serve`
  ([Installation](../installation.md)). Check it with
  `curl -s http://127.0.0.1:8000/api/health`.
- Node.js must be installed (`node --version`): the bridge runs with `npx`, which downloads
  `mcp-remote` from npm on first use.

## Add the server

Open Claude Desktop, then **Settings → Developer → Edit Config**. This opens
`claude_desktop_config.json`:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`
- Linux: `~/.config/Claude/claude_desktop_config.json`

Add the `perspicacite` entry inside `mcpServers`:

```json
{
  "mcpServers": {
    "perspicacite": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://127.0.0.1:8000/mcp"]
    }
  }
}
```

Save, then quit Claude Desktop completely and start it again.

## Check the connection

1. In a conversation, click the **Add files, connectors, and more** button (bottom left of the
   input box), point to **Connectors**, choose **Manage connectors** and select `perspicacite`
   to see its tools.
2. Ask:

   > Call the perspicacite `get_usage_guide` tool and summarize what it says.

   A JSON result with `"success": true` means the connection works.

## Guidance for the agent

The `get_usage_guide` tool returns the server's own guidance: decision rules, every tool with
its purpose and main parameters, and recommended defaults. Ask Claude to call it at the start of
a research task.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `perspicacite` does not appear | Claude Desktop was not fully restarted, or the JSON does not parse. | Quit it completely and restart; check the file syntax. |
| The connector shows an error | The Perspicacité server is not running, or still starting. | Start it, wait for `/api/health` to return `"status":"healthy"`, then restart Claude Desktop. |
| `npx` errors | Node.js missing, or npm not installed globally (Windows). | Install Node.js LTS; run the bridge by hand to see the error: `npx -y mcp-remote http://127.0.0.1:8000/mcp`. |
| The bridge refuses the `http://` URL | `mcp-remote` expects HTTPS outside trusted networks. | Add `"--allow-http"` at the end of `args`. |
| Connection refused | Different port. | Use the port the server prints at startup. |
| You set `auth.token` and expect `/mcp` to need it | `auth.token` (or `PERSPICACITE_AUTH_TOKEN`) protects `/api/*` only. | `/mcp` has no authentication today; no `--header` is needed. Keep the server on `127.0.0.1`. |

Logs: `~/Library/Logs/Claude/mcp*.log` (macOS), `%APPDATA%\Claude\logs` (Windows),
`~/.config/Claude/logs` (Linux). `mcp-server-perspicacite.log` holds the bridge's output.

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

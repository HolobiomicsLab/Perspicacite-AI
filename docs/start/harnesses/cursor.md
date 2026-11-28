# Cursor

Connect [Cursor](https://cursor.com/docs/context/mcp) to the Perspicacité server running on your
machine.

## Before you start

The server must be running: `uv run perspicacite -c config.yml serve`
([Installation](../installation.md)). Check it with:

```bash
curl -s http://127.0.0.1:8000/api/health
```

## Add the server

For all projects, edit `~/.cursor/mcp.json`. For one project, create `.cursor/mcp.json` in it.
Same content in both:

```json
{
  "mcpServers": {
    "perspicacite": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

An entry with `url` is a remote server; Cursor connects over streamable HTTP or SSE, and
Perspicacité serves streamable HTTP. If the file already has other servers, add the
`perspicacite` entry inside the existing `mcpServers` object.

## Check the connection

1. Open **Customize** in the sidebar, find `perspicacite` and check that its toggle is on.
   Disabled servers do not load.
2. In the agent chat, ask:

   > Call the perspicacite `get_usage_guide` tool and summarize what it says.

   A JSON result with `"success": true` means the connection works.

Connection problems are logged in the Output panel (Cmd+Shift+U on macOS), under **MCP Logs**.

## Guidance for the agent

The `get_usage_guide` tool returns the server's own guidance: decision rules, every tool with
its purpose and main parameters, and recommended defaults. Ask the agent to call it at the
start of a research task.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| The server shows an error | The Perspicacité server is not running, or still starting. | Start it, wait for `/api/health` to return `"status":"healthy"`, then toggle the server off and on. |
| Connection refused | Different port. | Use the port the server prints at startup. |
| The server is not listed | JSON syntax error, or the file is in the wrong place. | Check the path and that the file parses as JSON. |
| You set `auth.token` and expect `/mcp` to need it | `auth.token` (or `PERSPICACITE_AUTH_TOKEN`) protects `/api/*` only. | `/mcp` has no authentication today; no `headers` entry is needed. Keep the server on `127.0.0.1`. |

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

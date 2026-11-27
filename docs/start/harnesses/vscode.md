# VS Code

Connect VS Code (GitHub Copilot in agent mode) to the Perspicacité server running on your
machine. Reference:
[MCP configuration in VS Code](https://code.visualstudio.com/docs/agents/reference/mcp-configuration).

## Before you start

The server must be running: `uv run perspicacite -c config.yml serve`
([Installation](../installation.md)). Check it with:

```bash
curl -s http://127.0.0.1:8000/api/health
```

## Add the server

For one workspace, create `.vscode/mcp.json`:

```json
{
  "servers": {
    "perspicacite": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

For all workspaces, add it to your user profile from the command line:

```bash
code --add-mcp '{"name":"perspicacite","type":"http","url":"http://127.0.0.1:8000/mcp"}'
```

`"type": "http"` tries streamable HTTP first and falls back to SSE; Perspicacité serves
streamable HTTP. You can also run **MCP: Add Server** from the Command Palette and choose
**HTTP**.

## Check the connection

1. Run **MCP: List Servers** from the Command Palette, select `perspicacite` and check that it
   is running. **Show Output** opens its log.
2. Open Chat in agent mode and check that the Perspicacité tools are enabled.
3. Ask:

   > Call the perspicacite `get_usage_guide` tool and summarize what it says.

   Expand the tool call in the conversation. A JSON result with `"success": true` means the
   connection works. A plausible answer without a tool call does not.

## Guidance for the agent

The `get_usage_guide` tool returns the server's own guidance: decision rules, every tool with
its purpose and main parameters, and recommended defaults. Ask the agent to call it at the
start of a research task.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| The server shows an error or stops | The Perspicacité server is not running, or still starting. | Start it, wait for `/api/health` to return `"status":"healthy"`, then **MCP: List Servers → Restart Server**. |
| Connection refused | Different port. | Use the port the server prints at startup. |
| Tools are listed but not offered in Chat | The server is not enabled for the session. | Enable its tools in the Chat tool selection. |
| You set `auth.token` and expect `/mcp` to need it | `auth.token` (or `PERSPICACITE_AUTH_TOKEN`) protects `/api/*` only. | `/mcp` has no authentication today; no `headers` entry is needed. Keep the server on `127.0.0.1`. |

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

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

## Or let VS Code start Perspicacité (stdio)

Instead of a running server and a URL, register the stdio bridge from your checkout in
`mcp.json`:

```json
{
  "servers": {
    "perspicacite": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/path/to/Perspicacite-AI", "perspicacite", "mcp"]
    }
  }
}
```

The bridge proxies to the server at `/mcp` and starts it in the background (`perspicacite serve`,
logging to `~/.perspicacite/logs/serve.log`) when it is not running, so all sessions share one
server. The first start loads the models and takes about a minute; later sessions connect in a
few seconds. With no `config.yml` in the checkout, the bridge uses the data home
`~/.perspicacite` and creates it on first use (`perspicacite init`).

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
| `401` from `/mcp` after you set `auth.token` | With a token configured, `/mcp` requires it, like `/api/*`. | Add `"headers": {"Authorization": "Bearer <token>"}` to the server entry, or use the stdio bridge, which sends it itself. |

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

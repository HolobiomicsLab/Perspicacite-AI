# Other MCP clients and plain HTTP

Any MCP client that supports the streamable HTTP transport can use Perspicacité.

## What to give your client

| Setting | Value |
|---|---|
| URL | `http://127.0.0.1:8000/mcp` |
| Transport | streamable HTTP (often labelled `http` or `streamable-http`) |
| Authentication | none |

The server must be running: `uv run perspicacite -c config.yml serve`
([Installation](../installation.md)). If you changed the port, use the one the server prints at
startup.

For a client that only starts stdio servers, run the
[`mcp-remote`](https://github.com/geelen/mcp-remote) bridge as its command, as on the
[Claude Desktop](claude-desktop.md) page:

```text
npx -y mcp-remote http://127.0.0.1:8000/mcp
```

Set tool timeouts to several minutes if your client allows it: `search_literature` can take
close to a minute, and `build_kb_from_search` or a `deep_research` report can take longer.

## Gemini CLI

From the [Gemini CLI MCP documentation](https://geminicli.com/docs/tools/mcp-server/):

```bash
gemini mcp add --transport http perspicacite http://127.0.0.1:8000/mcp
gemini mcp list
```

Or in `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "perspicacite": {
      "httpUrl": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

Inside a session, `/mcp` shows the server and its tools.

## Check the endpoint by hand

An MCP `initialize` request shows whether the endpoint answers, without any client:

```bash
curl -s -X POST http://127.0.0.1:8000/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}'
```

The answer is a server-sent event whose `data:` line holds a JSON-RPC result with
`"serverInfo":{"name":"perspicacite",...}`.

Once connected, have the agent call `get_usage_guide` first. It returns the server's decision
rules and a documented entry for every tool.

## Authentication

`/mcp` has no authentication today. `auth.token` (or `PERSPICACITE_AUTH_TOKEN`) protects the
REST routes under `/api/` only. Keep the server on `127.0.0.1`: with no token the server refuses
to bind another interface, and with a token `/mcp` would still be open to anyone who can reach
the port.

## REST instead of MCP

Clients that do not speak MCP can use the REST API on the same server, for example:

```bash
# List knowledge bases
curl -s http://127.0.0.1:8000/api/kb

# Ask a question (server-sent events)
curl -sN -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What methods are used?", "kb_name": "my-kb", "mode": "basic", "stream": true}'
```

With a token set, add `-H "Authorization: Bearer $PERSPICACITE_AUTH_TOKEN"` to every `/api/`
call except `/api/health`. All endpoints: [REST API](../../reference/rest-api.md).

Next: [Using Perspicacité from an AI agent](../../guides/agents.md).

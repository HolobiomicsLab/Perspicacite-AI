# Other MCP clients and plain HTTP

Any MCP client that supports the streamable HTTP transport can use Perspicacité.

## What to give your client

| Setting | Value |
|---|---|
| URL | `http://127.0.0.1:8000/mcp` |
| Transport | streamable HTTP (often labelled `http` or `streamable-http`) |
| Authentication | none, or `Authorization: Bearer <token>` once `auth.token` is set |

The server must be running: `uv run perspicacite -c config.yml serve`
([Installation](../installation.md)). If you changed the port, use the one the server prints at
startup.

For a client that only starts stdio servers, give it Perspicacité's stdio bridge as the
command. It proxies to `/mcp`, starts the server in the background when it is not running, and
sends the token when one is configured:

```text
uv run --directory /path/to/Perspicacite-AI perspicacite mcp
```

The first start loads the models and takes about a minute; raise the client's server startup
timeout if it has one. `perspicacite mcp --no-start` fails instead of starting a server.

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
With a token configured, add `-H "Authorization: Bearer $PERSPICACITE_AUTH_TOKEN"`; without it
the answer is `401`.

Once connected, have the agent call `get_usage_guide` first. It returns the server's decision
rules and a documented entry for every tool.

## Authentication

With no token, nothing is authenticated, and the server refuses to bind any interface other
than `127.0.0.1`. Once `auth.token` (or `PERSPICACITE_AUTH_TOKEN`) is set, `/mcp` and the REST
routes under `/api/` both require it as `Authorization: Bearer <token>`; `/api/health` stays open
for liveness probes. The stdio bridge (`perspicacite mcp`) reads the token from the same config
and sends it itself.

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

# INSTALL_AGENT: installing Perspicacité for a user

A step-by-step install guide for an AI agent (Claude Code, Codex or another assistant with a
shell) that sets up Perspicacité 2.3.0 on a user's machine. Every step ends with a check and its
expected output. The human-oriented version of the same steps is
[docs/start/installation.md](docs/start/installation.md).

## Rules

- Run every check. Stop at the first mismatch, report it to the user with the exact output, and
  do not improvise a workaround.
- Never print, paste, log or commit a key. The user fills keys into `.env` (or under `keys:` in
  `config.yml`) themselves. `uv run perspicacite -c config.yml keys` reports names and sources,
  never values; use it instead of reading either file.
- Stay in the repository root. The CLI loads `.env` from the current directory at startup.
- Non-interactive shells (agents, `nohup`, systemd, CI) do not read `~/.zshrc`. Keys exported
  there are invisible to the server. Put them in `.env` in the repository root.
- Keep the server on `127.0.0.1`. Without `auth.token` the MCP endpoint is unauthenticated; with one, `/mcp` requires it.

## Step 0: prerequisites

```bash
python3 --version        # 3.12 or later
uv --version             # if missing: brew install uv, or curl -LsSf https://astral.sh/uv/install.sh | sh
git --version
```

## Step 1: clone and install

```bash
git clone https://github.com/HolobiomicsLab/Perspicacite-AI.git
cd Perspicacite-AI
uv sync
```

The first `uv sync` downloads about 2 GB and takes a few minutes. For multi-database search
(Semantic Scholar, OpenAlex, arXiv through SciLEx), use `uv sync --extra scilex` instead. Name
every extra in one command; a later plain `uv sync` removes the others. Extras are listed in
[docs/start/installation.md](docs/start/installation.md#optional-extras).

**Check:**

```bash
uv run perspicacite version
# Perspicacité v2.3.0
```

## Step 2: configuration files

```bash
cp .env.example .env
cp config.example.yml config.yml
```

Ask the user to open `.env` and uncomment two lines, with real values after `=`:

- the key of `llm.default_provider`, which is `anthropic` in `config.example.yml`
  (`ANTHROPIC_API_KEY`). If they use another provider, they change `llm.default_provider` and
  `llm.default_model` in `config.yml` to match;
- `PERSPICACITE_CONTACT_EMAIL`, their real address. Placeholder addresses such as
  `you@example.com` count as unset.

Suggest a third line, `VALENCY_API_KEY`, for literature search. The key is free (100 calls a day,
personal research) and is created in their account at <https://www.valency.io/>. Valency is then
the first database searched by default. Tell them that each query is sent to that company, in the
United States. Without this key, searches use databases that need none.

No placeholder text may remain after `=`: it would be sent to the provider as a key.

The default embedding model (`all-MiniLM-L6-v2`) runs locally and needs no key.

**Check:**

```bash
uv run perspicacite -c config.yml keys
# The line of the default provider (e.g. "anthropic") shows a source other than "unset".
# contact_email shows a source other than "unset".
```

## Step 3: start the server

Start it in the background so the shell stays free, and keep the log:

```bash
mkdir -p logs
nohup uv run perspicacite -c config.yml serve > logs/serve.out 2>&1 &
```

The first start takes about a minute while the embedding model loads.

**Check:**

```bash
curl -s http://127.0.0.1:8000/api/health
# {"status":"healthy","initialized":true,...}
```

`"status":"initializing"` means still loading: wait and retry. No answer after two minutes: read
`logs/serve.out`.

## Step 4: connect the user's harness

Use the page for the user's harness. Each gives the command and a check:

- [Claude Code](docs/start/harnesses/claude-code.md):
  `claude mcp add --transport http --scope user perspicacite http://127.0.0.1:8000/mcp`
- [Codex](docs/start/harnesses/codex.md): `[mcp_servers.perspicacite]` with
  `url = "http://127.0.0.1:8000/mcp"` in `~/.codex/config.toml`
- [VS Code](docs/start/harnesses/vscode.md), [Cursor](docs/start/harnesses/cursor.md),
  [Claude Desktop](docs/start/harnesses/claude-desktop.md),
  [other clients](docs/start/harnesses/other.md)

**Check:** the harness lists the `perspicacite` server as connected, and a call to the
`get_usage_guide` tool returns JSON with `"success": true`. Most harnesses load new MCP servers
only in a new session; tell the user if they need to restart it.

## Step 5: smoke test (optional)

```bash
uv run perspicacite -c config.yml create-kb smoke --description "install smoke test"
uv run perspicacite -c config.yml list-kb
```

**Check:** `smoke` appears in the list. Remove it afterwards only if the user agrees:
`uv run perspicacite -c config.yml delete-kb smoke`.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| `No key for the language model` in the log, or `API key is missing or invalid` in an answer | No key for the default provider in the shell, `.env` or `config.yml`. The search tools work; reports and the web chat fail. | Ask the user to add it to `.env`; rerun `keys` and start the server again. |
| Key in `~/.zshrc` not seen | Non-interactive shell. | Move the key to `.env`. |
| `Address already in use` on 8000 | Another process holds the port. | `lsof -nP -i :8000`; ask before stopping it, or use `serve --port 8001` and that port everywhere. |
| `refusing to serve on ... without an API token` | Non-loopback host in `config.yml`. | Set `server.host` and `mcp.host` back to `127.0.0.1`. |
| `httpx` resolver conflict on `uv sync` | Stale cache. | `uv sync --no-cache`. |
| Empty search results | Quota, missing key or backend down. | Read the `warnings` list in the result; see [docs/reference/search-backends.md](docs/reference/search-backends.md). |

## After install

- Workflow for agents: [docs/guides/agents.md](docs/guides/agents.md)
- First KB and first question: [docs/start/first-knowledge-base.md](docs/start/first-knowledge-base.md),
  [docs/start/first-question.md](docs/start/first-question.md)
- References: [MCP tools](docs/reference/mcp-tools.md), [CLI](docs/reference/cli.md),
  [REST API](docs/reference/rest-api.md), [configuration](docs/reference/configuration.md)

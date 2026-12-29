# Installation

This page installs Perspicacité from source, adds one LLM key, starts the server and checks that
it answers. Allow about ten minutes; the first `uv sync` downloads about 2 GB (PyTorch and the
local embedding model).

A one-line install with `uvx` is planned. Until it exists, install from source as below.

## Prerequisites

- **Python 3.12 or later.** Check with `python3 --version`.
- **[uv](https://docs.astral.sh/uv/)**, the package manager. Install it with
  `brew install uv` (macOS) or `curl -LsSf https://astral.sh/uv/install.sh | sh` (Linux and
  macOS), then check with `uv --version`.
- **git.**
- **One LLM provider key**, for reports and the web chat. `config.example.yml` uses Anthropic
  (`ANTHROPIC_API_KEY`). OpenAI, DeepSeek, Gemini, Mistral, MiniMax, OpenRouter and local Ollama
  also work. The search and passage tools need no key: an agent can search and read with them, and
  write the answer itself.
- **Optional: Node.js 20.9 or later and npm**, only for the Next.js web app (`./dev.sh`).

## 1. Clone and install

```bash
git clone https://github.com/HolobiomicsLab/Perspicacite-AI.git
cd Perspicacite-AI
uv sync
```

`uv sync` creates `.venv/` and installs Perspicacité with its dependencies.

Check:

```bash
uv run perspicacite version
# Perspicacité v2.3.0
```

### Optional extras

Install an extra with `uv sync --extra <name>`. Name every extra you want in the same command:
a later plain `uv sync` removes extras it was not asked for.

| Extra | What it adds |
|---|---|
| `scilex` | More databases, through [SciLEx](https://github.com/Wimmics/SciLEx): Semantic Scholar, arXiv, DBLP, IEEE and Springer. The default databases (Valency, Europe PMC, OpenAlex, PubMed) work without it. |
| `cookies` | Browser-cookie export for [institutional PDF access](../guides/institutional-pdf-access.md). |
| `browser` | General web search, Google Scholar without SerpApi, and a last try of the title-to-DOI lookup. Uses Google Chrome; without it, run `uv run playwright install chromium` afterwards. See [Browser](../reference/search-backends.md#browser). |
| `html-ingest` | Better HTML-to-Markdown conversion when ingesting web pages. |
| `youtube-ingest` | Ingest YouTube captions. |
| `code-parsing` | tree-sitter chunking for code repositories. |
| `docling` | Table extraction from PDFs (slow, off by default). See [PDF extraction](../guides/pdf-extraction.md). |
| `graph` | RDF backend for the claim graph. |
| `docx` | APA `.docx` export of agentic answers. |

For example, multi-database search plus institutional PDF access:

```bash
uv sync --extra scilex --extra cookies
```

## 2. Add your LLM key

```bash
cp .env.example .env
```

Open `.env`. Every line is commented out. Uncomment the line of your provider and put the key
after `=`:

```bash
ANTHROPIC_API_KEY=sk-ant-...
```

Leave no placeholder text such as `your_key_here`: it would be sent to the provider as a key.

To limit what a paid model may cost, set `llm.budget` in `config.yml` ([all its
settings](../reference/configuration.md#llmbudget)). The server then refuses the calls over the
limit and says why. The count covers all requests and starts again with the server:

```yaml
llm:
  budget:
    enabled: true
    max_usd: 5.0
```

Also set a real contact e-mail. Unpaywall, NCBI PubMed, OpenAlex and Crossref use it for their
polite pools, and the standalone PubMed adapter and Unpaywall are skipped without it.
Placeholder addresses such as `you@example.com` count as unset.

```bash
PERSPICACITE_CONTACT_EMAIL=you@example.org   # replace with your own address
```

For literature search, a free [Valency](https://www.valency.io/) key is recommended. One call
covers PubMed, arXiv and the preprint servers, and Valency is then asked first by default:

```bash
VALENCY_API_KEY=...   # create it in your Valency account, under Settings > Access tokens
```

A free account allows 100 calls a day, for personal research. Each query is sent to Valency
Systems, Inc. (United States). Without this key, searches use Europe PMC and OpenAlex, which need
none, and PubMed once the contact address above is set.

Where keys can live, in order of precedence:

1. variables exported in the shell that starts the server;
2. `.env` in the directory you start the server from (the CLI loads it at startup);
3. `keys.<name>` in `config.yml`.

Pick one place per key. Never commit `.env` or `config.yml`; both are git-ignored. The full list
of keys, their environment variables and what each one unlocks is in
[Search backends](../reference/search-backends.md#keys).

## 3. Create the configuration file

```bash
cp config.example.yml config.yml
```

The defaults work as they are. The two settings you are most likely to change:

```yaml
llm:
  default_provider: "anthropic"      # must match the key you added in .env
  default_model: "claude-sonnet-4-5"

knowledge_base:
  embedding_model: "all-MiniLM-L6-v2"   # local, no key needed
```

If you use another provider, change `llm.default_provider` (and `default_model`) to match. When
the key of `llm.default_provider` is missing, the server starts and its log says so: the search
tools work, and what asks the model fails with the name of the key.

The default embedding model runs locally with sentence-transformers. Hosted embedders such as
`text-embedding-3-small` need `OPENAI_API_KEY` in addition to your chat-provider key. A KB keeps
the embedding model it was built with, for searches and for the papers you add later: another
choice here only applies to new KBs. See
[Embeddings and reranking](../concepts/embeddings-and-reranking.md).

Every configuration key is listed in [Configuration](../reference/configuration.md).

## 4. Start the server

```bash
uv run perspicacite -c config.yml serve
```

A clean start prints:

```text
🚀 Starting Perspicacité v2.3.0
   Server: http://127.0.0.1:8000
   MCP: http://127.0.0.1:8000
```

The first start takes about a minute while the embedding model loads. Leave this terminal open.

The server provides:

- the REST API at `http://127.0.0.1:8000/api`;
- the MCP endpoint at `http://127.0.0.1:8000/mcp` (streamable HTTP);
- a simple built-in chat page at `http://127.0.0.1:8000/`.

## 5. Check it

In a second terminal, from the same directory:

```bash
curl -s http://127.0.0.1:8000/api/health
# {"status":"healthy","initialized":true,...}
```

`"status":"initializing"` means the server is still loading; wait and retry.

Then list the credentials the server sees. This prints names and sources, never values:

```bash
uv run perspicacite -c config.yml keys
```

The line of your provider (for example `anthropic`) must show a source other than `unset`.

## 6. Optional: the web app

The full web app (streaming chat, KB management, database picker) is a Next.js application.
Stop the server with Ctrl+C, then start the backend and the web app together:

```bash
./dev.sh
```

Open `http://localhost:3000`. The first run installs the npm packages. One Ctrl+C stops both
processes. To run them separately:

```bash
uv run perspicacite -c config.yml serve      # terminal 1, backend on :8000
cd frontend && npm install && npm run dev    # terminal 2, web app on :3000
```

## 7. Optional: start the server at login

Instead of keeping a terminal open, install the server as a login service: a launchd user agent
on macOS, a systemd user unit on Linux. It needs no administrator rights.

```bash
uv run perspicacite -c config.yml service install --dry-run   # print the service file only
uv run perspicacite -c config.yml service install
uv run perspicacite service status
```

- The service runs `perspicacite serve` with the same config and in the same folder, writes its
  log to `~/.perspicacite/logs/serve.log`, and restarts the server after a crash (not after a
  clean stop). Keys come from `.env` next to the config, since a login service does not read
  your shell profile.
- `install` refuses while another server answers on the configured port: stop the one in your
  terminal first.
- It also refuses an interpreter from uv's cache (`uvx`), which uv may delete. Use a checkout's
  venv, as above, or a tool install.
- `perspicacite service uninstall` stops and removes it.

With the service running, the [stdio bridge](harnesses/other.md) finds it and connects at once.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No key for the language model` in the log, or `API key is missing or invalid` in an answer | No key for `llm.default_provider` in the shell, `.env` or `config.yml`. | Add the key, or change `llm.default_provider`, and start again. Run `uv run perspicacite -c config.yml keys` to see each source. |
| The key is in `~/.zshrc` but the server does not see it | Non-interactive shells (agents, `nohup`, systemd, CI) do not read `~/.zshrc`. | Put the key in `.env` in the repository root. |
| `/api/health` does not answer for a minute | First start loads the embedding model. | Wait. Logs are in `logs/web_app_*.log`. |
| `Address already in use` on port 8000 | Another process holds the port. | `lsof -nP -i :8000` to find it, or start with `--port 8001` and use that port everywhere. |
| `refusing to serve on '0.0.0.0' without an API token` | A non-loopback `server.host` or `mcp.host` with no token. | Keep `127.0.0.1`, or set `PERSPICACITE_AUTH_TOKEN`. The token protects `/api/*` and `/mcp`. |
| `pdf_cookies_missing` warning | No institutional cookies. | Harmless. See [institutional PDF access](../guides/institutional-pdf-access.md) if you need paywalled PDFs. |
| Nothing comes from Semantic Scholar or arXiv | They need the `scilex` extra and are searched only when named. | `uv sync --extra scilex`; the `warnings` of a search give the reason for each database left out; see [Search backends](../reference/search-backends.md). |

## Next

- [First knowledge base](first-knowledge-base.md)
- [Connect an AI harness](index.md#connect-an-ai-harness)

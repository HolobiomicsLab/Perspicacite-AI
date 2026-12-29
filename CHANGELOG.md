# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- `keys.browser_endpoint` names a browser that already runs, such as blood-browser in a container,
  to use instead of Google Chrome. See [Browser](docs/reference/search-backends.md#browser).
- `pdf_download.browser_pages_per_day` lets Perspicacité read an article on the page of its
  publisher, in Google Chrome with your cookies, when no other route gave the full text. It is off
  by default. See [Publishers that refuse
  programs](docs/guides/institutional-pdf-access.md#publishers-that-refuse-programs).

### Changed

- `import-browser-cookies` also exports the cookies of the domain above a site (`.acs.org` for
  `--domain pubs.acs.org`) and notes which browser they come from.
- The general web search, Google Scholar without SerpApi and the browser tier of the title → DOI
  lookup use the Google Chrome of the computer. Playwright's Chromium is needed only without it.

### Fixed

- The general web search said that there were no results when DuckDuckGo had refused it. It is now
  an error. DuckDuckGo refused the light Chromium that was used until now; it answers Google Chrome
  and the full Chromium that replaces it.
- Wiley refused the request for a PDF with your cookies, because it named an old version of Chrome.
  It now names the browser of the cookies. Export them again to benefit from it.
- A refusal of Google Scholar without a CAPTCHA, such as HTTP 403, was given as an empty answer. It
  is now a warning.
- The `perspicacite-mcp` skill told agents to leave the words of the question out (`use_hybrid=False`)
  in the knowledge bases made with a large embedding model. Since 2.3.0 this loses what the search by
  words brings: the right paper first for 71 % of 216 questions instead of 91 %. The skill now says to
  keep them.

## [2.3.0] - 2026-12-27

A search in a knowledge base finds the right paper more often, because it also uses the words of the
question. PDFs give a cleaner text and their figures. Imports say what they leave out, commands work
on the configuration that you give, and several settings that had no effect now have one, the
spending limit included.

### After the update

- Create a knowledge base again when it was made with a local embedding model, such as the default
  `all-MiniLM-L6-v2`: about a fifth of each chunk was read. The same holds to benefit from the new
  text of PDFs and from the marks of Markdown tables. The search by words needs nothing.
- A limit set in `llm.budget` now applies, and `contextual_retrieval_tier: summary` or `chunk` now
  calls a language model for each addition. Check both in your `config.yml`.
- The scores of passages change scale, and screening by words drops papers at its default threshold.
  Adjust a threshold that you had chosen.
- The first search in a knowledge base after each start is slower, because its words are read then:
  about 0.4 s for 1,000 chunks, more when they are long. The next searches are not.

### Added

- `create-kb` and `add-to-kb` take `--resolve-missing-dois`. BibTeX entries without a DOI, as Google
  Scholar writes them, get the one of their title, author and year. The command shows each one.

### Changed

- The text of PDFs is read with PDFium, in 0.1 s instead of 2.8 s for a typical paper. The server
  answers other requests in the meantime. Papers already in a knowledge base keep their text: create
  it again to read them anew.
- The figures of a PDF are cut out of its pages whole, with their axes, panels and legend. PyMuPDF,
  which was never installed, is no longer needed. In the web page, the simple and advanced modes
  show under the answer the figures that the passages read mention.
- A search in a knowledge base finds the papers that hold the words of the question, and no longer
  only those that the vectors bring. On 216 questions about 525 metabolomics papers, with
  `text-embedding-3-large`, the right paper comes first for 91 % of them, instead of 79 % in the
  advanced mode and `search_fused_passages`, and of 71 % in the basic mode and the other search
  tools. The scores of the passages change scale: they are the mean of the similarity and of the
  share of the question's words held. `use_hybrid: false` leaves the words out.
- A search in several databases merges their lists by adding ranks. The lists were put end to end,
  so the first database filled the answer: with twenty results asked, all came from PubMed, and
  what Valency and OpenAlex had found was cut off. On twelve topics, 12.3 of the first 20 papers
  are now about the topic, against 9.2.
- Europe PMC is searched in titles and abstracts first, and in the full text when they give too
  few papers. On the same topics, 8 of its first 20 papers are about the topic, against 3.
- A search without named databases always asks the documented defaults, asks DBLP for computer
  science only, and no longer waits for CORE, which is still searched when named.
- The pieces of a paper that a report or `search_fused_passages` reads are ranked by their words
  and by their own vectors. The second order was the rank of the 1,000-word passage they come from.
  On papers never used before, the text read now holds more of the evidence. With the default
  local model, 136 questions of peer reviewers (PeerQA) go from 47 to 66 % at 8,000 characters
  per paper, and from 65 to 77 % at 12,000. With `text-embedding-3-large`, 173 questions on
  metabolomics papers go from 80 to 92 %, and from 93 to 97 %.
- The first reading of a long paper computes the vectors of its pieces, up to about a hundred.
  For five papers it takes 1 second with the local model and about 3 with a remote one. They are
  kept in the embedding cache. No knowledge base has to be built again.
- The server starts without the key of a language model, and its log says which key is missing. The
  search and passage tools work. Reports, the web chat and `query` answer at once with the name of
  the key, which `get_server_info` gives in `llm.missing_key`. Nothing is refused when an agent
  command, the free models of OpenRouter or the model of the MCP client can answer.
  `PERSPICACITE_ALLOW_MISSING_LLM_KEYS`, which skipped the refusal to start, is no longer read.

### Fixed

#### Searches

- The basic mode and `rag_modes.basic.use_hybrid: true` use the words of the question, as the
  documentation said. Only a request with explicit weights did, to reorder papers already chosen.
- Words next to a sign, such as "(FBMN)" or "networking?", are recognised in the searches by words.
- `list_knowledge_bases` no longer advises agents to leave the words out with large embedding models.
- OpenAlex is searched on a plain install. It needed the `scilex` extra, against what the
  documentation says, so most searches relied on Europe PMC alone.
- A named database that cannot be searched comes back with its reason: a key, a contact address, a
  setting or the `scilex` extra. `suggest_databases` no longer recommends such a database, and
  the web page says why it is greyed.
- The web page offered CORE, IEEE and Springer, which the search did not know. DBLP works from the
  page with the `scilex` extra.
- `article_type` had no effect in `search_literature`, `build_kb_from_search` and
  `search-to-kb`. OpenAlex, PubMed and Europe PMC are now asked for this type only (`review`,
  `article`, `conference` or `preprint`), and what the other databases return is sorted. Another
  word is refused.
- A search for more than 25 papers asks each database for that many. It asked for 25.
- The failure of Europe PMC, CORE, INSPIRE, ADS, DBLP or Google Scholar is in
  `errors_by_database` or `warnings`. It passed for a search without result.
- `search_literature` keeps the abstracts and DOIs that Crossref gave within its ten seconds. When
  the time ran out, it dropped them all.
- The PubMed Central id that OpenAlex gives is read again. OpenAlex now writes it as an address, and
  Europe PMC was asked for `PMChttps://www.ncbi.nlm.nih.gov/...`, which it does not know. The papers
  that only Europe PMC gives in full came with their abstract, or from a PDF.
- Screening by words (`bm25`, the default of `screen_papers`) drops papers. Each word of the topic
  gave the same floor to every paper, so one that shared no word with it passed the threshold. On
  846 papers found for 12 topics, the default threshold of 0.3 kept all of them, the 155 off the
  topic included. It now keeps 98 % of the 324 papers on the topic and drops a third of the 155.
  For one query, the order of the papers is the same and their scores are lower.
  `search_literature`, `build_kb_from_search` and `expand_kb_via_citations` use the same score when
  asked to screen.

#### Knowledge bases

- Papers, files and web pages added to a knowledge base get the vectors of the embedding model it
  was indexed with. They got those of the server's current model. When the sizes differed the
  addition failed; when they were equal, as for `all-MiniLM-L6-v2` and `all-MiniLM-L12-v2`, the two
  kinds were mixed without a word and searches ranked by chance. The three ways that refused
  the addition (from a search, from GitHub and from an ASB run) now accept it.
- When this model does not answer, nothing is added and the error names it. The commands
  that read a BibTeX file no longer go on with a local model whose vectors do not match.
- The local embedding models read each chunk whole. They read its first 256 tokens only, about a
  fifth of it, so what a paper says further on did not help to find it. A knowledge base made with
  such a model must be created again to benefit.
- With a local model, a text without words no longer shifts the vectors of the texts that follow.
- `knowledge_base.embedding_timeout_s` holds for each batch of a local model, so a long document is
  no longer refused.
- The embedding cache (`knowledge_base.embedding_cache_enabled`, on by default) had no effect: the
  server never opened it. It now keeps the vectors that it computes in `data/embedding_cache.db`,
  about 0.1 MB per paper with the default local model. A cache that cannot be opened or written is
  left out, with a warning in the log.
- A file added again after a change replaces its former text. The knowledge base kept the old text,
  while the tool reported the addition. This also holds for the files of a code repository, and for
  a paper given again with its `full_text`.
- What is already in a knowledge base is not embedded a second time. `add-to-kb` and
  `add_papers_to_kb` skip the papers whose text is there, as the other imports do.
- The numbers of papers and chunks of a knowledge base are counted in it. Each addition added to the
  former numbers, so papers or files added twice counted twice, files did not count as papers, and
  skills were not counted at all. The next addition corrects the numbers of an existing one.
- A paper is found by its DOI with or without `doi:`. Those of BibTeX files had it in their id, so
  importing the same DOI another way stored the paper twice. New ones have the DOI alone.
- A knowledge base of more than 32,766 chunks can be read. It showed no paper, could not be
  exported, and its papers could not be found by title, without an error.
- `chunk_size`, `chunk_overlap` and `chunking_method` serve whatever way a paper comes in. Only the
  BibTeX command and two MCP tools used them. The others, by DOI, from a search, from Zotero and from
  the web page, cut every paper in chunks of 1,000 words.
- `contextual_retrieval_tier` had no effect, although the documentation describes it: nothing gave
  this setting to the code that reads it. It now serves the papers added from then on. If you have
  set `summary` or `chunk`, additions now call a language model.
- The words that two chunks of a paper share are removed for any `chunk_overlap`. With the default
  settings, one paper in four was read with up to 199 of its last words twice.
- The chunks of local files and of code are embedded with their title and their section, as those of
  papers and as the documentation says.
- A table written in Markdown is stored with a mark after each row, as those of XML articles. The
  line breaks are lost in a knowledge base, so a part of a long table was read without its caption
  and its column headings. This serves the papers and files added from then on.

#### BibTeX, DOIs and exports

- Titles, authors, journals and abstracts of a BibTeX file are kept as plain text: `Louis-Félix`, not
  `Louis-F{\'e}lix`. Searches, answers and citations showed the LaTeX. The name of an organisation
  stays whole, and `and others` is no longer an author.
- A paper of a BibTeX file whose text is closed is added with the abstract that was found, as the
  documentation says. The command and the web page dropped it without a word.
- `create-kb`, `add-to-kb`, the web page and the REST API name the entries that are not added, with
  the reason. The commands counted them as papers, and an entry with a missing comma or brace
  disappeared.
- Every type of BibTeX entry is read, `@online` and `@software` included. An abbreviation that no
  `@string` defines no longer stops the import. DOIs written `http://dx.doi.org/…` or with `\_` are
  understood, and an entry with an arXiv number and no DOI gets the DOI of its preprint.
- The journal of a paper is kept in the knowledge base. Exports, citations and the statistics page
  had none. Papers already there get it when they are added again.
- On the web page, the card of a knowledge base shows its new numbers after an import.
- The DOI of a reference is looked up from its title at the pace that Crossref asks for. One search
  in three was refused, and the reference stayed without a DOI.
- A DOI found from a title is that of the same work. The rule was loose enough to accept another
  paper with an author of the same name, or the response of the authors to the reviewers. Well-known
  papers were missed, because the supporting files of others filled the first answers.
- The RIS and CSL exports list every author. They wrote the whole list as one name. In BibTeX, `&`,
  `_`, `#` and `$` are escaped, and two papers of the same author and year get different keys.
- An author whose name came as `Lopez, R.` is one author. Such names were joined with commas, and
  exports made two authors of each. New papers hold `R. Lopez`; older ones are read correctly.
- `export-kb --with-supplementary` copies the files. It looked for them in a folder that never exists.

#### PDFs, figures and capsules

- The text of PDFs is closer to what the pages show. Words cut at the end of a line are joined,
  names such as PubChem stay whole, accented letters are kept and line numbers are left out. A sign
  that cannot be read shows as `�`.
- A PDF whose fonts do not say which characters they draw no longer gives a paper made of random
  letters. The abstract is used instead.
- A web page that a publisher served in place of a PDF no longer stays in the cache as the PDF of
  the paper, and a damaged PDF no longer hides the abstract.
- A passage is linked to the figure it mentions when it names a panel ("Fig. 2a"), several figures
  ("Figs. 3 and 4"), a supplementary figure or a scheme. "Supplementary Fig. 2" was linked to
  Figure 2 of the paper.
- The addresses of the figures of a capsule (`/api/capsule/…/figures` and `/figure/…`) work. The
  server answered with an error 500.
- `build_capsule` and `build-capsules` work for a paper whose PDF was downloaded. They stopped on an
  error of the store as soon as the text had two paragraphs. They no longer add the text a second
  time: the chunks of the knowledge base that mention a figure or a cited resource are marked.
- The capsules built at each import hold the text, the cited repositories and datasets, and the
  figures of the PDF. They were empty, because neither the text nor the PDF was given to them.
  `build-capsules` completes the empty ones.
- A capsule of several sections can be added with `ingest-local`. It failed for the same reason.
- `multimodal.vision_allowlist` is obeyed. The list was fixed in the code.

#### Language models and costs

- `llm.budget` limits what the language models use. The setting was documented and nothing read it:
  whoever had set a limit in tokens or in dollars had none. All the requests of a server now share
  one count, streamed answers included. The answer that goes over a limit is given, since it is
  paid, and the next calls are refused with the reason. Prices come from `llm.pricing_overrides`,
  from the software, then from LiteLLM. With a limit in dollars, a model without a known price is
  refused before it is called. `get_server_info` tells what was used.
- Some models think before they answer, such as Mistral 5 and GPT-5, and their thoughts count in
  the limit of the answer. The short calls of the server, for a query, a score or a list, could
  come back empty: 800 tokens of thoughts and no word. A call cut before its first word is now
  sent again with 4,096 more tokens, and the next calls to that model have this room at once. Where
  the provider refuses more, the model is asked to think less. A model that does not think is
  called as before.
- A key that DeepSeek or OpenAI refuses is reported as missing or invalid. The message said that the
  quota was exhausted and advised to wait.

#### Answers

- A question that names a knowledge base that does not exist is an error, in every mode. The answer
  came from a search of the literature, and nothing said so.
- A literature survey of the papers of a knowledge base finds them. When a search brings nothing new,
  the survey takes the papers of the base. It looked for their text under a wrong name, found none,
  and answered that there was no paper.
- Two questions asked at the same time in the agentic mode no longer share their papers. The second
  one emptied the list of the first, whose answer then cited the papers of the other.
- The agentic mode reads in each paper what answers the question, as the basic and advanced modes do.
  It read the first 14,000 characters of a paper, and answered that the evidence was missing when it
  stood further.
- The agentic mode reads first the papers that it judged closest to the question. It read closely the
  first eight in the order they were found, among twenty or more.
- The agentic mode reads every paper that its search in a knowledge base returns. It scored them
  again against each other and dropped those under the middle, often half of them.
- The sources of the agentic mode say in `kb_name` which knowledge base they come from.
- The agentic mode did not work through `generate_report` nor through the engine: it gave a bare
  text to a client that takes messages. Only the web page wrapped the client, and there the
  weights of the hybrid search failed the other way round. The mode now also uses the model that
  the request names.

#### Web page and REST API

- Several settings of the web page had no effect. The slider for recent papers was dropped before
  the search. In the agentic mode, a choice of several knowledge bases searched none of them, and a
  base indexed with another embedding model than the server's gave nothing. The agentic mode now
  also follows `recency_weight` when it searches a knowledge base, in `generate_report` too.
- The `context` of a question, given by the client or drawn from the answer before it, reaches the
  literature search of the `basic` mode when the answer is streamed. It was lost on the way.
- `POST /api/chat` with `stream: false` treats the `basic` mode as the others. A failure is an HTTP
  502 with its reason, where it gave an empty answer with status 200. The exchange is kept in the
  conversation. `auto_translate` and `pre_screen` apply, as documented.
- The page shows the tokens that the model counted for the whole answer. It showed a guess made
  from the visible text, without the passages sent to the model: 9 where 8,754 were read.
  The guess is now marked "≈", and stays when the provider does not tell. `POST /api/chat` gives
  the same numbers in `usage`, or null.
- The web chat refuses an unknown `mode` and lists the modes. It ran `basic` under the unknown name.
- The automatic choice of knowledge bases (`kb_name: "auto"` in the web chat) searches the best
  match when none was indexed with the model of the server. It asked to restart the server.
- Every page that follows an import gets all its steps, from the first one. Two tabs open on the same
  import shared them. A page could also wait for ever, when the import ended as the page arrived, or
  when the server had stopped in the middle.

#### MCP tools

- `generate_report` refuses an unknown `mode` and lists the modes. It ran `advanced` and gave back
  the unknown name.
- Every MCP tool answers with `success`, as the guide for agents says. Fourteen tools, for local
  files, URLs, capsules and Zotero, left it out.
- Files and web pages sent to a knowledge base that does not exist are an error, and so is an
  ingestion that fails. `ingest_local_documents` and `ingest_urls_to_kb` answered `success` with
  no chunk added, and `build_capsules_for_kb` with no capsule built.
- When one of these tools stops on an exception, the agent reads its reason, with the keys masked.
  It read only "Error calling tool".
- `extract_parameters_from_passages`, `extract_failure_modes_from_passages` and
  `extract_claims_from_passages` gave an empty list and `success` when the answer of the model
  could not be read. They now say it. The first two read three passages per call instead of
  eight, four calls at a time. They keep what is read within 80 s, and report the rest in
  `warnings`; the limit used to end the call without a result. All three keep what precedes a cut
  in the answer.
- `extract_claims_from_passages` gives its claims when `indicium`, the package that checks them,
  is missing, with a warning. It crashed as soon as it found one.
- One malformed claim in the answer of a model no longer loses the others, or stops
  `extract_claims_from_passages`.
- `general_web_search` says that it needs the `browser` extra, or that DuckDuckGo refused. It gave
  an empty list with `success`.
- `screen_papers` takes titles, DOIs and records in the same list, as its description says.
- `search_by_passage` and `get_relevant_passages` name the knowledge base when it is the only one;
  the `chunk_id` began with `None:`.
- A web page that refuses the browser name, as Wikipedia does, is asked again as `Perspicacite`.
- `perspicacite://info` and `get_usage_guide` list the 59 tools of the server and not 55. They left
  out `general_web_search`, `ingest_url`, `ingest_urls_to_kb` and `zotero_get_attachment_bytes`.
- Without `pyoxigraph`, the claim graph tools say that it is missing. They stopped on an unexplained
  error.
- Without `indicium`, the messages say how to install it. They called it a private package, and it is
  on PyPI since November 2026.

#### Commands

- The commands work on the configuration given with `-c`. Only `serve`, `ingest-local` and the
  BibTeX commands did. The others read the `config.yml` of the current folder or of the data home:
  `perspicacite -c other.yml delete-kb x` deleted the knowledge base `x` of another store.
- `query` asks the model of the configuration. It asked Anthropic unless told otherwise, with the
  model name of the configured provider, and stopped on an error.
- Only `query` needs the key of a language model. `list-kb`, `delete-kb`, `export-kb`,
  `ingest-local` and the others refused to start without one, and first loaded a reranking model of
  90 MB that they do not use.
- `ingest-local` ends with an error when the knowledge base does not exist or a file cannot be
  read. `build-capsule` and `fetch-resources` find a paper whether its id starts with `doi:` or not.
- A command no longer makes a `logs` folder with a new file where it is run, and a server writes
  each line of its log once on the screen. The log of the start no longer comes before the result
  of the short commands: `-v` shows it.
- `perspicacite init` says which key the reports and the web chat need, and writes the provider and
  model in `config.yml`. When the server does not start, `perspicacite mcp` gives the error itself
  instead of "Application startup failed".

### Removed

- `screen-papers --method llm`, which always ended with an error. The MCP tool `screen_papers`
  offers it.

## [2.2.0] - 2026-12-26

The question modes and the passage tools read what answers the question, wherever it stands in a
paper, tables included. They say when a text is incomplete and when a paper was retracted. An agent
can write the answer itself from the same passages as the server, and deep research now runs in
that agent.

### Added

- What a text lacks is said in the text and in the answers. A table given only as a picture, or an
  article read for less than 90 %, leaves a note; `get_paper_content` lists them in `text_gaps`,
  and the tools that add papers to a knowledge base in `incomplete_texts`.
- MCP tool `verify_quotes`: checks up to 100 quoted sentences against the papers they come from,
  without an LLM. It answers `exact`, `altered` with the authors' words and the difference,
  `not_found` or `not_checked`. It checks the wording, not that the quote supports a statement.
- `get_paper_content` reads part of a paper: `outline_only=True` gives the section titles and their
  lengths, `sections=["Results"]` gives only these sections.
- `search.default_databases` sets the databases of a search that names none, and
  `GET /api/databases` tells the web page which ones to preselect and which ones lack a key.
- `ingest_github_repo(background=True)` returns a job id at once, and the new MCP tool
  `get_job_status` follows it, so an MCP client can ingest a repository that outlasts its
  timeout (#44). Without the option the tool answers as before.
- `GET /api/kb/{name}/stats` has a `scan_error` field: null when the collection was read, the
  error text when it was not (#43).
- `get_paper_content` can read a DOI's full-text chunks from a named knowledge base before
  falling back to the network; ordered `kb_names` return the first full-text copy.
- MCP tool `search_fused_passages`: the passage selection of the `advanced` mode for a question
  and the caller's own rephrasings, and with `paper_context_chars` the per-paper text the mode
  answers from. No LLM call on the server; for an agent that writes the synthesis itself.
- `perspicacite mcp`: MCP over stdio for harnesses that start a command. It proxies to the local
  server's `/mcp` and starts `perspicacite serve` in the background when none is running, so
  every harness session shares one server and one set of knowledge bases. A lock in the data
  home lets concurrent sessions start only one server. `--no-start` fails instead.
- Data home: an install without a checkout keeps its `config.yml`, `.env`, knowledge bases and
  logs in `$PERSPICACITE_HOME` or `~/.perspicacite`. The config search reads it after the working
  directory. When the config comes from there, every command runs inside the data home. Paths
  typed on the command line keep meaning what they meant where they were typed.
- `perspicacite init` writes a commented data-home config: loopback bind, and local embeddings
  with `all-MiniLM-L6-v2`, which need no API key. Existing configs and knowledge bases keep
  their embedding model.
- `perspicacite service install | uninstall | status`: start the server at login, as a launchd
  user agent (macOS) or a systemd user unit (Linux), with the same config and folder as `serve`,
  and a restart after a crash. `install --dry-run` prints the file. `install` refuses while
  another server holds the port, and refuses an interpreter from uv's cache.
- `perspicacite-mcp` skill: what a failed server LLM looks like in tool results, which tools work
  without it, and how an agent reproduces each report mode from the search tools
  (`references/harness-side-modes.md`).
- MCP tool `get_server_info`: version, data home, config file, embedding model, KB count, and
  set credentials by name and source, never their values.
- `get_server_info` reports the configured LLM provider and model, plus the time, outcome and
  error class of the most recent completion call without exposing its message or credentials.

### Changed

- The `basic` and `advanced` modes show the model the passages that answer the question. They chose a
  paper for its best passage, then read only the first 4,000 or 12,000 characters of it. They now
  read its record, its abstract, and the pieces of about 150 words closest to the question, cut at
  the ends of sentences in up to 20 passages of the paper, within 8,000 and 12,000 characters. A
  table is cut between two rows, and a part of it is read with its caption, its headings, its units
  and the name of its group. `search_fused_passages` with `paper_context_chars` returns the same
  text. Existing indexes are kept.
  - On 150 precise questions, reading the best passages instead of the start of the paper took
    `basic` from 10 to 39 % of right answers, and `advanced` from 37 to 63 %. This was measured
    before the passages were cut into pieces.
  - On the 1,451 questions of the QASPER test set, the right paper being given, with Mistral Flash
    and the default local index, the answer score is 59.9. It is 48.4 with the beginning of the
    paper at the same length, 55.0 with whole passages, 61.0 with a plain search over an index of
    short pieces, and 62.7 with the whole paper.
  - On 36 questions about metabolomics methods, graded by a language model, `basic` gives 28
    complete answers and `advanced` 33. With whole passages, they gave 18 and 29. One right answer
    of `advanced` became wrong: a caption was read without the sentence that gives the result.
- The `contradiction` mode reads up to two whole passages of each paper. It read the first 600
  characters of one passage, about a tenth of it. On the 188 judged claims of the SciFact
  development set, 80 % of the verdicts are right instead of 65 %, with Mistral Flash.
- `get_relevant_passages` and `search_by_passage` return three passages of each paper instead of
  one, then more when that does not make `k`: a knowledge base of one paper gives `k` passages, not
  one. `max_per_paper` sets a strict limit. The passage that holds only
  a paper's title and authors gives way to its text, and each passage of `get_relevant_passages`
  names its paper in `title`. `search_knowledge_base` still returns each paper once, and now says so.
- Valency is the first default database when its key is set, on the web page, in every mode, in the
  knowledge base builder and in the MCP tools. Without a key, Europe PMC takes its place. OpenAlex
  and PubMed stay; Semantic Scholar and Google Scholar are searched only when named. Each query is
  then sent to Valency Systems, Inc. (United States); `"-valency"` in `search.enabled_providers`
  turns it off.
- A database that answers HTTP 429 is not asked again for five minutes. The answer names it in a
  `source_paused` warning. Before, each search waited 30 to 40 s for it again.
- `get_paper_content` no longer returns the text twice: the answer has `full_text` and an `outline`.
  It also gives the title, authors, year and journal when they are known.
  `include_sections` is now off by default; `include_sections=True` returns the former `sections`
  dictionary as well.
- arXiv papers found by Valency carry the DOI that arXiv registers, so that they can be merged with
  the same paper from another database, opened, and added to a knowledge base.
- Tables are read whole and in place, from PMC, Europe PMC, bioRxiv and Elsevier. "12" and "34" in
  two cells no longer read "1234", each value stays under its heading when cells span, a row ends
  with "||" so that rows stay apart in the passages of a knowledge base, and the tables, captions
  and appendices that the XML keeps outside the body are read too. Sections include their tables,
  and two sections with the same title no longer replace each other.
- The PMC cache keeps the article's XML (`data/papers/PMC….xml.gz`), not the text read from it, so
  a correction of the reader reaches the articles already downloaded. The `PMC….txt` files of
  earlier versions are no longer read, and are not deleted. A knowledge base keeps its former text
  until the article is added to it again.
- A formula of an arXiv HTML page is read once, as LaTeX, instead of twice.
- `suggest_databases` recommends only databases that this server can search. It no longer names
  `crossref`, which no search provider answers.
- A PMC record that holds only the abstract is no longer taken for the full text. PMC archives
  only the abstract of many bioRxiv and medRxiv preprints. The next sources are now tried, then the
  paper is labelled as abstract only. Plain-text records kept in `data/papers` by an earlier
  version are checked again. Knowledge bases already built are not changed.
- bioRxiv and medRxiv preprints with the newer DOI prefix `10.64898` are recognised.
- Citation links are checked against the retrieved sources in the basic, advanced, contradiction
  and deep research modes. A wrong author or year is corrected, and a DOI that was not retrieved
  loses its link and says so. A literature survey now lists its numbered papers in order.
- Each source shows the text available (full text or abstract) and whether it is a preprint.
- Sources retracted or under an expression of concern are flagged at import and in the answer,
  never removed. The public Retraction Watch list is downloaded on first start (about 70 MB);
  `retraction_watch.enabled: false` turns this off.
- Published peer review files are no longer appended to the text of an article.
- Deep research runs in the caller's agent. The server mode `deep_research` (alias `profound`) is
  off by default and leaves the web menu; `rag_modes.deep_research_enabled: true` turns it on
  again, for example to reproduce earlier results. The recipe is in the `perspicacite-mcp` skill
  (`references/deep-research.md`), in the new MCP prompt `deep_research`, and in the answer of
  `generate_report(mode="deep_research")`. The web app gives the request to paste into the agent.
- The search tools of the MCP server (`search_knowledge_base`, `search_by_passage`,
  `get_relevant_passages`, `search_fused_passages`, `search_literature`, `web_search`,
  `get_paper_content`) add a `retraction` field to a source that was retracted or is under an
  expression of concern, so that an agent that writes the answer itself sees it. The usage guide
  and the skill say what a notice means, and that its absence proves nothing.
- The MCP prompts reach the client again: FastMCP 3 refused their format. `literature_review` no
  longer names an argument that `generate_report` does not have.
- `generate_report` applies `max_total_seconds` to every mode; `basic` and `advanced` now
  default to a 180-second whole-report budget. Their final-answer cap is the shared
  `rag_modes.final_answer_max_tokens` setting, raised from 2,000 to 4,000 tokens by default.
- `list_knowledge_bases` filters and pages in the registry; a call without arguments now returns
  the first 100 knowledge bases and `has_more` instead of downloading every entry.
- `GET /api/paper` is a metadata lookup: OpenAlex and Unpaywall, Crossref for the fields they
  leave empty, Europe PMC for a missing abstract. It no longer calls a publisher API, a landing
  page or the alternative endpoint, and answers in about a second, or at once from the discovery
  cache. `content_type` is `abstract` or `none`; `GET /api/paper/markdown/{doi}` answers whether
  full text can be had. `refresh=true` retries a lookup that found nothing.
- `GET /api/paper/markdown/{doi}` caches a rendering only when it carries full text. An
  abstract-only page is served but not kept, so full text is tried again later.

### Fixed

- `verify_quotes` accepts the square brackets of the authors, as in `[M+H]+`, `[13C]glucose` or
  `95% CI [3.3, 6.5]`. It took them for words added by the writer and called the quote altered. A
  bracket that holds a number or a charge must now be in the paper. A `+` or a minus sign lost or
  added before a number is shown, as in `80 °C` for `−80 °C`.
- An installed package holds its web page. The server of a package built with `uv build` stopped when it
  started, because the folders `static/` and `templates/` stayed in the repository.
- The help of `perspicacite mcp` gives a command that works from a checkout. It named a package that is
  not published yet.
- The web page offers deep research only when the server runs it, and a saved preference for it falls
  back to `advanced`. `GET /api/health` says so in `deep_research`.
- A question that names a paper, by its title in quotes or its DOI, no longer stops `basic` and
  `advanced` with an error when the search did not return that paper. The paper is looked up in the
  knowledge bases that are searched.
- With several knowledge bases, `basic` reads a paper in the one that holds most of its text. It
  could read the abstract kept in one and miss the full text kept in another.
- A formula such as `KL ( p || q )` or `[ a || b ]` is no longer read as the rows of a table. Less of
  the paper was read around it.
- `get_relevant_passages(paper_doi=...)` searches that paper only. The argument was accepted and
  ignored.
- `get_relevant_passages` and `search_by_passage` failed on every call that named several knowledge
  bases.
- A key is enough to use Mistral, Gemini, OpenRouter or Hugging Face as `llm.default_provider`, and
  `llm.default_timeout_s` applies to them. The server started, then every question failed with
  "Unknown provider".
- A model that sets its temperature itself, such as Mistral 5, is asked again without one, then
  always without one. Every question failed with an error 400.
- A knowledge base made with another embedding model than the server's can be read again: these two
  tools, `search_fused_passages`, `search_knowledge_base` over several knowledge bases, and the
  reports of every mode embed the question with the model of the knowledge base. They failed with a
  dimension error. The agentic chat of the web page still uses the server's model.
- Elsevier full texts are read whole. Each paragraph used to stop at its first citation,
  italic or subscript, which lost half to four fifths of the text of the articles measured.
  Knowledge bases that already hold such papers keep the cut text until those papers are
  ingested again (#51).
- `/api/kb/{name}/stats` no longer reports an unreadable collection as an empty, healthy one,
  and keeps the metadata counts when only the vectors cannot be read (#43).
- A knowledge base keeps its creation date: reads made one up on each call, and each save
  reset the stored one (#43).
- Reports now stop at their wall-clock budget when a model or embedding provider does not
  answer. Cancellation is not retried, provider calls and threaded embeddings are bounded,
  and a timeout returns `success: false` while retaining sources already retrieved.
- `generate_report` now reports an answer cut at the model output cap with `truncated: true`,
  `completion_reason: "max_tokens"` and a warning. The flag comes from that report's final
  answer, so concurrent reports and later model calls cannot exchange it. An answer cut at
  the cap is not kept in the response cache.
- Knowledge-base queries no longer substitute a local embedding model when the configured
  hosted model fails. The provider error is returned directly instead of querying an existing
  collection with vectors from an incompatible model.
- When the free-tier fallback fails too, the error returned is that of the model that was asked
  for, not the last fallback's. An OpenRouter model id without its vendor part is refused with a
  message that says so; before, it failed inside the client library with an error about an
  unrelated keyword.
- `route_kbs` without `candidate_kbs` no longer opens every collection. On a large registry it
  chooses up to 50 candidates on name and description, reads a bounded title sample from the best
  of them for at most 20 seconds, off the event loop, and says so in `warnings`. Before, the call
  read every chunk of every collection and held the whole server for minutes.
- `web_search` keeps explicitly selected standalone providers, reports query-optimizer fallback
  and provider failures in `warnings`, and returns `success` like `search_literature`. Before,
  some valid providers were replaced by the default SciLEx selection and returned no papers.
- LLM-backed MCP tools report a failed model call with `success: false` and `llm_failed: true`
  instead of returning an error as a report, an empty extraction or a zero relevance score.
  Partial extraction and screening results carry warnings, and retrieval sources remain
  available when report synthesis fails. The web chat displays the failure; before, the page
  ignored error events.
- `generate_report` returns `success: false` with the cause when the pipeline stops on an error
  before any text is written, for instance when the embedding service cannot be reached.
  Before, it returned an empty report as a success.
- LLM relevance filtering keeps papers it could not score, and LLM knowledge-base routing
  identifies its BM25 fallback. A `provider/model` override now selects that configured or
  known provider instead of sending the full identifier to the default provider.
- `tree-sitter-language-pack` stays below 2.0 because 2.x fetches grammar bundles on first use.
  When 2.x is installed separately, code chunking uses an already cached grammar without a
  download and warns once with the package version and reason when it must use the plain splitter.
- OpenAlex literature searches use the full query as free text, so multi-word queries return
  relevance-ranked results instead of requiring an exact phrase match.
- The Elsevier and Wiley APIs are asked only about their own papers, by DOI prefix (Crossref
  members 78 and 311) or by the publisher name discovery returns. Before, each was called for
  every DOI as soon as its key was set.
- A full-text route that failed for a DOI is remembered, a day for a refusal and 30 minutes for
  a timeout or a server error, and `GET /api/paper/markdown` skips it until the record expires
  or `refresh=true` is passed. Knowledge-base ingestion does not use this record.
- Europe PMC is searched once per retrieval instead of twice, within 10 s. Publisher and
  alternative-endpoint requests have 5 s to connect and 10 s between chunks. A host that serves
  a bot-wall page is not asked again in the same call.
- The discovery cache keeps authors, year, journal, licence and publisher, so a cached paper no
  longer costs a Crossref request on every call.

### Security

- Once `auth.token` (or `PERSPICACITE_AUTH_TOKEN`) is set, `/mcp` requires it, like `/api/*`.
  Before, the MCP endpoint, which carries every tool including KB writes, stayed open.

## [2.1.0] - 2026-11-27

Search backends that fail loudly instead of silently, one credential registry with secrets
redacted everywhere, adaptive Semantic Scholar pacing, and a new opt-in Valency backend.
Keys, quotas and warnings are documented in `docs/reference/search-backends.md`.

### Fixed
- `search_literature` no longer returns silent zeros when external backends are throttled
  (incident of 27 Nov 2026; reference: `docs/reference/search-backends.md`):
  - SciLEx collectors abandoned at the collection deadline now stop before their next
    request instead of retrying for minutes and exhausting the Semantic Scholar key's rate
    limit for later calls. Semantic Scholar requests are paced to 1/s.
  - Semantic Scholar and OpenAlex receive the year window as one ranged query instead of one
    query per year. The default 25-year window is kept. arXiv and SciLEx's PubMed backend,
    which need one query per year, are capped to the years that fit the deadline.
  - PubMed is queried through one path per call, reads `NCBI_API_KEY` when set, and sorts by
    relevance instead of date.
  - An explicit `databases` filter selects exactly the named databases. `europepmc` was
    dropped for queries not classified as biomedical, after which the filter fell back to
    every provider and returned unrelated PubMed hits. Unknown or unavailable names now come
    back as a `requested_databases_unavailable` warning.
  - An OpenAlex refusal is reported as `openalex_quota_exhausted` with the retry-after and
    remaining credits from OpenAlex's headers, and OpenAlex is skipped until the reset.
  - The `search_literature` docstring lists every accepted database with its key or quota.
- DOI retrieval now accepts full-text HTML captures without requiring cookies, refreshes
  expired or unversioned discovery caches, follows one repository landing-page PDF link,
  and records Cloudflare challenges as blocked before trying another open route.
- Ingest and retrieval no longer degrade silently when the embedding provider fails (for
  example on an exhausted API quota). A zero vector is never stored or queried: `add_documents`
  rejects a zero-norm vector produced for a non-empty chunk, `search` rejects a zero-norm query,
  and `add_papers` propagates the failure instead of reporting a successful ingest of zero
  chunks. Previously a poisoned collection answered every query with the same passages at a
  constant score of 0.5 while the API reported `success: true`.
- `add_documents` rejects a provider that returns fewer vectors than texts, which otherwise
  assigned each embedding to the wrong chunk. `screening.py` gained the same guard.
- The KB-metadata SQLite path now honours `database.path` (and `PERSPICACITE_DB_PATH`) in the
  web app, the MCP server and the CLI. It was hardcoded to a working-directory-relative
  `./data/perspicacite.db` while the vector store already honoured `database.chroma_path`, so a
  second instance listed the main hub's knowledge bases and wrote its vectors elsewhere. When
  `database.path` is not set, the legacy location is kept, so existing deployments are unaffected.
  Both resolved paths are now logged at startup.
- Startup now refuses to open an empty registry when the configured `database.path` does not
  exist but the legacy `./data/perspicacite.db` still holds knowledge bases. The shipped
  `config.example.yml` sets `database.path` to a home-directory location, so a deployment created
  before the path was honoured (metadata in the legacy file) would otherwise present an empty KB
  list after upgrade. The error names the fix; `PERSPICACITE_ALLOW_NEW_DB=1` opts into a fresh
  instance. No data is moved.
- The `embedding_health` probe now samples both ends of a collection instead of a bounded prefix,
  so a mid-ingest embedding outage that zero-fills the tail is no longer reported healthy. The
  block gained `total_chunks` and `complete`, so a clean sample of a large KB is not mistaken for
  a proven-clean KB.

### Added
- Semantic Scholar pacing adapts to throttling: a 429 doubles the gap between requests (up to
  16 s, or `Retry-After`) and the request is retried within the collection deadline; successes
  shorten the gap again. A key shared with another consumer now gives slower results instead of none.
- `databases=["valency"]` queries Valency (https://www.valency.io/) through its MCP server
  (`semantic_search_papers`, bearer token in `keys.valency` / `VALENCY_API_KEY`). The provider
  is opt-in: domain routing never selects it, so its small free quota is spent only on request.
  Quota and auth refusals are reported in `warnings` instead of an empty result.
- `GET /api/kb/{name}/stats` reports an `embedding_health` block (`probed_chunks`,
  `zero_vector_chunks`, `degraded`, `total_chunks`, `complete`) so a poisoned knowledge base is
  visible without reading Chroma by hand.

### Changed
- API keys and the contact e-mail are read from one registry: the environment first, then
  `keys.<name>` in `config.yml`, then the old per-section field (still read, logged once as
  deprecated). `perspicacite keys [--json]` lists each key's source without printing values. See
  the table in [`docs/reference/search-backends.md`](docs/reference/search-backends.md#keys).
- The OpenAlex key is now sent as `api_key=`; the contact e-mail still travels as `mailto=`.
- Secrets are masked in logs, error messages and `repr(Config)`. `.env` is looked up from the
  working directory, and `PERSPICACITE_CONFIG` is no longer exported to child processes.
- `SCILEX_ARXIV_API_KEY`, `ARXIV_API_KEY`, `SCILEX_DBLP_API_KEY` and `DBLP_API_KEY` are no
  longer read: SciLEx sends no key to arXiv or DBLP, a value only changed its rate-limit tier.
- **BREAKING:** the `indicia` and `adapters` optional extras are removed. They required the
  private, unpublished `indicium` stack, and `uv lock` resolves every extra whether or not it
  is requested, so their mere presence broke `uv sync` on every fresh clone. Maintainers now
  install the sibling checkouts into the synced environment with
  `uv pip install -e ../indicium ...`, and pass `--inexact` on subsequent syncs. See `CLAUDE.md`.
- **BREAKING:** `extract_claims_from_passages` MCP tool: `domain: str | None` renamed to
  `domains: list[str] | None`. Pass a single domain as `["metabolomics"]`. Multiple
  domain IDs are resolved and composed into a `CompositeAdapter` so all adapters'
  context, qualifier, enrichment, and SHACL shapes are applied together.
- **BREAKING:** `generate_report` MCP tool: same `domain` → `domains` rename and composition logic.

### Added
- `graph` optional extra (`rdflib`, `pyoxigraph`) — the RDF/SPARQL backend behind the claim
  graph. Both packages are on PyPI, so `uv sync --extra graph` works for everyone. `rdflib` was
  previously an undeclared dependency, reaching the environment only through `indicium`.
- `uv-resolve` CI job and `tests/unit/test_pyproject_packaging.py`, which fail if a local-path
  `[tool.uv.sources]` entry or a private distribution is reintroduced.
- `domains` multi-adapter support for both claim-extraction MCP tools (see Changed above).
- `claims_to_graph()` now serializes the `ontology_terms` dict from enriched claims as
  `asb:{slot}_ontology_term` RDF literals, enabling SHACL property-shape validation on
  ontology identifiers.

### Fixed
- `uv sync` failed on every fresh clone with `Distribution not found at: .../indicium`, because
  `[tool.uv.sources]` pointed at private sibling checkouts that only exist on maintainer machines
  (#29, reintroducing #5). The sources are removed and CI now exercises `uv lock` on a clean
  checkout; the previous CI installed with `pip`, which ignores `[tool.uv.sources]` entirely.
- `domain_adapter` is now correctly passed into `extract_claims()` (not applied as a manual
  post-processing loop), enabling LLM context enrichment and domain qualifier acceptance during
  extraction rather than only after.
- `claims_to_graph()` no longer serializes `None` ontology term values as the literal string
  `"None"`; `None`/falsy values are silently skipped.

---

## [2.0.0] - 2026-05-15

Initial public release of the Perspicacite 2.x series with the redesigned MCP server,
multi-repo knowledge-base support, and the `indicium` claim/evidence standard integration.

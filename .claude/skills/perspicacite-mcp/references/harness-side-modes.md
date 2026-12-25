# Harness-side modes

How to follow a report mode yourself with the search tools (SKILL.md §10).
This is the default way to answer, and the only one when the server's LLM
cannot be used. Each recipe follows what the server does
in that mode, with its constants, so that the result stays comparable. With
the repository at hand, the modes are in `src/perspicacite/rag/modes/` and
the prompts in `src/perspicacite/rag/prompts.py`.

## Building blocks

**Retrieve.** `search_knowledge_base(query, kb_name, top_k)` to find papers:
each one comes once, with its best passage.
`get_relevant_passages(query, kb_name, k)` to read passages: up to
`max_per_paper` of each paper (3 by default), or one paper only with
`paper_doi`. `search_by_passage(text, kb_name, k)` for a sentence you hold (its
results carry authors, year and licence). Several KBs: `kb_names=[...]`, one
embedding model per call (SKILL.md §5). The server works on 150 chunks per
query internally. Over MCP ask for 15 to 25 per query: with fewer, a passage
the server would have reached can be missed. A result carries whole chunks,
so expect tens of thousands of characters per call; where your harness can
run code on a tool result, select there what you read.

**Rephrase.** The server asks its LLM for variants one at a time, each
different from the ones before, with this instruction: *rephrase the question
slightly, in scientific language, as one phrase, without leaving the topic.*
Write the variants yourself to the same rule. Keep the original question as
query 1.

**Fuse.** For several queries over the same KB, the server ranks a passage by
weighted reciprocal rank fusion:

    score(passage) = sum over the queries that returned it of  w / (60 + rank)

where `rank` is the passage's position for that query (1 = best) and `w`
grows with its similarity score: the server uses
`1 / (1 + exp(-30 * (similarity - 0.8)))`, which favours the closest
matches. Without a way to compute it, take `w = 1`: passages returned by
several queries then come first. Keep the best passages under a cap per paper.
Then add the best passage of the original question if its paper was left out
(the server adds it as one extra slot); with `w = 1` this step matters, since
the top hit of the original question can otherwise be lost.

**Full text.** `get_paper_content(doi)` when a passage is not enough.
Check `content_type`: an `abstract` result is not a full text. For a long
paper, ask for `outline_only=True` first, then for the `sections` you need. For a paper
that came from a knowledge-base search, add `kb_name` with the passage's
`kb_name`: the server then returns the copy the knowledge base holds, which
the network route does not always reach. An older server refuses the
argument; call it without.

**Literature leg.** `search_literature(query, optimize_query=False,
databases=[...])` with a query you wrote: a short sentence for `valency`,
keywords for the others (`suggest_databases` needs no LLM). Screen with `screen_papers(method="bm25")`, then read the
abstracts of the borderline papers yourself.

## A precise question

A value, a condition, a method detail: what one or two papers state somewhere,
often in a table.

1. The paper is known: `get_relevant_passages(question, kb_name,
   paper_doi=..., k=5)`.
2. It is not: `search_fused_passages(queries=[question], kb_name=...,
   max_passages=10, max_per_paper=3, paper_context_chars=500)`.
3. The answer is not there: read the paper with `get_paper_content(doi,
   kb_name=...)`, `outline_only=True` first, then the section or the table.

For the same amount of text, passages answer such questions better than the
start of each paper, which is what the `advanced` recipe reads.

## basic

1. One retrieval with the user's question, unchanged.
2. Keep 5 passages, at most 2 per paper.
3. Answer from them directly, without a revision pass.

## advanced (the default)

Where the server has `search_fused_passages` (`get_usage_guide` lists it), one
call does steps 2 and 3: pass the question and your rephrasings as `queries`,
set `paper_context_chars=12000`, and read `passages` and `papers`.

1. Queries: the question plus 3 rephrasings.
2. Retrieve each one, fuse, keep 5 papers by the best passage of each, plus
   the protected passage of the original question.
3. Read more of the kept papers. The server gives its LLM the start of each
   of these papers, 12000 characters of it, which leaves out most results and
   tables. For the one or two papers the answer rests on, call
   `get_paper_content(doi, kb_name=...)` with the passage's `kb_name` and
   read the full text. For the others, one
   `get_relevant_passages` with `paper_doi` and the point you are missing.
4. Answer from what you read. State a gap as what you did not retrieve, with
   the DOI where it can be read. What the knowledge base or the paper contains
   beyond the passages you saw is not known to you, so do not describe it.
   Where part of the question stays open, say so; do not fill the gap from
   memory.

## contradiction

1. Retrieve 25 passages for the question, at most 2 per paper
   (`get_relevant_passages(question, kb_name, k=25, max_per_paper=2)`), and
   group them by paper.
2. Fewer than 3 papers: give a normal answer and note that there are too few
   papers for an agreement analysis.
3. For up to 8 papers, write 2 to 4 short claims each, relevant to the
   question, from that paper's whole passages (the server reads up to 2 per
   paper). The conclusion of a passage is often at its end: do not stop at its
   first lines.
4. Sort the claims into three groups: where the papers agree, where they
   disagree (which paper claims what), and what stays open.
5. Write the brief with four sections in this order: **Net verdict** (first
   line `VERDICT: SUPPORTED`, `REFUTED`, `CONTESTED` or
   `INSUFFICIENT EVIDENCE`, then one or two sentences), **Points of
   consensus**, **Points of disagreement**, **Open / under-determined**.
   `REFUTED` needs direct, explicit counter-evidence; mixed evidence or a
   stated limitation is `CONTESTED` or a caveat. When the papers do not
   address the claim, the verdict is `INSUFFICIENT EVIDENCE`.

## deep_research

This one has its own page: [deep-research.md](deep-research.md). It keeps the
method of the server mode (plan, sufficiency check, plan review, early stop)
and adds an evidence table, a search for contrary evidence and a check of each
source.

## literature_survey

This mode searches the live databases, not a KB.

1. Broad `search_literature` over several databases. With `exclude_kb`,
   papers already in a KB are left out.
2. Read the abstracts in batches (the server analyses 50 to 100 papers) and
   note, per paper, the topic, the method and the main finding.
3. Derive 3 to 8 themes and assign each paper to one.
4. Recommend the papers that deserve a full reading, with a reason each.
5. For the selected papers, `get_paper_content`, then the survey report by
   theme. `add_dois_to_kb` keeps them for later.

## agentic

1. Decide what kind of request it is (a lookup, a comparison, a method
   question, a survey).
2. Plan the steps and the tool for each: KB retrieval, literature search, full
   text, citation expansion.
3. Run them. When several papers must be read, summarise each one against the
   question before combining them, for at most 8 papers.
4. Check the result against the question and replan if it falls short, at
   most 3 times.

## Extraction and screening

- Parameters: from the passages, list each numeric parameter with its value,
  unit, the condition it applies to and the DOI of its passage. Leave out
  what the passage does not state.
- Failure modes: per passage, the symptom, the likely cause and the
  mitigation, with the DOI.
- Screening: `screen_papers(method="bm25")` first. For the papers near the
  threshold, read title and abstract and decide yourself, with one line of
  reason.

## Answer format

Give the answer first. Cite each statement with the DOI of the passage it
rests on, and list the references at the end (authors, title, year, DOI as
returned by the tools). Close with one line on provenance: which KB or
databases were searched through Perspicacité, and that the synthesis is yours.

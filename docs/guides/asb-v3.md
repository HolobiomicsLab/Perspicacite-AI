# Read ASB v3 skills and locate their evaluation criteria

Use the collection directory containing `collection.yaml`, `skills_index.json`
and `leaves/`. Pin the release or Git revision before comparing skills.
The collection version in the manifest identifies the major format. Two
different releases can both declare version 3.

The reader operates on local files. It makes no network requests and writes
nothing to the collection or a knowledge base.

## Read one skill

Set `ASB_COLLECTION` to the root of a v3 collection, such as
`collections/metabolomics/v3`. Run the following in a Perspicacité environment.

```python
import os
from pathlib import Path

from perspicacite.pipeline.asb.collection_parser import parse_v3_skill

root = Path(os.environ["ASB_COLLECTION"])
skill = parse_v3_skill(root, "mass-spectral-library-cleaning")
print(skill.derived_from_dois, skill.license, skill.license_tier)
for signal in skill.evaluation_signals:
    print(signal.path, signal.line, signal.sha256, signal.text)
```

A slug is the stable key **within a collection snapshot**. Some skills share
a display name and have different slug suffixes. Keep the entire slug.

## Select several skills

```python
from perspicacite.pipeline.asb.collection_parser import iter_v3_skills

slugs = ["mass-spectral-library-cleaning", "filter-removal-count-comparison"]
for skill in iter_v3_skills(root, slugs):
    visible = [line for line in skill.evidence if not line.withheld]
    print(skill.slug, len(skill.evaluation_signals), len(visible))
```

The iterator checks the manifest and index once, reads only the selected
leaves and yields each once in manifest order. Omit `slugs` to stream all
leaves. An empty list selects none. `parse_skill_collection(root)` builds
the entire collection in memory and also supports the legacy v1 layout.

Unknown or duplicate catalogue slugs, paths that escape the collection,
malformed frontmatter and incompatible DOI or license-tier declarations
raise `ValueError`. A missing selected leaf raises `FileNotFoundError`.
For a streamed run, record completion only after consuming the iterator.

## Interpret the anchors

- `source_path` is relative to the collection root. `sha256` hashes the
  original Markdown bytes, including line endings. `source_content_hash`
  is a separate upstream provenance field supplied by ASB.
- Each `SkillLine` carries a one-based physical line number, original text
  without the line break, a relative file path and the file digest.
  Multiline evidence spans can contribute several lines. Line counts
  therefore measure text coverage, not independent observations.
- A withheld marker flags the whole evidence item. Avoid treating the text
  of such an item as a source quotation. An empty evidence list means
  there were no readable evidence lines for the skill.
- `license` describes the skill and `license_tier` describes the source
  classification in ASB. Check the source's actual terms before sharing
  any original passage. A DOI identifies an article. Checking whether
  that article supports a particular criterion requires a further review.

## Search by the original question

The standalone entry point reads local files without loading an LLM or connecting to a vector store.
The installed CLI also accepts `perspicacite asb search` in a configured environment.

```bash
python -m perspicacite.asb search "$ASB_COLLECTION" "cosine similarity threshold" --limit 3
python -m perspicacite.asb search "$ASB_COLLECTION" "cosine similarity" --doi 10.1371/journal.pcbi.1008724
python -m perspicacite.asb search "$ASB_COLLECTION" --questions decisions.json --id example
```

The optional local file is a JSON list. An eligible row can look like
`{"id":"example","status":"validated_by_astra","question":"Which similarity threshold was used?"}`.
The reader omits controls, pending decisions and rows with an expert decision.
Machine screening is not expert approval. Only the question string enters BM25.
The command rejects additional DOI hints in this mode. It ranks the slug, description,
tool names and evaluation criteria. A match can have no matching criterion line.
A result is a search lead. Check its reference and scope before reusing a test.

## Review a criterion

Use two local Article JSON files as described in [the revision guide](revisions.md).
Verify the source bytes and licences first. This operation is restricted to open
skills and articles with explicit CC BY 4.0 permission. The criterion must be a
line in the current leaf. The comparison uses the passages supplied by the caller,
including table rows only if supplied as passages. Keep the same locators between
versions. Changed pagination or reordered paragraphs can produce unnecessary alerts.

```bash
python -m perspicacite.asb review "$ASB_COLLECTION" mass-spectral-library-cleaning 115 \
    --before before.json --after after.json --output criterion-review
```

This optional command requires the [curation environment](curation.md), including
Indicium and Scriptorium. Supply `--kg-python` with the trusted sidecar interpreter
to prepare local protected reminders. The output directory must be new. It can
contain excerpts. Keep it private. The Indicium statement quotes the criterion
from the collection identified by CITATION.cff. The paper comparison is linked
separately. A candidate is always Unverified. The ranker cannot establish whether a
number has the right unit, population or scientific role. The suggestion to review,
abstain, or leave a criterion alone cannot grant approval or update the collection.

## Use the ASB mode in an existing RAG engine

Set `PERSPICACITE_ASB_COLLECTION` in the operator environment to a pinned
directory that all clients of this engine may read. Keep each release at a
distinct immutable path. The engine builds its index on first use and
reuses it until the resolved directory changes or the process restarts.
A request cannot select a path. Missing configuration raises an error.

```python
from perspicacite.models.rag import RAGRequest

request = RAGRequest(mode="asb", query="cosine similarity threshold", max_papers_retrieval=5)
response = await engine.query(request)
for hit in response.metadata["hits"]:
    print(hit["slug"], hit["criterion"], hit["dois"], hit["sha256"])
```

The limit counts skills. A match can have no matching criterion, or more
than one source DOI. The mode searches the original text directly, without
calling the LLM, embedding provider or web tools. It emits unverified
matches. The streaming API presents the same text and deduplicated sources.
Use the non-streaming response for machine-readable provenance.

# Review software mentions in two local waves

Use this opt-in command to prepare a private review packet. It reads local records, suggests mentions by pattern matching, validates source anchors, and queues follow-up work. It performs no model inference, article discovery or live ledger updates.

## Environment

Use a trusted Perspicacité environment with the optional Indicium and Scriptorium imports available. Use indicium-standard 2.0.0 (Python module `indicium`), indicium-adapters 0.6.0 and a Scriptorium installation with the Indicium import adapter. The distribution called `indicium` on PyPI is unrelated. For `--kg-python`, supply a trusted, absolute interpreter path that can import `kg_bridge.memory_ops.forgetting` under `-I`. Keep paths under operator control. No package is installed by the command.

## Input

Give each article one JSON file in its wave directory. The illustrative shell fragment below creates two synthetic, internal-only inputs with no publication licence.

```sh
umask 077
python - <<'PY'
from pathlib import Path
import hashlib, json
for wave, article, text, cites in [
    ('T0', 'A', 'ExampleTool was implemented in Python.', []),
    ('T1', 'B', 'ExampleTool version 1.2 was used.', ['10.1234/example-a']),
]:
    folder = Path('inputs') / wave
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(case_id=article, wave=wave, doi='10.1234/example-' + article.lower(),
                version='local-' + article, sha256=hashlib.sha256(text.encode()).hexdigest(),
                resource='ExampleTool', passages={'p1': text}, cites=cites)
    with (folder / (article + '.json')).open('x') as out:
        json.dump(data, out)
PY
python -m perspicacite.curation --inputs inputs/T0 --output result/T0 --kg-python "$KG_PYTHON"
python -m perspicacite.curation --inputs inputs/T1 --prior result/T0 --output result/T1 --kg-python "$KG_PYTHON"
```

The example queues A for review when B cites it. An input may also provide `year_v1`, `source_doi` for the text actually read, and `license_id`. Use canonical lowercase DOI strings for all identifiers and citations. Verify the source version, the SHA-256 of the representation, the correspondence between DOI versions, and the licence **before** preparing the input. The command cannot authenticate external files from a supplied digest. Indexed records use a `kb:` version and cannot carry a licence. Reserve `CC-BY-4.0` for checked, eligible representations. Pass only material eligible for this analysis, excluding third-party material, supplements and bibliographies. Normalize passages consistently, retain their order and use unique source locators. A resource name is an optional search hint. A hint alone cannot create a hit.

## Review and reproducibility

Each output directory must be new. It contains `run.json` and its SHA-256 checksum. Keep both in private storage. A checksum detects accidental edits only when compared with a trusted copy. T1 accepts additions with distinct case IDs and target DOIs, checks the prior digest, carries over T0 and verifies its previous editorial mapping. Replacement, withdrawal and adjudication require a separate reviewed workflow.

* Inspect `snapshot.cells` for five fields per article. `no_candidate` means that no pattern returned a candidate. `multiple` may reflect distinct roles or conditions. A match does not establish a relationship to the main software.
* Resolve each candidate ID against **all** corresponding `snapshot.observations`. Offsets are zero-based, end-exclusive Python character offsets in the supplied normalized passage. Compare the passage digest and the source version before assessing support.
* The Indicium envelope contains only CC BY 4.0 mentions and their literal spans. Keep the whole envelope. The in-memory Scriptorium import retains a first quotation per candidate, returns run-local IDs and leaves every decision Unverified.
* `delta.links` flags shared repository mentions and supplied citation DOIs. Review grouped citations and check the source context before attributing a change. Unflagged cases can still require revision.
* The isolated KGmemory process receives a timestamp and operational task metadata. A retention score orders reminders. All required reviews are protected. It cannot change a scientific decision.

Store adjudications in a separate record linked by case, field, observation ID, locator, reviewer and date. Do not edit the snapshots or infer validation from a successful import.

## Link evaluation results to text and tables

Use the hybrid mode when a trusted reader can supply structured model output. The CLI prepares and replays private files locally. The caller chooses and operates the model. There is no default remote service. Keep the two input waves, model packets, responses and results in separate private directories.

```sh
umask 077
for wave in T0 T1; do
  python -m perspicacite.curation --prepare --inputs "inputs/$wave" \
      --xml raw --output "packets/$wave"
done
```

The optional XML directory contains original body articles named by version, for example `PMC123.2.xml`. For each CC BY 4.0 record the command checks the exact byte hash, DOI, PMC version and licence. Omit the option for text alone. Internal-only inputs do not load XML. Inspect each table's `issue` before using its cells. Empty, restricted or malformed tables must never be treated as measured zeroes.

Each packet supplies a response schema, binding, instructions, original passages, rule suggestions and a geometry map. Read rows and hierarchical column labels together. Labels ending in `#header:n`, `#stub:n`, `#caption` or `#notes` are context for that specific physical cell. Indices in the grid start at one. Use the XPath of the actual data cell as the value locator. Locations in a passage start at character zero in the normalized string, including preserved signs, exponents and punctuation. Model-created strings do not qualify as spans. A second result in a compound cell needs a distinct value start and the corresponding metric. Keep an estimate and its uncertainty together.

Supply one response with the same filename for every article, including abstentions. Either collect these files from a controlled reading session or implement a Python callback that accepts a decoded packet and returns the decoded response. The following adapter checks replies before writing. Its `model` parameter must be a callable supplied by the operator.

```python
import json
from pathlib import Path
from perspicacite.curation.hybrid import solicit


def collect_reviews(packet_dir: Path, review_dir: Path, model):
    review_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    for path in sorted(packet_dir.glob("*.json")):
        packet = json.loads(path.read_bytes())
        reply = solicit(packet, model)
        with (review_dir / path.name).open("x", encoding="utf-8") as out:
            json.dump(reply, out, ensure_ascii=False)
```

Record the actual model, prompt, source hash, role decisions and omissions. Keep all identifiers supplied in the packet. For an absent or ambiguous role, return JSON null. An empty `readings` list leaves any rule suggestions in the review queue. Never send private packets to an unapproved provider.

```sh
python -m perspicacite.curation --inputs inputs/T0 --xml raw \
  --reviews reviews/T0 --output hybrid/T0 --kg-python "$KG_PYTHON"
python -m perspicacite.curation --inputs inputs/T1 --xml raw \
  --reviews reviews/T1 --prior hybrid/T0 --output hybrid/T1 --kg-python "$KG_PYTHON"
```

Use `snapshot.hybrid[case_id].relations` for counts. Each result contains the method, task, metric, value and dataset spans, optional unit, provenance, missing fields, table coordinates when available and a pending status. An exact shared value anchor identifies a joint rules and model proposal. A separate raw observation can point to the same value. The observations array also contains all original rule hits, including repeated mentions, so its length cannot estimate the number of results.

A complete record means that all five locations exist. A human must still verify the attribution, comparator, dataset split, denominator and interpretation. Private `metric_label` and `condition` fields are model notes. The hybrid projection into Indicium uses checked literal fragments and identifiers. Scriptorium retains draft status. KGmemory only schedules review. Any subsequent adjudication must remain separate from this replay.

## Disambiguate methods and evaluation contexts

Run an optional second pass on existing model reviews. Keep both sets of files. This command never contacts a model.

```sh
umask 077
for wave in T0 T1; do
  python -m perspicacite.curation --inputs "inputs/$wave" --xml raw \
    --reviews "reviews/$wave" --prepare-context --output "questions/$wave"
done
```

A trusted reader answers each packet using its JSON schema. The packet binds the initial review, article representation, instructions and schema. In Python, `solicit_context(packet, review, model)` supports a structured-output callback. Store one JSON answer under the original filename in each contexts directory. Include an empty decisions array if the first model abstained completely.

* Supply the packet case ID, binding, reader model and exactly one decision per listed proposal. Copy its ID into `prior_id`. Rule-only hits are not eligible for rewriting.
* In `updates`, omit unchanged roles. Set an unsupported role to null or provide a literal replacement span for method, task, metric or dataset. Value, unit and article are immutable.
* Use `variant` for the method configuration and `split` for the evaluated subset or experimental scope. Keep other conditions as ordered evidence in `conditions`, including rank cutoffs or the training cohort. Reuse an abbreviation only when the article establishes the identity. Record a named method separately from its ablation. A train or test label alone cannot name the dataset.
* Each span requires its own locator, start and exact text. In a table, use the value cell's projected context. A numeric row condition may also cite a preceding physical cell in that row. Avoid unrelated nearby values.
* Use `ok` for a supported proposal, `method`, `variant`, `dataset`, `scope` or `conflict` to hold uncertainty, and `exclude` for out-of-scope readings. None of these decisions grants scientific approval.

```sh
python -m perspicacite.curation --inputs inputs/T0 --xml raw --reviews reviews/T0 \
  --contexts contexts/T0 --kg-python "$KG_PYTHON" --output linked/T0
python -m perspicacite.curation --inputs inputs/T1 --xml raw --reviews reviews/T1 \
  --contexts contexts/T1 --kg-python "$KG_PYTHON" --prior linked/T0 --output linked/T1
```

Each case in `snapshot.hybrid` holds both `previous_relations` and `relations`. Join the latter by `prior_id`. Use `state == "resolved"` for eligible proposals. A record can have five literal spans and still be ambiguous. All states remain pending. Missing labels, generic names, inconsistent qualifier reuse and competing assignments of the same quantity trigger review. The case-local identity keys retain case, signs, punctuation and version suffixes. They describe the supplied names and conditions and cannot establish cross-paper equivalence.

The private observation list retains every raw rule hit. For context runs only eligible measurement proposals from licensed articles enter Indicium. Inspect `variant`, `split` and `conditions` with their anchors before interpreting older free-text notes. The original source and the first review remain the audit trail.

## Resolve document entities and compare experiments

Use this optional pass after reviewing context. All three reviews are private. Prepare
a separate directory for each wave and use the exact same inputs, XML and model responses.

```sh
for wave in T0 T1; do
  python -m perspicacite.curation --inputs "inputs/$wave" --xml raw \
    --reviews "reviews/$wave" --contexts "contexts/$wave" \
    --prepare-document --output "entity-questions/$wave"
done
```

Return one JSON file per case in `documents/T0` or `documents/T1`, using the corresponding
packet schema. Copy `case_id` and `binding`, identify the reader in `model`, and supply
sparse `mentions` and `edits` arrays. Empty arrays retain automatic processing.

* For a mention, choose a role from method, dataset, task or metric. Copy an exact
  role span into `target`. Give the verbatim prose occurrence in `span`. Use `alias`
  for another explicit name of the same entity and `coreference` for one reference
  such as “our model”. Avoid versions, broader families and different data releases.
* Address a correction by the context relation's `id`. Supply replacement spans or
  nulls in `updates`. Attach `qualifiers` with a `span` and a `kind` of comparator,
  hardware, setting, subset or protocol. Use `hold` to suspend a proposal. Each
  value and unit remains immutable. Previously held items stay held.
* A literal mention check establishes textual presence only. Readers must still
  check the direction of comparison, the actual evaluated sample and the variant.
  Review the original text before interpreting an experimental contrast.

```sh
python -m perspicacite.curation --inputs inputs/T0 --xml raw --reviews reviews/T0 \
  --contexts contexts/T0 --documents documents/T0 --kg-python "$KG_PYTHON" --output graph/T0
python -m perspicacite.curation --inputs inputs/T1 --xml raw --reviews reviews/T1 \
  --contexts contexts/T1 --documents documents/T1 --kg-python "$KG_PYTHON" \
  --prior graph/T0 --output graph/T1
```

The Python entry point `build_hybrid(..., contexts=..., documents=...)` produces
the same snapshot. Entries in `snapshot.hybrid` retain the first two readings in
`previous_relations` and `context_relations`. Each final row in `relations` points
back to those readings by `prior_id` and `context_prior_id`. Inspect
`document_changed`, `qualifiers` and `condition_headers` alongside the source anchors.
The older free-text notes and `changed` field describe earlier passes.

`document_graph` contains distinct role-specific entities, experiments, edges and
conflicts. An experiment node represents one observation at a source location.
An edge denotes a candidate comparison within a passage or table, or repeated
evidence in matching text and context. Groups use one pivot to avoid quadratic
expansion. An absent edge is inconclusive. A repeated observation is never deleted.
No document-wide identifier transfers across article versions.

For a searchable list of names, call `perspicacite.curation.entities.name_index(graph)`.
It omits conflicting names and leaves anaphora in the evidence graph. Keep literal
readings of conflicted occurrences in the review queue and inspect `conflicts` before
using them. Never treat a generic expression as a document-wide synonym. The fallback
recognizes explicit initialisms and a small set of adjacent-sentence references.
It does not attempt unrestricted coreference resolution.

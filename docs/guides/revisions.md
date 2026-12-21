# Review a revised source under the same DOI

An article can change while its target DOI stays the same. An ordinary
[addition](curation.md) still rejects an existing case or target DOI. Use a
separate revision batch when you have both versions and can identify the
predecessor of each incoming source.

## Prepare a revision batch

Keep the original files, input records and sealed run in private storage.
Check the prior run's checksum against a trusted copy. Confirm the new
source's DOI, version, licence and SHA-256 from the source bytes. The local
runner checks the recorded lineage. Outside the pinned XML table reader it
relies on the supplied source digests.

1. For each revised article, write an input JSON record with wave `T1`.
   Keep the same case ID, target DOI and evidence DOI. Give the source a
   distinct version identifier and digest. Version identifiers are opaque.
   The explicit link determines the order.
2. Make `predecessor.json` a JSON object mapping each incoming case ID
   to its **previous source SHA-256**. For example, the following code pins
   one case in a previously verified run. It reads a source checksum from
   the case record. The separate `run.sha256` covers the entire run.
3. For a hybrid run, obtain fresh reviews of the new source at the same
   processing stages as the prior run. Supply the corresponding `--reviews`,
   `--xml`, `--contexts` and `--documents` flags as applicable.

The following example assumes a rules-only run, case `A`, an existing
`inputs/revised/A.json` and the KGmemory interpreter used for the first run.

```sh
umask 077
python - <<'PY'
import json
from pathlib import Path
from perspicacite.curation.runner import load_run

cases = load_run(Path("result/T0"))["snapshot"]["cases"]
with open("predecessor.json", "x") as stream:
    json.dump({"A": cases["A"]["sha256"]}, stream)
PY
python -m perspicacite.curation --inputs inputs/revised \
    --prior result/T0 --revision-predecessors predecessor.json \
    --kg-python "$KG_PYTHON" --output result/revised
```

The Python equivalent is `execute(..., prior=prior_path,
revision_predecessors={"A": previous_source_sha256})`. A revision can follow
a sealed T0 or T1 run. Regular additions only follow T0. The input and
predecessor keys must match exactly. A missing parent, altered DOI, stale
digest, reused version, reused source digest or incompatible review stage
stops the batch. To repeat the most recent batch, use its output as the prior,
supply the same inputs, reviews and original predecessor map, and select a
fresh output directory. This preserves the snapshot, claim mapping and review
identities. The run timestamp, parent checksum and reminder scores can differ.

## Examine the decision

- `snapshot.cases`, `cells`, `observations` and, when present, `hybrid`
  describe the latest readings. Each event in `snapshot.revision_history`
  retains the prior records by case in `previous` and the pending comparisons
  in `reviews`. The combined Indicium document keeps licensed evidence for
  both versions. Join by claim ID and source version to distinguish them.
- `delta.revisions[case_id]` identifies both versions and digests, the fields
  with changed anchored observations, and IDs for the outgoing and incoming
  readings. Use the source locators to inspect all occurrences of an ID.
  A moved or reworded passage can change anchors. A change outside the
  extracted fields can leave the list empty. Both require review.
- `delta.revisit` and `delta.links` flag potential dependencies through
  citations and shared repositories. Such links suggest where to look.
  They do not establish that a conclusion has lost support.
- Scriptorium keeps the prior candidate mapping and adds only unverified
  candidates. KGmemory receives protected review reminders without scientific
  values. A `review_revision` reminder stays open across retries. A reviewer
  must decide which readings or downstream criteria, if any, to change.

For a separate private line comparison, pass the two snippets or TSV tables
to `perspicacite.curation.revisions.compare_versions` with keyword arguments
`doi`, `old_version`, `new_version`, `old_text` and `new_text`. Each edit has
one-based start lines and the exact affected rows split on LF. Its SHA-256
values cover the UTF-8 snippets. Keep this diff private because it contains
the supplied text. An unchanged snippet says nothing about other parts of
the source.

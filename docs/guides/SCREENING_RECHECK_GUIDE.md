# Recheck exclusions against included papers

Use this list after a screening pass to look for decisions worth revisiting.
For example, if you included a transit catalog but excluded a timing survey,
you can compare the shared vocabulary, read both papers and inspect the
exclusion reason before deciding whether the distinction still holds.

The [pending queue](SCREENING_PRIORITIZATION_GUIDE.md) leaves out papers you
already excluded. The [progress report](SCREENING_REPORT_GUIDE.md) groups
reasons but does not compare papers across decisions.
[ASReview LAB validation reviews](https://asreview.readthedocs.io/en/stable/lab/validation.html)
show existing labels for a second look. Here the second look starts with
**your current single-reviewer exclusions** and surfaces text matches to
current inclusions. It does not import labels or use ASReview's software.

## Run the offline example

From a checkout with Python 3.11+ and `uv`:

```bash
uv sync --frozen --extra dev
OUT="$(mktemp -d)/recheck"
uv run --no-sync python -m scripts.demo_screening_recheck --output-dir "$OUT"
cat "$OUT/recheck.json"
```

Installation may fetch packages. The demo itself uses no server, keys, network,
or ambient database settings. It runs the real routes in process with four
synthetic papers in a temporary SQLite database. It saves the initial
`recheck.json` and `recheck.html`, plus `screening-recheck.txt` and
`screening-recheck.gif`. Use a fresh directory each time. The HTML is a
snapshot; its navigation needs the running app and the original collection.

![Synthetic run: compare the timing survey to the transit catalog, inspect a blank form, then explicitly mark the survey unsure](../assets/screening-recheck.gif)

[Text transcript](../assets/screening-recheck.txt). The four frames illustrate
measured output, not screen footage. The timing survey scores **0.6084** against
the transit catalog. The clay paper scores **0** and remains visible. Reading
the list leaves the database unchanged. Only an explicit submission by the
simulated reviewer moves `timing` from `exclude` to `unsure` at decision
revision 2. The earlier opinion is retained.

## Offline drill: no comparable inclusion versus zero overlap

Run the API regression case against temporary SQLite collections; it needs no
server, provider key, network, or existing user database:

```bash
uv run pytest -q tests/test_screening_priority_api.py -k unscorable_from_zero
```

The fixture compares an exclusion titled `Quasar` first with an inclusion
titled `The` (no usable terms), then with an inclusion titled `Orbit` (usable
terms, but none in common). The report distinguishes these cases:

No usable inclusion:

```json
{"comparable_inclusions": 0, "items": [{"document_id": "unmatched-exclusion", "similarity": null, "match": null, "shared_terms": []}]}
```

Usable inclusion with no shared terms:

```json
{"comparable_inclusions": 1, "items": [{"document_id": "unmatched-exclusion", "similarity": 0, "match": null, "shared_terms": []}]}
```

The test also confirms that reading either report leaves the SQLite bytes and
both collections' saved decision histories unchanged. `null` means no
comparison was possible; `0` means a comparison ran and found no shared terms.

## Use a saved collection

1. Start the [local app](../../QUICKSTART.md) with `uv run --no-sync scholar-rag-api`.
   Open [saved collections](http://127.0.0.1:8000/explore/collections) and select
   a collection. If necessary, [import references](REFERENCE_IMPORT_GUIDE.md)
   and record your own [screening decisions](HUMAN_SCREENING_WORKBENCH_GUIDE.md).
   Imported labels do not count. A comparison needs an `include` and an `exclude`.
2. Choose **Recheck exclusions against included papers**. The list covers the
   entire collection revision, not just your current filter or page. The
   collection's saved order and the pending queue do not change.
3. For a positive match, choose **Read included paper**. Go back and choose
   **Review exclusion and reason** to see the excluded paper's latest opinion,
   history and source link. Read both against your eligibility criteria.
4. If the original decision stands, leave the form alone. To revise it, choose
   a label, enter a fresh reason and submit the existing form. Nothing is
   preselected. Open **Recheck exclusions against included papers** again to
   see the new list. Only current `exclude` labels remain; reaffirming an
   exclusion creates another history entry and does not dismiss it.

Named [blind reviewers](DUAL_REVIEWER_SCREENING_GUIDE.md) and team resolutions
are separate. This page is not a second independent vote, a record of which
checks you completed, or a [stopping rule](SCREENING_STOPPING_RULES_GUIDE.md).

## Read the same report via JSON or Python

Choose **Open current comparisons as JSON** or substitute the exact collection
ID and revision from the collection page:

```bash
ID='col_replace_with_your_collection_id'
REV=1
curl --fail-with-body -sS --get \
  "http://127.0.0.1:8000/collections/$ID/screening-priority/exclusions" \
  --data-urlencode "collection_revision=$REV"
```

The browser path is `/explore/screening-priority/exclusions` with
`collection_id` and `collection_revision`. Both readers are GET-only.
Use the Python reader with an existing application's screening store:

```python
from storage.paper_screening import SQLitePaperScreening
from storage.screening_recheck import recheck_exclusions


def show_pairs(screening: SQLitePaperScreening, collection_id: str, revision: int) -> None:
    report = recheck_exclusions(screening, collection_id, collection_revision=revision)
    for item in report.items:
        included = item.match.document_id if item.match else None
        print(
            item.document_id, item.decision_revision, included, item.similarity, item.shared_terms
        )


# In your running app: show_pairs(app.state.container.paper_screening, ID, REV)
```

`counts` covers all five statuses. `comparable_inclusions` counts inclusions
with terms. Each ordered `items` entry includes the excluded ID, title,
`title_truncated`, decision revision, `similarity`, optional `match` with
the included paper's corresponding fields, and `shared_terms`. No reason or
document body is returned. For a separate API decision, first reread
[history](SCREENING_HISTORY_GUIDE.md), then use the [existing PUT](PAPER_SCREENING_GUIDE.md)
with the current collection revision and the **excluded paper's** latest
decision revision as `expected_decision_revision`, not the match's revision.
Never generate a label from the score.

## Interpret the order

`tfidf-nearest-include-v1` uses the [priority tokenizer](SCREENING_PRIORITIZATION_GUIDE.md)
on the first 300 title characters and 4000 stored text characters. It fits
length-normalized TF-IDF on current includes and excludes only. Unscreened,
stale and unsure papers do not affect the comparison. For each exclusion it
keeps the highest positive cosine similarity, with up to five shared terms
ordered by their contribution to that score (alphabetically on ties).
Scores are rounded to 12 decimal places. Equal matches use the smallest
exact inclusion ID. Equal exclusion scores retain saved order.

| Result | Meaning |
| --- | --- |
| Positive, up to 1 | Some shared words. The match is a comparison, not a proposed decision. |
| `0`, no match | Comparable text but no shared terms. Different vocabulary can hide relevant material. |
| `null`, no match | The exclusion or all inclusions lack usable terms, or no current inclusion exists. These rows appear last. |

Boilerplate and near duplicates can dominate. Synonyms, other languages,
short abstracts and relevant text outside the prefix can be missed. The score
is neither a probability nor a recall estimate. Keep the local app private:
IDs can appear in history and logs, and shared terms can reveal source text.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| Nothing listed | Check `counts.exclude`. Collection edits make old reviews stale. Reassess deliberately; do not copy old labels forward. |
| No comparisons | Check `comparable_inclusions` and the stored title/text. Stop words and numeric-only text may yield no terms. |
| Order changed without a collection edit | A decision or source may have changed. Each request reads a new snapshot. Reopen both papers. |
| 404 / 409 | Reopen the exact collection. A stale revision, missing member or invalid record requires attention. For a stale form, inspect the new decision before retrying. |
| 405 / 422 | Use GET and a single positive ASCII integer revision. Remove unknown or duplicate parameters. Open the form separately for writes. |
| 413 | Keep the API query under 16 KiB and the browser query under 64 KiB. A complete JSON report over 512 KiB or HTML over 1 MiB fails rather than silently dropping papers. Try JSON if only HTML is too large. |
| 503 | Check the configured SQLite database and permissions. Do not treat an unavailable store as an empty review. |
| Demo output already exists | Choose a new output directory. The demo refuses to overwrite previous runs. |

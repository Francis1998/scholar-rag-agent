# Extract structured data from included studies

After screening, a systematic review collects the same facts from every included study —
population, intervention, comparator, outcomes, sample size, effect estimates — into an
**evidence table**. This feature does that inside a paper collection, fully offline:

1. **Define a versioned extraction form** per collection: typed fields (`text`, `number`,
   `integer`, `boolean`, `enum`, `date`) with labels, instructions, units and required
   flags. Editing appends a new version; saved records keep the version they used.
2. **Record values with verbatim quotes.** One record per (paper, extractor). Every
   reported value cites at least one quote that must equal the paper's stored text at the
   given Unicode code-point offsets, checked on every write against the SHA-256 the record
   pins. A wrong offset, a "corrected" quote or a different Unicode normalization is a
   `422`, never a fuzzy match. "Not reported" is an explicit answer.
3. **Optionally ask a model for suggestions** through the existing multi-LLM router. Every
   suggested quote is verified against the stored text; fabricated or ambiguous quotes are
   dropped and reported. What survives is stored as **pending** — never extracted data —
   until the extractor accepts, rejects or replaces each value.
4. **Double extraction with consensus.** Two or more extractors work blind: their
   field-by-field comparison stays hidden until every started record for the paper is
   complete. A named reviewer then resolves each disagreement by adopting one extractor's
   value or entering a new quoted value.
5. **Export the evidence table** as JSON or spreadsheet-safe CSV: one row per included
   paper (or every member with an `included` flag), a value, status and quote column per
   field.

[![Executed offline extraction: PICO form, quoted values with a fabricated model quote dropped, blind double extraction resolved by consensus, CSV evidence table](../assets/data-extraction.png)](../assets/data-extraction.gif)

The static preview links to an opt-in four-frame GIF. It is a **generated illustration of
actual offline execution** (the real JSON API and explorer on synthetic papers, with a
scripted offline model routed through `ModelRouter`, and measured numbers), not browser
footage. The [measured transcript](../assets/data-extraction.txt) is the text
alternative. All papers and values are original synthetic fixtures.

## Contents

- [Why this closes a workflow gap](#why-this-closes-a-workflow-gap)
- [Prerequisites](#prerequisites)
- [Quickstart: offline demo](#quickstart-offline-demo)
- [Quickstart: the JSON API](#quickstart-the-json-api)
- [Concepts](#concepts)
- [Quotes and offsets](#quotes-and-offsets)
- [Model suggestions](#model-suggestions)
- [Double extraction and consensus](#double-extraction-and-consensus)
- [Evidence table](#evidence-table)
- [API reference](#api-reference)
- [Python](#python)
- [Browser pages](#browser-pages)
- [Limits](#limits)
- [How it interacts with existing features](#how-it-interacts-with-existing-features)
- [Storage and migration](#storage-and-migration)
- [Safety and privacy](#safety-and-privacy)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Limitations and roadmap](#limitations-and-roadmap)

## Why this closes a workflow gap

The repository already covered a review up to the end of screening: reference import with
duplicate previews, single and blind dual-reviewer screening with Cohen's kappa, active
learning prioritisation and advisory stopping rules. There was no place to collect data
from the included studies — `rg -il "extraction form|data extraction"` found nothing, and
the `*_cues.py` modules are lexical detectors, not data extraction.

| Project | How it exposes data extraction | What this repository adds or keeps different |
| --- | --- | --- |
| [Covidence data extraction](https://support.covidence.org/help/data-extraction) | Customisable extraction templates; two extractors per study, then a consensus step that produces the final data | Versioned per-collection forms, one record per extractor, blind comparison and a named consensus with rationale; every value must also carry a verified quote |
| [Elicit](https://elicit.com) | A table with one column per question, answered per paper with supporting quotes from the paper | The same column-per-field table, but every quote is checked character for character at exact offsets and model answers stay pending until a human accepts them |
| [AHRQ SRDR+](https://srdrplus.ahrq.gov/) | Open systematic-review data repository: extraction forms, multiple extractors and consolidation of their data | Local-first SQLite storage, revision-bound JSON/CSV exports and an append-only audit log; no hosted publication |
| [PaperQA2](https://github.com/Future-House/paper-qa) | LLM answers grounded in evidence contexts with citations to paper passages | Model output never becomes data on its own: hallucinated or ambiguous quotes are dropped and reported, the rest waits for human acceptance |
| [Cochrane Handbook, chapter 5](https://training.cochrane.org/handbook/current/chapter-05) | Data collection forms (5.4); at least two people extract independently (5.5.2); reliability and consensus (5.5.5); automation with care (5.5.9) | Forms, independent blind extraction, explicit consensus and suggestions that only assist a human |

Deliberately left out (see [Limitations and roadmap](#limitations-and-roadmap)): PDF/figure
digitisation, repeating groups (arms, timepoints) and a browser editing form. Effect sizes and
pooling are a separate step that reads these records: see the
[meta-analysis guide](META_ANALYSIS_GUIDE.md).

## Prerequisites

- Python 3.11+ and the project installed (`uv sync --extra dev`).
- A saved [paper collection](PAPER_COLLECTIONS_GUIDE.md) whose papers have stored text
  (for example from the [reference import](REFERENCE_IMPORT_GUIDE.md), where the abstract
  is the stored text, or [text/PDF ingestion](PDF_OCR_HOOK_GUIDE.md)).
- Screening decisions if you want the default evidence table of included papers:
  [single-reviewer screening](PAPER_SCREENING_GUIDE.md) or
  [dual-reviewer screening](DUAL_REVIEWER_SCREENING_GUIDE.md).
- Model provider keys only if you want suggestions from a live model. Everything else,
  and the whole demo, runs offline.

## Quickstart: offline demo

```bash
uv run python -m scripts.demo_data_extraction --output-dir data-extraction-demo
uv run python -m scripts.create_data_extraction_gif \
  --transcript data-extraction-demo/transcript.txt \
  --output data-extraction-demo/demo.gif --still data-extraction-demo/demo.png
```

The demo writes only a new temporary database and the output directory (it refuses to
overwrite anything). It saves every real response — `form.json`, `suggestions.json`,
`rejected-quote.json`, `hidden-comparison.json`, `comparison.json`, `consensus.json`,
`evidence-table.csv`, `evidence-table.json`, `overview.html` — plus `checks.json` with
byte counts and SHA-256 digests, and `transcript.txt`:

```text
2. Quoted values; a fabricated model quote is dropped
Model suggested population, sample_size as PENDING (never complete)
sample_size quote had wrong offsets; found once -> [38:45] 'n = 120'
Dropped: intervention quote 'metformin 1000 mg once daily' -> quote_not_found
alice accepted 2 suggestions (origin: llm_suggestion) and typed the rest with quotes
A human quote shifted by one code point -> 422 invalid_extraction_quote
Record saved: complete (HTTP 200)
```

## Quickstart: the JSON API

Start the API with an isolated database (see the [Quickstart](../../QUICKSTART.md)), save a
collection and screen it. Then, with `C` set to your collection ID:

```bash
BASE=http://127.0.0.1:8000/collections/$C/extraction

# 1. Define the form (version 1). expected_version 0 means "no form yet".
curl -s -X PUT "$BASE/form" -H 'content-type: application/json' -d '{
  "name": "PICO for diabetes trials", "changed_by": "lead", "expected_version": 0,
  "fields": [
    {"key": "population", "label": "Population", "type": "text", "required": true},
    {"key": "intervention", "label": "Intervention", "type": "text", "required": true},
    {"key": "comparator", "label": "Comparator", "type": "text", "required": true},
    {"key": "sample_size", "label": "Randomised participants", "type": "integer",
     "required": true, "unit": "participants"},
    {"key": "hba1c_change", "label": "HbA1c change", "type": "number", "unit": "points"}
  ]}'

# 2. Read the exact stored text and its SHA-256 (document IDs are URL-encoded).
curl -s "$BASE/sources/pmid%3A90000001"

# 3. Save your record: every reported value cites quotes at code-point offsets.
curl -s -X PUT "$BASE/records/pmid%3A90000001" -H 'content-type: application/json' -d '{
  "extractor": "alice", "form_version": 1, "expected_revision": 0,
  "source_text_sha256": "<text_sha256 from step 2>", "status": "draft",
  "values": {
    "sample_size": {"status": "reported", "value": 120,
                    "quotes": [{"start": 38, "end": 45, "quote": "n = 120"}]},
    "comparator": {"status": "not_reported"}
  }}'

# 4. Download the evidence table of included papers.
curl -s -OJ "$BASE/evidence-table?collection_revision=1&format=csv"
```

Every response carries `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
Errors use the collection shape `{"detail": {"code": "...", "message": "..."}}` and never
echo your input.

## Concepts

**Form and versions.** A collection has at most one current form; `PUT .../form` with
`expected_version` equal to the current version (0 for the first) appends the next version.
Submitting an identical form is `409 extraction_form_unchanged`. Older versions stay
readable with `GET .../form?version=N`. Every record and consensus stores its
`form_version`; new writes must use the current version
(`409 extraction_form_version_stale`), so re-saving an old record moves it to the new form.

**Fields.**

| Property | Rule |
| --- | --- |
| `key` | 1-40 characters, `^[a-z](?:_?[a-z0-9])*$` (lowercase, single underscores) — keys become CSV columns and never collide with them |
| `label` | 1-120 characters, one line, no surrounding whitespace |
| `type` | `text`, `number`, `integer`, `boolean`, `enum` or `date` |
| `required` | `true` fields must be answered (a value or `not_reported`) before a record is `complete` |
| `instructions` | 0-1000 characters shown to extractors and in the model prompt |
| `unit` | 1-32 characters, only for `number` and `integer` |
| `options` | `enum` only: 2-30 distinct one-line options of 1-80 characters |

A form has 1-40 fields with unique keys and names the editor in `changed_by` (a
pseudonymous label; see below). `required_extractors` (1-8, default 1) is how many complete
records a paper needs before its values count: with `2`, a single complete extraction stays
`awaiting_extractors`, blind and out of the evidence table, as in a Covidence review that
requires two extractors.

**Values by type.** `text`: nonblank, at most 2000 characters. `number`: a finite JSON
number (not a boolean, magnitude at most 1e300). `integer`: a JSON integer within ±2^53
(`120.5`, `true` and `"120"` are rejected). `boolean`: `true`/`false`. `enum`: exactly one
listed option (case-sensitive). `date`: `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, a real calendar
date. A wrong type is `422 invalid_extraction_value` naming the field key.

**Answers.** Each field in `values` is either
`{"status": "reported", "value": ..., "quotes": [...]}` with 1-5 quotes, or
`{"status": "not_reported"}` (no value; quotes optional) — the explicit "the paper does not
report this" answer. A field you omit is simply empty.

**Records.** One record per (paper, extractor), identified by a pseudonymous label of 1-32
lowercase letters, digits, `.`, `_` or `-` (`default` is reserved, as in screening). Each
`PUT .../records/{document_id}` replaces that extractor's confirmed values and increments
`revision`; `expected_revision` (0 for a new record) prevents lost updates. `status` is
`draft` or `complete`. At most 8 extractors can record one paper.

**Provenance.** Confirmed values carry `origin`: `human` (typed by the extractor) or
`llm_suggestion` with `accepted_by` (a model suggestion a human accepted). Re-saving an
accepted value unchanged (same status, value, JSON type and quotes) keeps its provenance;
editing it makes it `human`.

**Event log.** Form versions, record creation/updates, generated suggestions, suggestion
reviews and consensus resolutions append audit entries (`GET .../events`): who, what,
revision and counts — never values or quotes. Extraction events are kept in their own table
because the run event log (`agent_events`) is the run history; nothing is written there.

## Quotes and offsets

A quote is `{"start": s, "end": e, "quote": q}`: a half-open span of **Unicode code
points** (Python string indices) of the paper's stored text, and the exact text it selects.
The server checks `text[s:e] == q` with no trimming, case folding, Unicode normalization or
search, exactly like [frozen-evidence annotations](EVIDENCE_ANNOTATIONS_GUIDE.md):

- An emoji such as 🔬 is one code point; UTF-8 byte or UTF-16 offsets are rejected.
- Combining marks count separately: `e` + U+0301 is two code points, and a precomposed
  `é` (NFC) never matches the decomposed text (or vice versa).
- CR/LF counts as two code points; a quote with `\n` where the text has `\r\n` is rejected.
- Repeated text needs the offsets of the occurrence you mean.

Each record pins `source_text_sha256`, the SHA-256 of the exact UTF-8 stored text it was
verified against, and every write must send the current digest
(`409 extraction_source_changed` otherwise — read `GET .../sources/{document_id}` again).
Reads re-verify every saved quote while the digest still matches; if a re-import changed the
paper's text, the record is reported with `source_current: false` and its quotes are never
silently re-anchored. Re-save the record against the new text to move it.

## Model suggestions

`POST .../suggestions/{document_id}` with
`{"extractor": "alice", "form_version": 1, "expected_revision": 0, "task_type": "reasoning"}`
asks the routed model to fill your draft. The request goes through the existing
[multi-LLM router](PROVIDER_MODELS_GUIDE.md): `task_type` (`reasoning` by default, or
`speed`, `cost`, `default`) picks the provider as for research runs — for example GPT-6.2
Sol, Claude Opus 5.5, Gemini 4 Neon or Kimi K3.1 Pro when their keys are configured. The
prompt lists every field (key, type, unit, options, label, instructions) and asks for one
JSON object `{"values": {"<key>": {"status", "value", "quotes": [{"quote", "start", "end"}]}}}`.
The context is the paper's stored text (its first 60,000 characters), so offsets refer to
the same text the server verifies.

Verification, per answer:

| Situation | Result |
| --- | --- |
| Field key not in the form | dropped: `unknown_field` |
| Field already confirmed in your record | dropped: `already_confirmed` (human work is never overwritten) |
| Value has the wrong type or an unknown status | dropped: `invalid_value` |
| Quote matches at the given offsets | kept |
| Offsets wrong or missing, quote occurs exactly once | kept at that occurrence |
| Quote does not occur verbatim | quote dropped: `quote_not_found` (with a 200-character preview) |
| Quote occurs more than once without correct offsets | quote dropped: `quote_ambiguous` |
| More than 5 quotes for one answer | dropped before any search: `invalid_value` |
| `not_reported` with a non-null value | dropped: `invalid_value` |
| `not_reported` while the context was truncated (paper longer than 60,000 characters) | dropped: `context_truncated` — the model saw only a prefix |
| A reported value with no verified quote left | dropped: `no_verified_quote` |
| `not_reported` | kept (quotes optional) |

A response with more answers than the form has fields is rejected as a whole
(`502 extraction_suggestion_invalid_output`). The response (`SuggestionReport`) contains
your record, `suggested_fields`, every `dropped` item (never truncated; at most 240), the `provider`/`model_name` the router reports, and `context_characters` /
`context_truncated`. Kept answers are stored in the record's `suggestions` map as
**pending**: they are not values, the record stays a `draft`, `complete` is refused
(`409 extraction_suggestions_pending`) and they never enter comparisons, consensus or the
evidence table. Generating suggestions again replaces the pending set.

Review them with `POST .../suggestion-reviews/{document_id}`:

```json
{"extractor": "alice", "expected_revision": 1, "accept": ["population", "sample_size"], "reject": ["design"]}
```

Accepted suggestions become confirmed values (`origin: llm_suggestion`,
`accepted_by: alice`) after their quotes are verified again; rejected ones are discarded.
Every record is verified in full (confirmed values and remaining suggestions) before any
write, so a corrupted saved quote fails with `409 invalid_extraction_record` instead of
being copied into a new revision.
Saving your own value for a field (`PUT .../records/...`) also discards its pending
suggestion. Suggestions are refused for `complete` records
(`409 extraction_record_complete`; save as draft first), for records saved on an older form
version (`409 extraction_form_version_stale`; re-save the draft with the current version
first) and when the stored text changed. Reviewing pending suggestions also requires the
record to be on the current form version. Pending suggestions are discarded whenever you
re-save the record on another form version or against a changed text, because they were
verified against the old ones. Parsing and quote search run off the event loop.

**Provider output budgets.** The whole form is answered in one request. Provider adapters
cap the response size (the Anthropic adapter requests at most 4,096 output tokens,
thinking included, for `claude-sonnet-5-6` and 1,024 for other Claude models), so very large forms or long quotes can be cut off; the request then fails with
`502` and stores nothing. Keep instructions short, split a large form into smaller
versions, or route `task_type` to a provider with a larger output budget. Batching fields
across several model calls is on the roadmap.

**Offline by default.** Without provider keys the router uses the deterministic fake
adapter, which does not produce extraction JSON: the request fails with
`502 extraction_suggestion_invalid_output` and nothing is stored. Provider errors are
`502 extraction_suggestion_provider_error`, a 120-second timeout is
`504 extraction_suggestion_timeout`; both store nothing. Tests and the demo register a
scripted offline adapter through `ModelRouter`, so no network is used.

## Double extraction and consensus

Each extractor saves their own record. `GET .../records/{document_id}?extractor=alice`
returns only Alice's record. `GET .../comparisons/{document_id}` stays
`409 extraction_comparison_hidden` until **at least two extractors have records for the
paper and every started record is `complete`** — a third extractor's draft keeps it blind
too. Complete records on different form versions are `409 extraction_form_versions_differ`,
and complete records pinned to different stored texts (the paper was re-imported between
two extractions) are `409 extraction_sources_differ` until everyone re-saves against the
current text: answers to different texts are never reported as agreement.

Once visible, the comparison lists, per form field, every extractor's answer and
`agree`/`disagree`. Answers agree when both are empty, or have the same status and equal
values (numbers compare numerically, so `120` equals `120.0`; text and enum values compare
exactly). **Quotes never decide agreement**: two extractors may cite different passages for
the same value. From the demo:

```json
{"form_version": 1, "basis": [{"extractor": "alice", "revision": 3}, {"extractor": "bob", "revision": 2}],
 "agreements": 4, "disagreements": 1, "consensus_status": "none", "source_current": true}
```

A named reviewer resolves every disagreeing field with `PUT .../consensus/{document_id}`,
echoing the basis they compared:

```json
{"resolver": "lead", "expected_revision": 0,
 "basis": [{"extractor": "alice", "revision": 3}, {"extractor": "bob", "revision": 2}],
 "choices": {"sample_size": {"adopt": "alice"}},
 "rationale": "The methods report 120 randomised participants."}
```

A choice either `adopt`s one basis extractor's answer (including an empty one) or gives a
new `value` with verified quotes. Choices must cover exactly the disagreeing fields
(`422 invalid_extraction_consensus`); a changed basis is `409 extraction_basis_changed`, a
stale `expected_revision` is `409 extraction_consensus_revision_conflict`, a paper whose
fields all agree is `409 extraction_no_disagreement`, and records on an older form version
must be re-saved first (`409 extraction_form_version_stale`). Saved record and consensus
quotes are re-verified whenever their pinned digest still names the stored text; a
mismatch fails closed with `409 invalid_extraction_record`. The consensus stores the final values
(agreed answers plus the choices), the resolver, rationale and basis. If any basis record
later changes, the consensus becomes `outdated` and the paper is compared again — exactly
like dual-reviewer screening resolutions. The resolver may be one of the extractors.

Paper statuses (`GET .../overview`):

| `extraction_status` | Meaning | Evidence table values |
| --- | --- | --- |
| `not_started` | no records | none |
| `draft` | at least one started record is a draft (comparison blind) | none |
| `awaiting_extractors` | fewer complete records than the form's `required_extractors` (comparison blind) | none |
| `single_complete` | exactly one record, complete | that record (`single_extraction`) |
| `agreed` | two or more complete records, every field agrees | the first extractor's answers (`agreement`) |
| `conflict` | disagreements without a current consensus | none |
| `resolved` | a current consensus | the consensus (`consensus`) |
| `form_version_mismatch` | complete records on different form versions | none |
| `source_mismatch` | complete records pinned to different stored texts | none |

The overview shows progress (status, revision, form version, numbers of confirmed values
and pending suggestions) but never anyone's values.

## Evidence table

`GET .../evidence-table?collection_revision=N[&scope=included|all][&form_version=V][&format=json|csv]`
exports one row per paper of the exact collection revision:

- `scope=included` (default) keeps papers included by screening; `scope=all` keeps every
  member and reports `included: false` for the rest.
- A paper is **included** when its team outcome is include — an agreement of independent
  reviewers or a current resolution in [dual-reviewer screening](DUAL_REVIEWER_SCREENING_GUIDE.md)
  — or, for single-reviewer screening, when its only current decision is the unlabeled
  `default` decision and it is include. `screening_status` shows the team status
  (`single_review`, `agreed`, `resolved`, `conflict`, ...).
- While blind dual screening is on and named reviewers have decided, team inclusion is
  hidden, so the export is refused (`409 screening_blind_mode_on`).
- Columns follow one form version (default: latest). Papers whose final values use another
  version get `extraction_status: other_form_version` and no values.

The CSV has fixed columns `schema_version`, `csv_text_encoding`, `collection_id`,
`collection_name`, `collection_revision`, `form_version`, `scope`, `document_id`, `title`,
`title_truncated`, `included`, `screening_status`, `extraction_status`, `value_source`,
`extractors`, `consensus_by`, `source_current`, `source_text_sha256` (the digest pinned by
the consensus or records the row's values come from, so offsets stay traceable after the
corpus changes), then three columns per field:
`value__<key>`, `status__<key>` (`reported`, `not_reported` or `missing`) and
`quotes__<key>` (`[start:end] quote` joined by ` | `). As in the
[screening exports](SCREENING_EXPORT_GUIDE.md), every text cell is prefixed with an
apostrophe (`csv_text_encoding: apostrophe-prefix-v1`), so a value such as
`=HYPERLINK("http://evil.invalid")` stays inert text in spreadsheets; numbers and booleans
are written plainly. JSON exports carry the full form, rows and quote objects. Both are
complete or refused: more than 4,194,304 bytes is `413 evidence_table_too_large`.

## API reference

All routes are under `/collections/{collection_id}/extraction`; `{document_id}` is the
URL-encoded exact ID of a current collection member (IDs may contain `/` or even NUL, as
in the corpus: encode them as `%2F` and `%00`). Unknown or repeated query parameters, any
query parameter on a write, non-decimal integers, NUL bytes in the query, unknown body
fields and wrong JSON types fail with `422 invalid_extraction_request` without echoing
input; unsupported methods are `405 extraction_method_not_allowed` with an `Allow` header
listing every method of that resource (`GET, PUT` for `/form` and `/records/...`).

| Method and path | Body / query | Returns |
| --- | --- | --- |
| `GET /form` | `version` (optional) | `ExtractionForm` (latest or exact version) |
| `PUT /form` | `name`, `fields`, `expected_version`, `changed_by` | the new `ExtractionForm` version |
| `GET /sources/{document_id}` | — | `ExtractionSource`: `title`, `text`, `characters`, `text_sha256` |
| `GET /records/{document_id}` | `extractor` (required) | `ExtractionRecordView`: your `record` and `source_current` |
| `PUT /records/{document_id}` | `extractor`, `form_version`, `expected_revision`, `source_text_sha256`, `status`, `values` | the saved `ExtractionRecordView` |
| `POST /suggestions/{document_id}` | `extractor`, `form_version`, `expected_revision`, `task_type` | `SuggestionReport` |
| `POST /suggestion-reviews/{document_id}` | `extractor`, `expected_revision`, `accept`, `reject` | the updated `ExtractionRecordView` |
| `GET /comparisons/{document_id}` | — | `ExtractionComparison` once unblinded |
| `PUT /consensus/{document_id}` | `resolver`, `expected_revision`, `basis`, `choices`, `rationale` | `ConsensusResolution` |
| `GET /overview` | `collection_revision` (required) | `ExtractionOverview`: form, counts and per-paper progress |
| `GET /evidence-table` | `collection_revision` (required), `scope`, `form_version`, `format` | JSON or CSV attachment |
| `GET /events` | `limit` (1-200, default 50), `cursor` | newest-first `ExtractionEventPage` with `next_cursor` |

Errors (`{"detail": {"code", "message"}}`):

| Status | Codes |
| --- | --- |
| 404 | `collection_not_found`, `extraction_form_not_found`, `extraction_record_not_found` |
| 409 | `collection_revision_conflict`, `collection_documents_missing`, `extraction_form_version_conflict`, `extraction_form_unchanged`, `extraction_form_version_stale`, `extraction_revision_conflict`, `extraction_source_changed`, `extraction_suggestions_pending`, `extraction_record_complete`, `extraction_extractor_limit`, `extraction_comparison_hidden`, `extraction_form_versions_differ`, `extraction_sources_differ`, `extraction_no_disagreement`, `extraction_basis_changed`, `extraction_consensus_revision_conflict`, `screening_blind_mode_on`, `extraction_source_too_large`, `invalid_extraction_source`, `invalid_extraction_record` |
| 413 | `extraction_record_too_large`, `evidence_table_too_large`, `extraction_records_too_large` |
| 422 | `invalid_extraction_request`, `extraction_document_not_member`, `invalid_extraction_value`, `invalid_extraction_quote`, `extraction_required_missing`, `extraction_suggestion_not_pending`, `invalid_extraction_consensus` |
| 502 | `extraction_suggestion_invalid_output`, `extraction_suggestion_provider_error` |
| 503 | `collection_storage_error`, `screening_storage_unavailable`, `extraction_storage_unavailable` |
| 504 | `extraction_suggestion_timeout` |

## Python

The container exposes the same store the API uses; downloads are byte-identical.

```python
from agent.extraction_suggestions import suggest_values
from api.dependencies import create_container
from storage.data_extraction import ExtractionFormSubmission, RecordSubmission

container = create_container()
store = container.data_extraction
form = store.save_form(
    collection_id,
    ExtractionFormSubmission.model_validate(
        {
            "name": "PICO",
            "changed_by": "lead",
            "expected_version": 0,
            "fields": [
                {
                    "key": "sample_size",
                    "label": "Randomised participants",
                    "type": "integer",
                    "required": True,
                    "unit": "participants",
                }
            ],
        }
    ),
)
source = store.source(collection_id, document_id)
start = source.text.index("n = 120")
view = store.save_record(
    collection_id,
    document_id,
    RecordSubmission.model_validate(
        {
            "extractor": "alice",
            "form_version": form.version,
            "expected_revision": 0,
            "source_text_sha256": source.text_sha256,
            "status": "complete",
            "values": {
                "sample_size": {
                    "status": "reported",
                    "value": 120,
                    "quotes": [{"start": start, "end": start + 7, "quote": "n = 120"}],
                }
            },
        }
    ),
)
# Inside an async function: pending suggestions for another paper's new draft record.
report = await suggest_values(
    store,
    container.llm,
    collection_id,
    other_document_id,
    extractor="alice",
    form_version=1,
    expected_revision=0,
)
download = store.export_evidence_table(collection_id, collection_revision=1, format="csv")
open(download.filename, "xb").write(download.content)
```

Storage errors raise `storage.paper_collections.CollectionError` with `code`,
`status_code` and a message; invalid inputs raise Pydantic `ValidationError`.

## Browser pages

Open a collection from `/explore/collections` and follow **Extract data from included
studies**, or go to
`/explore/collections/extraction?collection_id=...&collection_revision=...`. The read-only
page shows the form version and fields, per-status counts, each paper's inclusion,
extraction status and every extractor's progress (never values), evidence-table download
links (included or all, CSV or JSON) and the 20 most recent audit events. Each paper links
to `/explore/collections/extraction/paper`, which shows the extractor named in
`extractor=` (their values with highlighted quote offsets and pending suggestions) and the
field-by-field comparison and consensus only once the comparison is unblinded, all read
in one revision-checked snapshot that loads extraction data for that paper only. When the paper's stored text changed after a record was
saved, the page says so before showing any quotes. Values and quotes are shown as literal
text that keeps line breaks and repeated spaces (agreement compares text exactly). Every
stored string is HTML-escaped and IDs are shown JSON-escaped; no scripts, external resources or writes are involved.
Records, suggestions and consensus are written through the JSON API or Python.

## Limits

| Bound | Value |
| --- | --- |
| Fields per form | 1-40 |
| Field key / label / instructions / unit / option | 40 / 120 / 1000 / 32 / 80 characters |
| Enum options | 2-30 |
| Text value | 2000 characters |
| Quotes per value / quote length | 5 / 1000 code points |
| Stored paper text verified | 1,000,000 characters (`409 extraction_source_too_large` above) |
| Text sent to a model | first 60,000 characters |
| Model response parsed | 262,144 characters |
| Extractors per paper | 8 |
| Saved record or consensus | 262,144 characters of JSON (`413` above) |
| Evidence table | 4,194,304 bytes; a collection holds at most 100 papers |
| Saved records or consensus read at once | 16,777,216 characters (`413 extraction_records_too_large`) |
| Model answers per response / drop report | one per form field / 240 entries |
| Event page | 1-200 events |

## How it interacts with existing features

- **Collections.** Extraction is scoped to a saved collection; any current member can be
  extracted (so teams can pilot a form), while the evidence table defaults to included
  papers. The overview and evidence table are bound to an exact `collection_revision`
  (`409 collection_revision_conflict` when membership changed). Records of papers later
  removed from the collection are kept but not listed.
- **Screening.** Inclusion is read from single-reviewer and dual-reviewer screening in the
  same transaction as the export; extraction never records or changes a screening decision.
  Blind dual screening keeps team inclusion hidden (see [Evidence table](#evidence-table)).
- **Reference import and corpus changes.** Imported abstracts are the stored text quotes
  refer to. Re-ingesting a paper with different text changes its SHA-256, so its records
  report `source_current: false` and must be re-saved before suggestions or consensus.
- **Model routing.** Suggestions reuse `container.llm` (the same `RoutingLLMAdapter` as
  research runs) without new settings. They never create runs or `agent_events` rows.
- **Annotations.** Quote verification follows the same code-point contract as
  [frozen-evidence annotations](EVIDENCE_ANNOTATIONS_GUIDE.md), but extraction quotes refer
  to the current stored paper text pinned by digest, not to a saved run's frozen evidence.

## Storage and migration

Four additive SQLite tables are created at startup in the corpus database:
`data_extraction_forms` (one row per form version), `data_extraction_records` (current
record per paper and extractor), `data_extraction_consensus` (current consensus per paper)
and `data_extraction_events` (append-only audit). Records are validated JSON; invalid or
inconsistent saved rows — including answers that no longer fit the form version they were
saved with, or a consensus whose pinned digest differs from its basis records — fail closed
with `409 invalid_extraction_record` and nothing is repaired. No existing table is altered, backfilled or rewritten; deleting the four tables
removes the feature's data only. There are no new settings, environment variables or
dependencies.

## Safety and privacy

- **Humans decide.** Model answers are suggestions with verified quotes; they never
  complete a record, never count as agreement and never enter the evidence table unless a
  named extractor accepts them. Consensus always names its resolver and rationale.
- **No hallucinated evidence.** A quote that is not verbatim at known offsets is never
  stored; dropped quotes are reported to the caller (truncated) but not saved.
- **Research use only.** Extracted values are human transcriptions of what a paper
  reports, not verified findings; extraction calculates no effect sizes and makes no
  risk-of-bias judgement.
- **Data handling.** Paper text is sent to a model provider only when you request
  suggestions with provider keys configured; with the default offline setup nothing leaves
  the machine. The audit log stores labels, counts and field keys, never values or quotes;
  logs record only stable error codes. Use pseudonymous extractor labels, keep the service
  on loopback (there is no built-in authentication) and treat exports as sensitive.
- **Spreadsheet safety.** CSV text cells are apostrophe-prefixed so formulas never run;
  the browser pages escape every stored string and run no scripts.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `422 invalid_extraction_quote` | Offsets are Unicode code points of the stored text from `GET .../sources/...`; check emoji, combining marks, CR/LF and which occurrence you mean. Copy the quote from the source, do not retype it. |
| `409 extraction_source_changed` | The paper's text changed (or your digest is stale). Read `GET .../sources/...` again, re-check quotes and send the new `text_sha256`. |
| `409 extraction_form_version_stale` | The form has a newer version. Read `GET .../form` and save with its `version`. |
| `409 extraction_revision_conflict` | Someone (or another tab) saved first. Read your record and resend with its `revision`. |
| `409 extraction_suggestions_pending` | Accept, reject or replace every pending suggestion before marking the record complete. |
| `409 extraction_comparison_hidden` | Wait until every extractor who started this paper marks their record complete. |
| `409 extraction_sources_differ` | The paper was re-imported between extractions. Every extractor re-saves against the current text (`GET .../sources/...`), then compare again. |
| `502 extraction_suggestion_invalid_output` | The routed model returned no JSON object. Without provider keys the offline fake adapter cannot suggest values; configure a provider or extract manually. |
| `409 screening_blind_mode_on` on export | Finish blind screening and unblind it through the screening protocol, then export. |
| Evidence table is empty | No included papers at that revision, or none has a complete extraction yet; try `scope=all` and check `extraction_status`. |

## FAQ

**Can I extract papers that are not included yet?** Yes, any current member; only the
evidence table filters by inclusion.

**Do I need two extractors?** No. A single complete record is exported with
`value_source: single_extraction`. Double extraction is recommended by the Cochrane
Handbook for key data, and the status makes single extraction visible.

**Why must every value have a quote?** So every number in the table can be traced to the
exact words of the paper, and so model suggestions can be verified mechanically.
`not_reported` needs no quote.

**What if the paper reports a value in a table or figure?** Quote the stored text that
contains it. Text that is not in the stored paper (for example a figure you digitised) is
out of scope; record it in your own notes.

**Can the model see other extractors' answers?** No. The prompt contains the form and the
paper text only.

**Which model is used?** Whatever the router selects for `task_type` with your configured
keys (see the [provider guide](PROVIDER_MODELS_GUIDE.md)); the report records
`provider` and `model_name`.

## Limitations and roadmap

- No repeating groups (arms, outcomes, timepoints) or nested tables yet; model them as
  separate fields for now.
- No unit conversion. [Meta-analysis](META_ANALYSIS_GUIDE.md) and
  [risk of bias](RISK_OF_BIAS_GUIDE.md) are separate features.
- Quotes must come from the stored text; there is no PDF layout, table or figure
  extraction.
- The browser pages are read-only; a native form for recording values and consensus is a
  natural next step.
- Records keep the current revision plus audit events, not every past value; the audit log
  records who changed what, not the old values.
- Agreement is exact (after numeric equality); there is no tolerance for near-equal numbers
  or free-text similarity.

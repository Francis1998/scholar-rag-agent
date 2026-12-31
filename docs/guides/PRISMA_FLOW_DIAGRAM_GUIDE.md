# PRISMA 2020 flow diagram from your import and screening records

A systematic review has to report how records flowed from the searches to the included
studies: the PRISMA 2020 flow diagram (PRISMA 2020 item 16a). This feature draws that
diagram for a paper collection **from the records this repository already keeps**, fully
offline and without a model:

- **Identification** from saved [reference-import](REFERENCE_IMPORT_GUIDE.md) records:
  records read from each uploaded file (one source line per file), duplicates found within
  an import and against existing members, and records the import skipped.
- **Screening** from saved human decisions at one exact collection revision, counting
  **resolved decisions only**: a single reviewer's current include/exclude decisions, or,
  once [named reviewers](DUAL_REVIEWER_SCREENING_GUIDE.md) exist, final team outcomes
  (current resolutions, then agreement). While blind mode is on, screening outcomes are
  withheld.
- **Full-text boxes** pass through from that one recorded screening stage until you supply
  counts. Every supplied count is labelled **user-supplied** in every output, and the
  arithmetic is checked: inconsistent counts fail with HTTP 422 and an explanation.

Outputs: a standalone **SVG** in the PRISMA 2020 layout, a **Mermaid** flowchart,
**Markdown** tables, **JSON** with full provenance (import IDs, member IDs and the decision
behind every screened record) and the **PRISMA2020 CSV template** for the PRISMA2020 R
package and Shiny app. Every output except the CSV names the collection revision and a
SHA-256 digest of the flow data.

[![Executed offline demo: RIS + CSL-JSON import with an overlapping paper, screening with reasons and the rendered PRISMA 2020 diagram](../assets/prisma-flow.png)](../assets/prisma-flow.gif)

The still links to a six-frame GIF: four frames of **measured output from an executed
offline demo** (the real JSON API and browser page on synthetic files) and two frames of the
demo's own SVG rendered by a browser. It is an illustration, not a screen recording; the
[measured transcript](../assets/prisma-flow.txt) is the text alternative.

![PRISMA 2020 flow diagram rendered by this repository for the synthetic demo collection](../assets/prisma-flow-diagram.svg)

That diagram is the demo's real SVG download, byte for byte
([with labelled full-text counts](../assets/prisma-flow-diagram-overrides.svg)). A test
reruns the demo and fails if either file differs.

## Contents

- [Why this closes a reporting gap](#why-this-closes-a-reporting-gap)
- [Prerequisites](#prerequisites)
- [Quickstart: offline demo](#quickstart-offline-demo)
- [How each box is counted](#how-each-box-is-counted)
- [Supplying counts: overrides](#supplying-counts-overrides)
- [Consistency checks](#consistency-checks)
- [API reference](#api-reference)
- [Browser page](#browser-page)
- [Python](#python)
- [Output formats](#output-formats)
- [Worked example with real output](#worked-example-with-real-output)
- [Provenance and the flow digest](#provenance-and-the-flow-digest)
- [How it interacts with other features](#how-it-interacts-with-other-features)
- [Safety and privacy](#safety-and-privacy)
- [Limits](#limits)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Limitations and roadmap](#limitations-and-roadmap)
- [References](#references)

## Why this closes a reporting gap

Before this feature the [screening progress report](SCREENING_REPORT_GUIDE.md) stated that it
was not a PRISMA flow diagram, and the [reference-import guide](REFERENCE_IMPORT_GUIDE.md)
listed that import counts were not merged into one. Reviewers had to copy numbers from
several downloads into an external generator by hand.

| Project | PRISMA flow output | How counts are obtained | What we take from it |
| --- | --- | --- | --- |
| [PRISMA 2020 statement and templates](https://www.prisma-statement.org/prisma-2020-flow-diagram) ([Page et al., BMJ 2021;372:n71](https://www.bmj.com/content/372/bmj.n71)) | Word templates for new and updated reviews, with and without "other methods" | Filled in by hand | The box wording, the "databases and registers only" layout for new reviews, item 16a |
| [PRISMA2020 R package and Shiny app](https://github.com/prisma-flowdiagram/PRISMA2020) (Haddaway et al., Campbell Systematic Reviews 2022) | Interactive SVG/HTML, PDF, PNG | A CSV template of box counts, typed by the user | We export that exact CSV template so the counts open in the app |
| [Covidence](https://support.covidence.org/help/export-prisma) | PRISMA flowchart on the review summary | Automatic from imports (duplicates), screening stages and full-text exclusion reasons | Automatic counts from recorded imports and decisions |
| [Rayyan](https://help.rayyan.ai/hc/en-us/articles/45959279429649-How-to-Create-a-PRISMA-Flow-Diagram-in-Rayyan) | PRISMA 2020 diagram (paid plans) | Some fields automatic, others entered manually | Clearly separating recorded from user-entered counts |
| [ASReview](https://github.com/asreview/asreview) | None | Screening only (active learning) | We already cover prioritisation; the flow diagram was the gap |
| **This repository** | SVG, Mermaid, Markdown, JSON, PRISMA2020 CSV, API and browser page | Recorded imports and resolved decisions, plus labelled user counts with arithmetic checks | Offline, deterministic, provenance for every count |

What we deliberately left out (see [Limitations and roadmap](#limitations-and-roadmap)):
the "identification via other methods" column, updated-review boxes (previous studies; the
[search update report](SEARCH_UPDATE_GUIDE.md#counts-for-the-prisma-2020-diagram) gives those counts),
the meta-analysis box, and recorded full-text screening (one screening stage is recorded).

## Prerequisites

- A paper collection. Identification counts come from reference imports into that
  collection; members added any other way are listed as their own sources.
- Screening decisions recorded through the [paper screening](PAPER_SCREENING_GUIDE.md)
  workbench, or [named reviewers](DUAL_REVIEWER_SCREENING_GUIDE.md) with blind mode off.
- The collection's current revision number (shown on its page and in every API response).
- No API key, network or model: the builder is pure Python over SQLite reads.

## Quickstart: offline demo

```bash
python -m scripts.demo_prisma_flow --output-dir /tmp/prisma-flow-demo
```

The demo creates a temporary database, imports `pubmed-search.ris` (four records, one
without a title) and `zotero-library.json` (four records, one the same paper as the first
RIS record by DOI) through `POST /collections/imports/preview` and `POST /collections/imports`,
records six screening decisions with reasons, downloads the flow in every format with and
without full-text counts, opens the browser page and deletes the database. Network, model,
retrieval and event-log calls are guarded and must stay at zero. It refuses to overwrite an
existing output directory. The printed transcript is the [measured transcript](../assets/prisma-flow.txt).

Against your own running app (see [QUICKSTART](../../QUICKSTART.md)):

```bash
COLLECTION=col_...   # from GET /collections
REVISION=1           # the collection's current revision
curl -s "http://127.0.0.1:8000/collections/$COLLECTION/prisma-flow?collection_revision=$REVISION&format=svg" \
  -o prisma-flow.svg
curl -s -G "http://127.0.0.1:8000/collections/$COLLECTION/prisma-flow" \
  --data-urlencode "collection_revision=$REVISION" --data-urlencode "format=markdown" \
  --data-urlencode 'overrides={"reports_not_retrieved": 1, "reports_excluded": [{"reason": "No objective sleep measure", "count": 1}]}'
```

Or open the collection in the browser explorer and follow **PRISMA 2020 flow diagram:
counts, provenance and optional full-text counts**.

## How each box is counted

All counts are read in **one database transaction** at the exact `collection_revision` you
pass, so membership, import records and decisions describe the same moment. A different
current revision fails with `409 collection_revision_conflict`.

| PRISMA 2020 box | Source | Basis |
| --- | --- | --- |
| Records identified from databases / registers | `records_read` of every file in every saved import into this collection (one line per file, labelled `file name (FORMAT)`), plus current members without an import record, grouped by their corpus `source_type` | recorded |
| Duplicate records removed | `duplicates_in_import` + `duplicates_in_collection` of every import | recorded |
| Records marked as ineligible by automation tools | Always 0: this repository never removes records automatically (priority order and stopping rules never decide) | recorded |
| Records removed for other reasons | Records the import skipped (by reason code, for example `missing_title`) + imported papers no longer in the collection | recorded |
| Records screened | Members with a **resolved** screening decision | recorded |
| Records excluded | Members whose resolved decision is exclude, grouped by exact reason | recorded |
| Records awaiting a screening decision | Members without a resolved decision (only drawn when nonzero; not a PRISMA box) | recorded |
| Reports sought for retrieval | Records screened − records excluded (the records included at screening) | derived † |
| Reports not retrieved | 0 unless you supply it | derived † / user-supplied ‡ |
| Reports assessed for eligibility | Reports sought − reports not retrieved | derived † |
| Reports excluded (with reasons) | 0 unless you supply reasons and counts | derived † / user-supplied ‡ |
| Reports of included studies | Reports assessed − reports excluded | derived † |
| Studies included in review | Reports of included studies unless you supply it (several reports of one study) | derived † / user-supplied ‡ |

### Identification and removal

Each uploaded file is one source line, so a PubMed export and a Zotero library appear
separately. Rename a source (for example to "PubMed") or mark it as a register with an
[override](#supplying-counts-overrides); the recorded file name stays in the JSON as
`recorded_label`. Members added through the collection builder or editor instead of an
import have no import record: they appear as `direct:<source_type>` sources such as
`Collection members added without an import record (source: pubmed)`, so the identification
arithmetic still balances. A paper imported, removed from the collection and imported again
counts once as screened and once as "imported, then removed from the collection".

Collection edits are not time-stamped per member, and every membership edit makes earlier
decisions stale, so imported papers that are no longer members count as removed before
screening **at the current revision**, with a note saying so. When a saved decision shows
that such a paper was screened before its removal (decisions can only be recorded for
members), it is listed separately as "imported, screened at an earlier revision, then
removed from the collection" and a second note gives the count; its decisions stay in
screening history and are not counted as screened. Named reviewers' decisions and
resolutions are only consulted for this once blind mode is off.

Imported include/exclude labels (for example ASReview label columns) are never counted as
decisions, exactly as in the import itself.

### Screening: resolved decisions only

| Collection state | Records screened / excluded count | Awaiting a decision |
| --- | --- | --- |
| No named reviewers (one unlabeled reviewer) | Current `include` / `exclude` decisions at this revision; the exclusion reason is the decision's reason | `unscreened`, `unsure`, `stale` |
| Named reviewers, blind mode **off** | Final team outcomes: a current resolution first (its rationale is the exclusion reason), then agreement of two or more current independent decisions | `unscreened`, `stale`, `single_review`, `agreed_unsure`, `conflict` |
| Named reviewers, blind mode **on** (the default) | **Withheld**: no decision, conflict, resolution or count derived from them is read into the flow | Withheld |

Agreed excludes whose reviewers gave different reasons are grouped under "No single
recorded reason (independent reviewers gave different reasons)". Individual reviewer
decisions are never counted on their own; this matches the
[agreement report and final-decision export](DUAL_REVIEWER_SCREENING_GUIDE.md#prisma-style-counts-and-the-progress-report).

Every collection edit, including an import into an existing collection, increments the
revision and makes earlier decisions **stale**. Import every search first, then screen.

### Full-text boxes: one recorded stage

This repository records one screening stage per collection. It is mapped to PRISMA's
"Records screened" and "Records excluded" (title and abstract screening). Without overrides
the full-text boxes pass through: every record included at screening is a report sought,
assessed and included. They are drawn with a **dashed border and a dagger (†)** so nobody
mistakes them for a recorded full-text stage. If you assess full texts, supply
`reports_not_retrieved`, `reports_excluded` (reasons with counts) and, when several reports
describe one study, `studies_included`.

### Records awaiting a decision

While some members lack a resolved decision, a dotted box "Records awaiting a screening
decision" is drawn beside "Records screened" with the breakdown by status. It is a status
note without an arrow, because those records never reached "Records screened". The JSON
reports `"complete": false`, a note says screening is incomplete, and the PRISMA2020 CSV is
refused (`409 prisma_screening_incomplete`) because its template has no such box. PRISMA
diagrams are normally reported once screening is complete.

## Supplying counts: overrides

Pass one JSON object as the `overrides` query parameter (API) or in the browser form. Every
field is optional; unknown fields, duplicate JSON keys, non-integers, booleans, NaN and
negative numbers fail with `422 invalid_prisma_overrides`.

```json
{
  "sources": {
    "imp_<32 hex>:1": {"label": "PubMed", "kind": "database", "records": 412},
    "direct:pubmed": {"kind": "register"}
  },
  "duplicates_removed": 25,
  "automation_excluded": 40,
  "other_removed": 3,
  "reports_not_retrieved": 2,
  "reports_excluded": [
    {"reason": "Wrong outcome", "count": 4},
    {"reason": "Conference abstract only", "count": 1}
  ],
  "studies_included": 9
}
```

| Field | Type and bounds | Replaces |
| --- | --- | --- |
| `sources` | Object keyed by a `sources[].key` from this diagram (`imp_<id>:<file>` or `direct:<source>`), at most 64; each value needs at least one of `label` (one line, 1-200 characters), `kind` (`database` or `register`), `records` (0-100000000) | The source's label, its kind (default `database`) or its records identified, for example the search hit count when records were removed before export |
| `duplicates_removed` | Integer 0-100000000 | Recorded duplicates, for example to add duplicates removed in a reference manager before import |
| `automation_excluded` | Integer 0-100000000 | Recorded 0 |
| `other_removed` | Integer 0-100000000 | Recorded skipped and removed records |
| `reports_not_retrieved` | Integer 0-100000000 | Derived 0 |
| `reports_excluded` | List of at most 50 `{reason, count}` (reason one line of 1-200 characters, unique; count 1-100000000) | Derived: no full-text exclusions |
| `studies_included` | Integer 0-100000000 | Reports of included studies |

Recorded screening counts (records screened, excluded and awaiting) **cannot** be overridden.
Every supplied value is drawn with a **double dagger (‡)**, its JSON `basis` is
`user_supplied` and `replaced_count` keeps the value it replaced; the overrides themselves
are echoed under `overrides`. Removals before import usually need two overrides that keep
the arithmetic balanced: for example 40 records removed by an automation tool before export
means `automation_excluded: 40` **and** that source's `records` raised by 40.

While blind mode is on, full-text overrides fail with `409 screening_blind_mode_on`, because
there are no screening counts to check them against. Identification overrides still work.

## Consistency checks

Every flow carries its checks; a flow is only returned when all of them hold.

| Check | Equation | Fails when |
| --- | --- | --- |
| `identification` | records identified − (duplicates + automation + other reasons) = current members (records screened + awaiting) | Identification overrides do not balance |
| `retrieval` | reports sought − reports not retrieved = reports assessed (≥ 0) | More reports not retrieved than sought |
| `eligibility` | reports assessed − reports excluded = reports of included studies (≥ 0) | More reports excluded than assessed |
| `studies` | 1 ≤ studies included ≤ reports of included studies (0 when none); its `relation` is `<=`, every other check's is `=` | Too many or zero studies for the included reports |

Only the `identification` check applies while blind mode withholds screening outcomes.
Records screened − records excluded = reports sought holds by construction. A failure
returns `422 prisma_overrides_inconsistent` with the numbers, for example:

```json
{"detail": {"code": "prisma_overrides_inconsistent", "message": "These PRISMA counts are inconsistent, so nothing was drawn: reports not retrieved (9) exceeds reports sought for retrieval (3). Recorded counts cannot be overridden; change your overrides so that every equation holds."}}
```

## API reference

`GET /collections/{collection_id}/prisma-flow`

| Query parameter | Required | Values | Default |
| --- | --- | --- | --- |
| `collection_revision` | yes | The collection's current revision, a positive ASCII integer | - |
| `format` | no | `json`, `markdown`, `svg`, `mermaid`, `csv` | `json` |
| `overrides` | no | One JSON object, see [overrides](#supplying-counts-overrides) | none |

Each parameter may appear once; unknown or repeated parameters, NUL characters and query
strings over 65,536 bytes fail. The route is GET-only and never writes anything.

| Format | Media type | Download name |
| --- | --- | --- |
| `json` | `application/json` | `prisma-flow-<collection_id>-r<revision>.json` |
| `markdown` | `text/markdown; charset=utf-8` | `...md` |
| `svg` | `image/svg+xml` | `...svg` |
| `mermaid` | `text/plain; charset=utf-8` | `...mmd` |
| `csv` | `text/csv; charset=utf-8` | `...csv` |

Responses are attachments with `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`
and `Content-Security-Policy: default-src 'none'; sandbox`.

| Status | Code | Meaning |
| --- | --- | --- |
| 404 | `collection_not_found` | No collection with that exact ID |
| 405 | `prisma_flow_method_not_allowed` | Not GET (`Allow: GET`) |
| 409 | `collection_revision_conflict` | The collection changed; reread its revision |
| 409 | `screening_blind_mode_on` | Blind mode is on and you asked for `csv` or supplied full-text counts |
| 409 | `prisma_screening_incomplete` | You asked for `csv` while members still await a resolved decision |
| 409 | `invalid_reference_import_record`, `invalid_screening_record`, `invalid_reviewer_screening_record`, `invalid_prisma_inputs`, `collection_documents_missing` | Saved data is invalid or inconsistent; nothing is repaired |
| 413 | `prisma_import_history_too_large`, `prisma_flow_too_large` | Saved import records over their bounds (checked before any record is read), or a rendering over 1 MiB |
| 422 | `invalid_prisma_flow_request` | Invalid collection ID, revision, format or query parameters |
| 422 | `invalid_prisma_overrides` | Overrides are not valid JSON in the documented shape, name an unknown source or repeat a reason |
| 422 | `prisma_overrides_inconsistent` | A [consistency check](#consistency-checks) fails; the message has the numbers |
| 503 | `collection_storage_error`, `screening_storage_unavailable` | Storage unavailable; nothing is reported as drawn |

Error bodies use the collection contract: `{"detail": {"code": "...", "message": "..."}}`.
Messages never echo submitted overrides, labels or reasons.

## Browser page

`GET /explore/prisma-flow?collection_id=...&collection_revision=...` is linked from every
collection page (**PRISMA 2020 flow diagram: counts, provenance and optional full-text
counts**, next to the SVG and Markdown downloads) and from the unblinded team view. It
shows:

- the inline SVG (no scripts, styles or external resources, under the explorer's strict
  Content-Security-Policy);
- a table of every box with its count, basis and provenance summary;
- the source keys you can use in overrides;
- the consistency checks and the notes that explain the mapping;
- a GET form with an `overrides` text area (up to 16,384 characters) that redraws the page
  and its download links with your counts. Nothing is saved.

Invalid or inconsistent overrides (and full-text overrides refused in blind mode) show an
escaped explanation and a link that reopens the diagram without overrides; every failure
page also links back to the saved collections, so a stale revision or missing collection
never traps you in a retry of the same request.

## Python

```python
from storage.prisma_flow import PrismaOverrides, build_prisma_flow, read_prisma_inputs
from storage.prisma_render import export_prisma_flow, render_svg

inputs = read_prisma_inputs(container.paper_screening, collection_id, collection_revision=3)
flow = build_prisma_flow(inputs, PrismaOverrides(reports_not_retrieved=1))
print(flow.records_screened.count, flow.reports_assessed.count, flow.flow_sha256)
svg = render_svg(flow)

download = export_prisma_flow(
    container.paper_screening, collection_id, collection_revision=3, format="markdown"
)
open(download.filename, "wb").write(download.content)  # the same bytes as the API
```

`build_prisma_flow` is pure: it takes a `PrismaInputs` (collection, import records, member
`source_type` labels and resolved screening outcomes) and never touches files, models or the
network, so you can test it with hand-built inputs. `parse_overrides(text)` applies the
API's strict JSON rules.

## Output formats

| Format | Contents |
| --- | --- |
| SVG | 1000 px wide PRISMA 2020 layout: yellow "Identification of new studies via databases and registers" header, blue phase bars, main and side boxes, arrows, a legend, the collection name, ID and revision, the flow digest and the template citation. Generic system fonts, no scripts, styles, links or external resources. Text is XML-escaped; control and bidirectional-override characters become U+FFFD; lines wrap by conservative per-character width estimates (wide CJK and full-width glyphs count a full em), so text stays inside its box without font metrics; long labels are truncated and long lists end with "N more" lines (the full lists are in JSON and Markdown), which keep the ‡ mark when a summarised source was overridden. The SVG is one `role="img"` whose `<desc>` repeats every box's text for screen readers. |
| Mermaid | `flowchart TD` with Identification, Screening and Included subgraphs, the same box text and marks, dashed classes for derived and withheld boxes. Every character outside letters, digits and plain punctuation is a Mermaid entity code (`#60;` for `<`), so labels cannot break out of their quotes. |
| Markdown | Collection table, box counts with basis and replaced values, sources with keys, removal and exclusion reasons with member counts (whole reasons, line breaks shown as spaces; JSON keeps the exact text), consistency checks, notes and a Mermaid block that GitHub renders. User text is backslash-escaped and inert. |
| JSON | The full `PrismaFlow` model: every count with `count`, `basis` (`recorded`, `derived`, `user_supplied`, `withheld`), `replaced_count` and `provenance` (`import_ids`, `document_ids`, `decisions`); sources, reason groups, `removed_after_import`, checks, overrides, notes and `flow_sha256`. |
| CSV | The [PRISMA2020 package template](https://github.com/prisma-flowdiagram/PRISMA2020/blob/main/inst/extdata/PRISMA.csv) (columns `data,node,box,description,boxtext,tooltips,url,n`) with our `n` values: per-source lines such as `PubMed ‡, 412; Embase, 380` and `dbr_excluded` reasons. The `boxtext` the app draws carries † for derived and ‡ for user-supplied counts, and source or reason entries you supplied carry ‡, so the app's diagram keeps the labels. Upload it to the PRISMA2020 Shiny app. Because that template separates entries with `;` and `,` and the app draws each entry inside a single-quoted label, those separators inside labels and reasons become spaces, straight quotes become typographic quotes (`'` to `’`, `"` to `”`), backslashes become `/`, and a leading `=`, `+`, `-` or `@` becomes its full-width form (`＝`, `＋`, `－`, `＠`) so spreadsheets never read it as a formula; no apostrophe is added. Refused while blind mode withholds screening counts (`409 screening_blind_mode_on`) or while members await a decision (`409 prisma_screening_incomplete`). |

## Worked example with real output

The demo collection "Sleep and caffeine review" (revision 1) came from one import of two
files. Its recorded flow, copied from the demo's Markdown download:

| Phase | PRISMA box | n | Basis |
| --- | --- | ---: | --- |
| Identification | Records identified (`pubmed-search.ris` 4 + `zotero-library.json` 4) | 8 | recorded |
| Identification | Duplicate records removed (Zotero record 1 = RIS record 1 by DOI) | 1 | recorded |
| Identification | Records marked as ineligible by automation tools | 0 | recorded |
| Identification | Records removed for other reasons (`missing_title`) | 1 | recorded |
| Screening | Records screened | 6 | recorded |
| Screening | Records excluded | 3 | recorded |
| Screening | Reports sought for retrieval | 3 | derived † |
| Screening | Reports not retrieved | 0 | derived † |
| Screening | Reports assessed for eligibility | 3 | derived † |
| Screening | Reports excluded | 0 | derived † |
| Included | Studies included in review | 3 | derived † |
| Included | Reports of included studies | 3 | derived † |

Hand check: 8 − (1 + 0 + 1) = 6 members; 6 − 3 = 3 reports sought; 3 − 0 = 3 assessed;
3 − 0 = 3 included. The exclusion reasons, grouped by exact text in membership order:

```json
[
  {"reason": "Wrong population: shift or flight crews", "count": 2, "basis": "recorded",
   "document_ids": ["doc-ref-v1-c17a4dfda156367b", "doc-ref-v1-9ff3690a70b8a0cb"], "import_ids": []},
  {"reason": "Not a sleep outcome", "count": 1, "basis": "recorded",
   "document_ids": ["doc-ref-v1-fbe727779b884b0a"], "import_ids": []}
]
```

and the provenance of "Records excluded" names each decision (reviewer `default`, decision
revision 1):

```json
{"count": 3, "basis": "recorded", "replaced_count": null,
 "provenance": {"import_ids": [], "document_ids": ["doc-ref-v1-c17a4dfda156367b", "..."],
  "decisions": [{"document_id": "doc-ref-v1-c17a4dfda156367b",
                 "basis": "single_reviewer_decision", "reviewers": ["default"], "revisions": [1]}, "..."]}}
```

With the overrides `{"reports_not_retrieved": 1, "reports_excluded": [{"reason": "No
objective sleep measure", "count": 1}]}` plus two source labels, the demo's
[labelled diagram](../assets/prisma-flow-diagram-overrides.svg) shows reports not retrieved
1 ‡, reports assessed 2 †, reports excluded 1 ‡ ("No objective sleep measure (n = 1) ‡") and
1 study included †. `{"reports_not_retrieved": 9}` fails with `422
prisma_overrides_inconsistent` because only 3 reports were sought.

The start of the Mermaid download (GitHub renders it inside Markdown):

```text
flowchart TD
    subgraph identification_phase["Identification"]
        identified["Records identified from:<br/>· Databases (n = 8)<br/>· pubmed-search.ris (RIS) (n = 4)<br/>· zotero-library.json (CSL-JSON) (n = 4)<br/>· Registers (n = 0)"]
    ...
        sought["Reports sought for retrieval (n = 3)#8224;"]
```

## Provenance and the flow digest

- Every count has a `basis` and `provenance`: import IDs for identification and removal,
  member IDs for screening boxes, and for screened records the decision that made the
  outcome final (`single_reviewer_decision` with reviewer `default`, `team_agreement` with
  the agreeing reviewers, or `team_resolution` with the resolver) and its revision numbers.
- Sources keep the import ID, file index, file name, format, the uploaded file's SHA-256 and
  the IDs of papers that file added. Imports are ordered by the collection revision each one
  created (never by clock), so a re-imported paper is attributed to its latest import. Saved
  records with negative counts, repeated revisions or counts that do not partition each
  file's records, timestamps without a time zone, paper IDs that are not exact document IDs,
  non-text (BLOB) bodies or embedded NUL characters fail with
  `409 invalid_reference_import_record`; BLOB and NUL records are refused before any record
  body is fetched.
- `flow_sha256` is the SHA-256 of the canonical JSON of every other field (sorted keys, no
  whitespace). The SVG, Mermaid and Markdown renderings print it, so a figure in a
  manuscript can be traced to the exact JSON. Renderers revalidate the flow and refuse a
  flow whose digest or checks do not match (`409 invalid_prisma_flow`).
- The same collection revision can still give a different flow later if decisions or
  resolutions change without a membership edit; the digest tells two downloads apart. It is
  an identifier, not a signature.

## How it interacts with other features

- [Reference import](REFERENCE_IMPORT_GUIDE.md): every committed import adds one source line
  per file; its duplicates and skipped records become removal counts. Import every search
  before screening, because each import is a membership edit that makes decisions stale.
- [Paper screening](PAPER_SCREENING_GUIDE.md) and [screening history](SCREENING_HISTORY_GUIDE.md):
  only current include/exclude decisions count; unsure and stale ones wait.
- [Dual-reviewer screening](DUAL_REVIEWER_SCREENING_GUIDE.md): named reviewers switch the
  flow to final team outcomes, and blind mode withholds them. Agreement statistics stay in
  the agreement report.
- [Screening progress report](SCREENING_REPORT_GUIDE.md): per-member statuses and exact
  reasons for auditing; the flow diagram is its PRISMA-shaped summary.
- [Prioritisation](SCREENING_PRIORITIZATION_GUIDE.md) and
  [stopping rules](SCREENING_STOPPING_RULES_GUIDE.md) only order and advise; they never mark
  records ineligible, so "marked ineligible by automation tools" stays 0 unless you supply it.
- [BibTeX export](BIBTEX_EXPORT_GUIDE.md) and the [screened-collection scope](SCREENED_COLLECTION_GUIDE.md)
  use the same included members that the pass-through boxes count.

## Safety and privacy

- Read-only: the API route and page are GET-only, never record or suggest a decision, never
  call a model (no GPT-6.2 Sol, Claude Opus 5.5, Gemini 4 Neon or Kimi K3.1 Pro call is
  involved) and never touch the network.
- Blind mode is respected: while it is on, no reviewer decision, conflict, resolution or
  count derived from them reaches any output.
- Every recorded, derived and user-supplied count is labelled differently; user-supplied
  values are never mixed silently with recorded ones.
- All text is escaped for its format. File names, source labels, reasons and collection
  names are untrusted: the SVG has no scripts, styles, links or external fonts; Mermaid
  labels use entity codes; Markdown escapes punctuation; the CSV turns formula-leading
  characters into full-width forms and straight quotes into typographic ones. Error messages
  never echo submitted text.
- Outputs contain file names, collection names, member IDs and exclusion reasons. Review
  them before sharing outside your team.
- The diagram documents what was recorded. It is not a quality assessment, does not check
  your search strategy and does not replace reading the PRISMA 2020 statement.

## Limits

| Limit | Value |
| --- | --- |
| Members per collection | 100 (the collection limit) |
| Import records read per diagram | 1,000, at most 1,048,576 characters each and 16,777,216 in total, checked before any record is fetched (`413 prisma_import_history_too_large`) |
| Rendering size | 1 MiB per format (`413 prisma_flow_too_large`) |
| API query string | 65,536 bytes |
| Browser overrides text | 16,384 characters |
| Source overrides / full-text reasons | 64 / 50 |
| Override labels and reasons | One line, 1-200 characters |
| Counts | 0-100,000,000 |
| Lines per SVG box list | 8, then "N more" (full lists in JSON and Markdown) |

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `409 collection_revision_conflict` | The collection changed (an import, edit or rename) | Reopen the collection and use its current revision |
| Every member is "awaiting a decision" with status `stale` | Decisions were made before the latest import or edit | Re-screen at the current revision; import every search before screening |
| Screening boxes say "withheld: blind mode is on" | Named reviewers exist and the protocol is blind (the default) | Finish independent screening, then turn blind mode off through the screening protocol |
| `409 screening_blind_mode_on` | `format=csv` or full-text overrides while blind mode is on | Use another format, drop the full-text overrides, or unblind |
| `409 prisma_screening_incomplete` | `format=csv` while members still await a resolved decision | Finish screening (resolve conflicts, decide unsure and stale members) or use another format |
| `422 prisma_overrides_inconsistent` mentioning records identified | An identification override does not balance | Also raise the affected source's `records` (or another removal box) so identified − removed equals current members |
| `422 invalid_prisma_overrides` | Malformed JSON, an unknown field, a non-integer, a repeated reason or an unknown source key | Copy keys from `sources[].key` (JSON or the browser page) and follow the field table |
| A source shows a file name instead of a database | Labels come from uploaded file names | Supply `{"sources": {"<key>": {"label": "PubMed"}}}` |
| "Collection members added without an import record" | Members added through the builder or editor | Expected; relabel or classify that source with an override if you know where it came from |
| A count looks wrong in the PRISMA2020 app | Commas or semicolons in labels were replaced by spaces, or the app shows template defaults for boxes we do not export | Compare with the JSON download; "other methods" and previous-review boxes are exported as 0 |

## FAQ

**Does it use AI to classify records?** No. Counts come only from stored records and human
decisions; no model is called.

**Why are the full-text boxes dashed?** This repository records one screening stage. The
dashed boxes pass its result through so the diagram is complete; supply full-text counts to
replace them, and they are drawn solid with a double dagger.

**Can I override "Records screened" or "Records excluded"?** No. They are the recorded human
decisions. Change the decisions themselves through screening.

**Why does my agreed exclude have no reason?** The reviewers gave different reasons. Turn on
"exclusion reasons must match" in the screening protocol to treat that as a conflict, then
resolve it with one rationale.

**How do I report records found by citation searching?** The "other methods" column is not
drawn yet. Import those records as their own file (they appear as a source you can relabel)
or report them separately; see the roadmap.

**Is the SVG safe to embed?** It contains no scripts, styles, links or external resources,
and all text is escaped. It still contains your collection's names and reasons.

## Limitations and roadmap

- One screening stage is recorded; full-text counts are user-supplied. Recording a separate
  full-text stage (for example linking a full-text collection to its title/abstract
  collection) would let those boxes be recorded too.
- Only the "new review, databases and registers only" template is drawn. The "other
  methods" column (websites, organisations, citation searching), updated-review boxes
  (previous studies and reports) and the meta-analysis box are not drawn; they are exported
  as 0 in the PRISMA2020 CSV.
- Sources are uploaded files, not searches: a database exported in several files appears
  once per file unless you relabel them. Members added without an import record are grouped
  by their corpus `source_type`.
- A member removed and later re-added by the collection editor (not by an import) still
  counts as its original import.
- Collection edits are not time-stamped per member, so a removed paper is placed before
  screening at the current revision; a saved decision only shows that it was screened at
  some earlier revision. Recording membership history would let removals be ordered exactly.
- The SVG layout is fixed-width with conservative text wrapping; very long lists are
  truncated with "N more" lines.
- No PDF or PNG export; open the SVG in a browser or vector editor, or upload the CSV to the
  PRISMA2020 Shiny app for its interactive and PDF outputs.

## References

- Page MJ, McKenzie JE, Bossuyt PM, et al. The PRISMA 2020 statement: an updated guideline
  for reporting systematic reviews. *BMJ* 2021;372:n71.
  [doi:10.1136/bmj.n71](https://doi.org/10.1136/bmj.n71)
- [PRISMA 2020 flow diagram templates](https://www.prisma-statement.org/prisma-2020-flow-diagram)
  (CC BY 4.0).
- Haddaway NR, Page MJ, Pritchard CC, McGuinness LA. PRISMA2020: An R package and Shiny app
  for producing PRISMA 2020-compliant flow diagrams. *Campbell Systematic Reviews*
  2022;18:e1230. [doi:10.1002/cl2.1230](https://doi.org/10.1002/cl2.1230);
  [source and CSV template](https://github.com/prisma-flowdiagram/PRISMA2020) (MIT License).
- [Covidence: export and interpret PRISMA](https://support.covidence.org/help/export-prisma).
- [Rayyan: create a PRISMA flow diagram](https://help.rayyan.ai/hc/en-us/articles/45959279429649-How-to-Create-a-PRISMA-Flow-Diagram-in-Rayyan).
- [ASReview LAB](https://github.com/asreview/asreview) (screening only, no flow diagram).

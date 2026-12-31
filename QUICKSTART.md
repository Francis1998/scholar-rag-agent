# Quickstart

Run the local workflow without model credentials or downloaded papers.
Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and `curl` for the
API examples. Commands assume a POSIX shell and the repository root.

## 1. Install

```bash
git clone https://github.com/Francis1998/scholar-rag-agent.git
cd scholar-rag-agent
uv sync --locked --extra dev
```

If you already cloned the repository, start with `uv sync --locked --extra dev`.
The `dev` extra is for tests and developer tools; the astronomy demo needs only
the base dependencies.

## 2. Run the offline demo

```bash
uv run --frozen python -m scripts.demo_exoplanet_review
```

Expect a comparison of two original astronomy notes: the one-note control ends
in `ERROR` before generation; both notes together reach `DONE` with provider
`fake`. Open `exoplanet-demo/reader.html` without a server. The first run
creates that directory; for a repeat pass `--output-dir exoplanet-demo-2`.
It ignores ambient settings and provider keys, and leaves the default API
database alone. [Inspect the sample output and reopen the exact saved corpus](docs/guides/EXOPLANET_REVIEW_GUIDE.md).

Prefer a disposable Python-only smoke test? `uv run python scripts/demo_local.py`
still prints its run ID, planner trace and cited placeholder, then removes its
temporary database. Neither fake answer is a scientific summary.

## 3. Start an isolated offline API

```bash
export SCHOLAR_RAG_DATABASE_PATH="$(mktemp -d)/corpus.sqlite3"
printf 'Demo database: %s\n' "$SCHOLAR_RAG_DATABASE_PATH"
OPENAI_API_KEY= ANTHROPIC_API_KEY= GEMINI_API_KEY= MOONSHOT_API_KEY= \
  uv run uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

The empty key values override matching `.env` entries for this command and keep
inference offline. Keep the printed database path for restart; do not create a
new temporary directory if you want to read the same runs later. This is a local
development server, not an authenticated deployment.

Open `http://127.0.0.1:8000/docs` for FastAPI's interactive API documentation.
Open `http://127.0.0.1:8000/explore` for the read-only local corpus explorer.
There is no PDF-upload or paper-chat UI. Stop the server with Ctrl-C.

## 4. Ingest text and ask a question

Leave the server running. In a second terminal at the repository root:

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/health

curl --fail-with-body --silent --show-error http://127.0.0.1:8000/ingest/text \
  -H 'Content-Type: application/json' \
  -d '{
    "title":"Synthetic GraphRAG note",
    "text":"Synthetic workshop note, not a publication. GraphRAG connects co-mentioned entities across passages. These links help retrieve related text but do not establish that a claim is true.",
    "source":"synthetic:quickstart"
  }'

curl --fail-with-body --silent --show-error http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What does GraphRAG connect?"}' \
  | uv run python -m json.tool
```

Health returns `{"status":"ok"}`; ingestion returns `document_id` and `chunk_ids`.
The query returns a `result` containing `run_id`, `state`, `plan`, `answer`, and
`error`. Inspect `result.state` as well as the HTTP status: runtime failures can
return `"ERROR"` inside a successful HTTP response. Read `answer.claims`,
`answer.citations`, `answer.ungrounded`, and `answer.warnings`; a grounding flag is
only a lexical check, not proof of support.

Both `/query` and `/retrieve` require a nonblank string. Empty or whitespace-only
questions, including Unicode whitespace, return HTTP 422 before planning,
retrieval, model calls, or agent-event writes. Validation preserves nonblank input;
the existing analyzer still trims outer whitespace in observations, plans, and
generation prompts. Unpaired Unicode surrogate escapes (such as `"\ud800"`) and
non-finite JSON numbers (`NaN`, `Infinity`) in the question, scope, or evidence
fields also return HTTP 422, never a server error: such a diagnostic keeps its
location, type, and message but omits raw `input`/`ctx`, and these sanitized
errors use `Cache-Control: no-store`. Other validation details are unchanged.

To search only selected papers, pass their returned IDs in `document_ids` on
`/query`. Omit the field for the whole corpus; an empty list or explicit `null`
is rejected rather than widened. The [document scope guide](docs/guides/DOCUMENT_SCOPE_GUIDE.md)
has complete offline API/Python examples, validation rules, and a reproducible
selected-versus-unscoped demonstration.

### Text ingestion identity and upgrades

`POST /ingest/text` derives `doc-api-v2-<digest>` from the exact parsed
`[source, title, text]` values, encoded as a compact JSON array (UTF-8, unescaped
Unicode, no separator whitespace), using the first 16 hexadecimal SHA-256
characters. Omitted `source` defaults to `"api"`. Field boundaries remain distinct
even with colons, quotes, backslashes, or Unicode. Identical values reuse the same
document and chunk IDs, including after restarting with the same database.
Changing any value, including whitespace or Unicode composition, changes the
identity; raw document content is preserved and searchable chunks still normalize
whitespace. Treat returned IDs as opaque.

Unpaired Unicode surrogates in `title`, `text`, or `source` are invalid strings,
not characters to repair or silently discard. They return HTTP 422 before ID
generation or ingestion, including behind an ASGI mount/root path. If an invalid
field's diagnostic contains an unpaired surrogate or a non-finite number, the
response omits that diagnostic's raw `input`/`ctx` instead of failing to encode
an error response. Its location, type, and message remain available; other
ordinary validation details are unchanged. These sanitized errors use
`Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
Valid non-ASCII text, including JSON-escaped astral characters, keeps the exact
document identity and stored content described above.

**Upgrade boundary:** pre-fix API documents used `doc-<digest>` over the ambiguous
colon-joined fields. Existing documents, chunks, saved runs, and collection
memberships are not rewritten and remain usable by their original IDs.
Re-ingesting an old payload creates a separate `doc-api-v2-<digest>` document;
subsequent identical requests reuse that new ID without overwriting the old one.
Use the catalog to recover old IDs and the ingestion response to select new ones.
There is no automatic remapping: a legacy ID cannot distinguish colliding
payloads, and replacing it could misattribute saved evidence or collection
memberships. Content already lost to an earlier overwrite is not recovered.

Dense and BM25 retrieval now break equal-score ties by chunk ID before applying
limits rather than by insertion order. This keeps tied preview ranks stable after
restart; score calculations and rank fusion are unchanged.

Python `IngestionPipeline.ingest_documents` has a separate **complete-document**
contract: reusing an existing `Document.document_id` replaces all its current
chunks and graph links, including when content-derived chunk IDs change or the
paper becomes shorter. A blank Python replacement keeps the document but clears
its evidence. This is useful for a PDF changed at the same file path; it does not
change the HTTP identity rules above. Low-level `add_documents([], chunks)` is
still an incremental row upsert, not a complete replacement. Saved collections
retain their IDs, and frozen exports/reviews/annotations retain the original
evidence. See the [Python reingestion walkthrough and failure boundaries](docs/EXAMPLES.md#replace-a-complete-document-in-python).

## 5. Recover document IDs and select papers

For browser-native discovery, open `http://127.0.0.1:8000/explore`. Use the
exact-source/literal-title filters (blank means omitted), choose a paper title,
then follow bounded passage pages or return to the same filtered catalog.
No model, retrieval, ingestion, or event write runs while browsing. The
[explorer guide](docs/guides/CORPUS_EXPLORER_GUIDE.md) covers exact-ID copying,
limits, current-corpus privacy, and a reproducible synthetic browser GIF.
Choose **Search passages** or **Search this paper** to find a case-sensitive
literal phrase, optionally scoped to one paper or saved collection. Highlighted
first matches link to exact source context with a return to the same search page.
These native GET queries appear in URLs/history/logs; see the
[complete browser/API/Python search guide](docs/guides/BROWSER_PASSAGE_SEARCH_GUIDE.md).
Choose **Browse saved collections** to inspect saved membership and human
screening counts, statuses and reasons. Detail links retain exact revisions for
screening JSON/CSV and duplicate JSON/Markdown downloads; stale/missing selections
fail rather than being replaced. Paper/source readers retain the collection
return state. Search and worksheet links use all current members, not screened
includes. The [complete collection-browser guide and executed
demo](docs/guides/COLLECTION_BROWSER_GUIDE.md) covers API/Python use, bounds,
restart and privacy. These reads do not create or edit collections.

To create a selection without API tooling, choose **Create a paper collection**
from either the corpus explorer or saved collections. Filter a bounded page,
enter a name, check exact papers explicitly, and press **Create collection**.
No paper is preselected and page/filter changes do not carry unsaved choices.
The [native builder guide](docs/guides/NATIVE_COLLECTION_BUILDER_GUIDE.md) includes
a complete credential-free synthetic start, restart, error handling and browser
demonstration. Only its explicit same-origin POST writes collection metadata.

The existing JSON discovery workflow remains available:

```bash
curl --fail-with-body --silent --show-error \
  'http://127.0.0.1:8000/documents?limit=20' | uv run python -m json.tool
```

The catalog returns IDs, bounded titles/sources, and stored chunk counts without
running the agent or returning document bodies. Follow `next_cursor` and use
optional `source` (exact) or `title` (literal substring) filters to choose papers.
Pass their `document_id` values to `/query` `document_ids`. Reuse the same
database on restart; the [document catalog guide](docs/guides/DOCUMENT_CATALOG_GUIDE.md)
includes a complete offline example, privacy limits, and a measured animation.

### Check a search strategy

Before you search, check your PubMed query and get its Web of Science and Scopus versions.
This needs no running server, network or model:

```bash
uv run scholar-rag-strategy '"sleep apnea"[tiab] OR insomnia[tiab] AND child*[tiab]'
```

See the [search strategy guide](docs/guides/SEARCH_STRATEGY_GUIDE.md).

### Import exported search results

To start a review from files you exported (PubMed NBIB, RIS from Embase, Scopus, Web of
Science, Zotero, Mendeley or EndNote, Zotero CSL JSON, or ASReview-style CSV), open
`http://127.0.0.1:8000/explore/collections` and choose **Import references**, or preview
and commit through the API:

```bash
curl -s -F "files=@pubmed-search.ris" -F "new_collection_name=My review" \
  "$BASE_URL/collections/imports/preview" | tee preview.json
curl -s -H "Content-Type: application/json" \
  -d "{\"draft_id\": \"$(python -c 'import json; print(json.load(open("preview.json"))["draft_id"])')\"}" \
  "$BASE_URL/collections/imports"
```

The preview lists skipped records with line numbers, duplicates and new papers; nothing
is written until the commit. Labels in the files are ignored. See the
[reference import guide](docs/guides/REFERENCE_IMPORT_GUIDE.md). When you run the search
again months later, the [search update](docs/guides/SEARCH_UPDATE_GUIDE.md) lists what is new,
missing, changed or retracted before you add it.

Once the collection is screened, download its PRISMA 2020 flow diagram (records
identified per file, duplicates, screening exclusions with reasons and inclusions) as SVG,
Mermaid, Markdown, JSON or the PRISMA2020 CSV:

```bash
COLLECTION_ID=col_...  # the collection_id returned by the commit; use its current revision
curl -s "$BASE_URL/collections/$COLLECTION_ID/prisma-flow?collection_revision=1&format=svg" \
  -o prisma-flow.svg
```

Full-text counts you supply are labelled user-supplied and checked; see the
[PRISMA flow diagram guide](docs/guides/PRISMA_FLOW_DIAGRAM_GUIDE.md).

### Extract data from included studies

After screening, define a form and record quoted values (offsets count Unicode code
points of `GET $BASE_URL/collections/$C/extraction/sources/<document_id>`):

```bash
curl -s -X PUT "$BASE_URL/collections/$C/extraction/form" -H "Content-Type: application/json" \
  -d '{"name": "PICO", "changed_by": "lead", "expected_version": 0, "fields": [
       {"key": "sample_size", "label": "Randomised participants", "type": "integer",
        "required": true, "unit": "participants"}]}'
curl -s -OJ "$BASE_URL/collections/$C/extraction/evidence-table?collection_revision=1&format=csv"
```

Model suggestions need provider keys and stay pending until you accept them; the
[data extraction guide](docs/guides/DATA_EXTRACTION_GUIDE.md) covers records, double
extraction, consensus and every error.

### Preview before generating

Before screening a saved selection, read
`GET /collections/{collection_id}/duplicates?collection_revision=N&format=json`
using the actual ID and revision from `GET /collections/{collection_id}`.
This bounded read-only workflow returns duplicate **candidates** and all
singletons, not automatic decisions or canonical survivors. JSON and literal
Markdown preserve full bounded metadata; neither format silently drops rows.
Choose exact document IDs yourself before preview/screening. The
[complete API/Python guide and offline demo](docs/guides/COLLECTION_DUPLICATES_GUIDE.md)
include collection creation, restart, limits, errors and GIF reproduction.

For a saved collection, use
`GET /collections/{collection_id}/screening?collection_revision=1` to inspect
human labels and `PUT /collections/{collection_id}/screening/{document_id}` to
record a revision-checked decision. Use the actual collection revision. Pass
only the returned nonempty `included_document_ids` as `document_ids` to preview;
ordinary `collection_id` scope still includes every member. The complete
[paper-screening guide and offline GIF](docs/guides/PAPER_SCREENING_GUIDE.md)
cover setup, reasons, restart, stale decisions, and explicit selection.

To revisit an exclusion, choose **Recheck exclusions against included papers**
in the collection. Compare shared terms, then open **Review exclusion and reason**.
For a synthetic walkthrough without a server or keys, run
`uv run --no-sync python -m scripts.demo_screening_recheck --output-dir "$(mktemp -d)/demo"`
after installing the dev extras. See the [guide and GIF](docs/guides/SCREENING_RECHECK_GUIDE.md).

Alternatively, pass `"screened_collection": {"collection_id": "...",
"collection_revision": 1}` with the actual ID and revision to `/retrieve` or
`/query`, instead of `collection_id` or `document_ids`. It selects only current
human inclusions and rejects empty/stale selections before work. Ordinary
`collection_id` still selects all members. The
[complete screened-scope guide and executed demo](docs/guides/SCREENED_COLLECTION_GUIDE.md)
cover strict validation, per-request re-resolution, and saved evidence.

To inspect changes to a member's judgment, choose **Inspect human decision
history** in the collection browser, or call
`GET /collections/{collection_id}/screening/history` with query parameters
`document_id`, the current `collection_revision`, and optional `limit`/`cursor`.
Each new successful submission is retained atomically; legacy decisions are
not backfilled. History is newest revision first and never chooses evidence.
The [complete history guide and offline illustration](docs/guides/SCREENING_HISTORY_GUIDE.md)
cover exact IDs, retained-history boundaries, Python use and read-only browsing.

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"What does GraphRAG connect?"}' | uv run python -m json.tool
```

Add `document_ids` from the catalog to inspect only selected papers. Preview
returns the actual planned, post-rerank chunks and context digest with no live
or fake LLM call, answer, or agent-event writes. Unlike `/query`, runtime
failures are HTTP errors rather than `ERROR` run bodies. See the complete
[retrieval preview guide](docs/guides/RETRIEVAL_PREVIEW_GUIDE.md) for scope,
limits, Python usage, privacy, and a measured offline demo.

For the same inspection in a normal browser, choose **Preview retrieval before
generation** in `/explore`, or open `/explore/retrieve`. Select Whole corpus,
exact JSON document IDs or one saved collection, optionally set evidence
policies, then explicitly submit. Opening the form runs nothing. Results show
complete prepared passages, provenance and minimum-document diagnostics; a
failed minimum retains evidence, while operational failures are errors.
No generation or saved run/event writes occur. See the
[native browser/API/Python guide and reproducible GIF](docs/guides/NATIVE_RETRIEVAL_WORKBENCH_GUIDE.md).

To compare policy choices before any fake/live generation:

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/research/compare-retrieval \
  -H 'Content-Type: application/json' \
  -d '{
    "query":"What does GraphRAG connect?",
    "baseline":{},
    "candidate":{"evidence_policy":{"max_chunks_per_document":1,"min_evidence_documents":2}}
  }' | uv run python -m json.tool
```

Add the same top-level `document_ids` or `collection_id` scope if desired.
An unmet minimum retains the preview and reports `passed: false`, without
generating an answer. Inspect both full previews, exact source changes and
context bytes; save `?format=markdown` for review. The
[comparison guide](docs/guides/RETRIEVAL_COMPARISON_GUIDE.md) covers complete
Python/curl workflows, the 256 KiB all-or-nothing cap, and the measured GIF.
This inspects the current corpus, not a frozen experiment or retrieval quality.

To inspect the same questions against each selected paper, choose **Build
research worksheet** in `/explore` or open `/explore/worksheet`. Enter one question
per line and either a JSON array of exact document IDs or one saved collection
ID. A document page can prefill its ID. Submit for browser inspection or
JSON/Markdown/spreadsheet-safe CSV; each submission reads the current corpus
again, without generation, new run events or saved worksheets. An empty selection fails instead of searching
everything. `POST /research/worksheet` remains the JSON API.
The [complete worksheet guide](docs/guides/RESEARCH_WORKSHEET_GUIDE.md) explains
the question-by-paper grid, exact source links, bounds and offline demonstrations.

## 6. Recover run IDs after restart

```bash
curl --fail-with-body --silent --show-error \
  'http://127.0.0.1:8000/runs?limit=20' | uv run python -m json.tool
```

Reuse the printed database path when restarting the server. The catalog returns
saved query previews, last recorded states, and existing events/export links;
follow `next_cursor` to older runs. A nonterminal record does not mean a process
is still executing, and a legacy `DONE` record may not have exportable evidence.
The [run-history guide](docs/guides/RUN_HISTORY_GUIDE.md) includes a complete
offline restart demonstration, filtering, pagination, and Python contracts.

Restarting the same file is not a backup. Before maintenance, follow the
[SQLite backup and recovery walkthrough](docs/guides/SQLITE_BACKUP_RESTORE_GUIDE.md)
to preserve the corpus, collections, screening history, frozen runs and human
opinions, then verify a fresh restored copy without model calls. Notebook and
evidence downloads are useful portable artifacts, not whole-database backups.

### Read recorded human opinions in the browser

Open `http://127.0.0.1:8000/explore/runs`, select a completed run's
**Human-review notebook**, and inspect exact review decisions/comments and
evidence annotations. Each history has independent 1-100/default-20 pagination.
**Follow exact quote in frozen source** highlights only the recorded occurrence
and retains a return to both history selections, even after corpus deletion and
restart. These pages never write opinions, run retrieval or call models.
An empty history is not endorsement; human decisions are not scientific truth.
The [full guide and reproducible actual-browser demo](docs/guides/HUMAN_REVIEW_NOTEBOOK_GUIDE.md)
cover setup, existing submission APIs, bounds, failures and privacy.

### Take the complete review notebook offline

On the notebook, choose **Download complete notebook (JSON)** or **(Markdown)**.
These downloads include the frozen query/answer/sources and **both entire
histories**, ignoring visible page limits/cursors. They use one read-only SQLite
snapshot and preserve exact quote offsets, digests, source provenance, original
sequences, UUIDs and timestamps. There is no combined verdict or reviewer identity.

The API is `GET /runs/{run_id}/notebook?format=json|markdown`; native links use
`GET /explore/run/notebook/export?run_id=...` to retain IDs that cannot safely
be URL path segments. A 413 means a complete notebook exceeded fixed limits;
nothing is truncated. The [complete API/Python/browser and portfolio
guide](docs/guides/PORTABLE_REVIEW_NOTEBOOK_GUIDE.md) includes a reproducible,
fake-only synthetic demo and opt-in executed-output GIF. No model credentials
or live corpus are needed to export an existing captured run.

### Export the saved answer's cited references

```bash
RUN_ID='replace-with-your-completed-run-id'
BIBLIOGRAPHY_DIR="$(mktemp -d)"
curl --fail-with-body --silent --show-error \
  "http://127.0.0.1:8000/runs/$RUN_ID/bibliography?format=json" \
  > "$BIBLIOGRAPHY_DIR/bibliography.json"
uv run --no-sync python -m json.tool "$BIBLIOGRAPHY_DIR/bibliography.json"
curl --fail-with-body --silent --show-error \
  "http://127.0.0.1:8000/runs/$RUN_ID/bibliography" \
  > "$BIBLIOGRAPHY_DIR/bibliography.bib"
```

BibTeX is the default; review the JSON warnings and exact cited-chunk mapping
before importing the `.bib` file into a reference manager. Only saved final
citations qualify, not every retrieved source. Missing author/year/DOI fields
remain absent; this text-ingestion example does not capture scholarly metadata.
No current-corpus read, generation, metadata lookup, or event write occurs.
See the [complete saved bibliography guide](docs/guides/SAVED_BIBLIOGRAPHY_GUIDE.md)
for the standalone Python reader, fixed byte limits, errors, and measured GIF.

### Keep a note on an exact frozen quote

For a completed exportable run, POST `/runs/{run_id}/annotations` with a client
UUID, exact document/chunk IDs, the frozen source's `text_sha256` as
`source_text_sha256`, Python Unicode `start`/`end` offsets, exact `quote`, and
a nonblank human `note`. Read these from the full saved export, not current
corpus text or a truncated answer citation. Identical retries return 200 after
the first 201; changed payloads under the same UUID return 409.

The [complete offline API/Python guide](docs/guides/EVIDENCE_ANNOTATIONS_GUIDE.md)
includes working selector construction, limits, errors, privacy, and a GIF.
For a self-contained measured demonstration with no running server:

```bash
ANNOTATION_DEMO="$(mktemp -d)"
uv run --no-sync python -m scripts.demo_evidence_annotations \
  --output-dir "$ANNOTATION_DEMO/results"
uv run --no-sync python -m scripts.create_evidence_annotations_gif \
  --transcript "$ANNOTATION_DEMO/results/transcript.txt" \
  --output "$ANNOTATION_DEMO/evidence-annotations.gif"
```

The output directory must be new. The demo guards against ambient keys and
network access, checks persistence after corpus removal/restart, and removes
its synthetic database. Human notes are opinions, not scientific verification.

### Check saved evidence against the current corpus

For a completed run with a valid saved snapshot:

```bash
RUN_ID='replace-with-your-completed-run-id'
curl --fail-with-body --silent --show-error \
  "http://127.0.0.1:8000/runs/$RUN_ID/corpus-drift" | uv run python -m json.tool
```

The bounded read-only report preserves frozen rank order and distinguishes
unchanged, changed, and missing chunks. It does not generate, retrieve, or
rewrite saved evidence. Matching chunks are not proof of whole-paper equality
or scientific validity. See the [corpus-drift guide](docs/guides/CORPUS_DRIFT_GUIDE.md)
for exact fields, explicit errors, Python usage, and a fully offline demonstration.

## Next steps

Follow the [research workflow](docs/guides/RESEARCH_WORKFLOW_GUIDE.md) for a clean
three-note corpus, comparison/hypothesis queries, human review, and saved exports.
[API examples](docs/EXAMPLES.md) show event and export requests;
[the evidence export guide](docs/guides/EVIDENCE_EXPORT_GUIDE.md) explains snapshot
and error behavior. For optional live inference, consult the dated
[provider model guide](docs/guides/PROVIDER_MODELS_GUIDE.md) and review
[data-handling limitations](SAFETY.md) first.

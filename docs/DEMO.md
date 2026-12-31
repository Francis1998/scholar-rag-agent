# Demo

## Start with a two-note astronomy review

[Read the measured transcript](assets/exoplanet-review.txt) or [inspect a completed
run's evidence JSON](assets/exoplanet-evidence.json). The [walkthrough](guides/EXOPLANET_REVIEW_GUIDE.md)
uses `POST /ingest/text`, `/retrieve`, `/query` and saved-run reads to show both
a comparison and a refused one-note generation. Only the notes and answer
adapter are fixtures; no remote service is contacted.

## Native saved-answer review workbench

[![Actual browser frame of the original synthetic saved answer](assets/saved-answer-review-workbench.png)](assets/saved-answer-review-workbench.gif)

The [complete user/API/Python/portfolio guide](guides/SAVED_ANSWER_REVIEW_WORKBENCH_GUIDE.md)
reproduces explicit verdict/comment/frozen-source selection, no-write preview,
same-origin Save, exact UUID rereading and unchanged retries. The guarded demo
records eight original synthetic events without even a fake model, checks safe
403/422/409 rejection and identical evidence/opinion after corpus edits,
deletion and restart. The GIF contains four actual local browser renderings of
those guarded, already-executed HTTP responses, not recorded/live-click browser
footage. HTTP persistence is verified separately. These unscaled screenshot
crops are not fabricated UI, a benchmark or scientific result. The still is an
opt-in animation link; [text alternative and measurements](assets/saved-answer-review-workbench.txt)
are available.

## Native frozen annotation workbench

[![Actual browser frame of the synthetic frozen source](assets/frozen-annotation-workbench.png)](assets/frozen-annotation-workbench.gif)

The [complete guide](guides/FROZEN_ANNOTATION_WORKBENCH_GUIDE.md) reproduces
reader/notebook discovery, explicit second-occurrence Unicode offsets, read-only
preview, native same-origin save, persisted 303 and UUID-safe retry. Its isolated
demo also exercises malformed/cross-origin writes, changed-payload conflicts and
corpus deletion/restart without models or retrieval. This is an opt-in sequence
of actual local screenshots, not a continuous recording or scientific result.
The [text alternative](assets/frozen-annotation-workbench.txt) contains measured
outcomes; only original synthetic source text is used.

## Native human paper-screening workbench

[![Executed synthetic screening measurements, not browser footage](assets/human-screening-workbench.png)](assets/human-screening-workbench.gif)

The [complete user/API/Python/portfolio guide](guides/HUMAN_SCREENING_WORKBENCH_GUIDE.md)
reproduces catalog-to-collection discovery, exact paper/source reading, three
explicit native POSTs, persisted 303 redirects and restart/history recovery.
It measures no writes for cross-origin, duplicate-field or stale submissions;
no retrieval, models, external network or agent events run. Labels never change
retrieval selection automatically. The original SQLite service owns the writes.

This is a **measured-output Pillow illustration, not browser footage** or
scientific validation. The static preview is opt-in animation, with an
[exact text alternative](assets/human-screening-workbench.txt).

## Screening prioritization

[![Executed synthetic screening prioritization, not browser footage](assets/screening-priority.png)](assets/screening-priority.gif)

The [complete browser/API/Python guide](guides/SCREENING_PRIORITIZATION_GUIDE.md)
reproduces the cold-start response, twelve simulated fixture labels recorded
through the real screening API, the learned JSON order, the opt-in browser queue
and the unchanged decision form, plus a ten-shuffle simulation on 100 synthetic
papers. Reads leave database bytes unchanged and run no models or network. This is
a **generated illustration of executed output**, not browser footage or a
benchmark on real literature; the [measured transcript](assets/screening-priority.txt)
is the text alternative.

## Screening stopping rules

[![Executed synthetic screening stopping rules, not browser footage](assets/screening-stopping-rules.png)](assets/screening-stopping-rules.gif)

The [complete browser/API/Python guide](guides/SCREENING_STOPPING_RULES_GUIDE.md)
reproduces a SAFE random pilot and prioritized screening on 100 synthetic papers until
the SAFE-style checkpoint is met after 43 decisions, then a seeded random sample of the
57 unscreened papers until buscar's exact p-value is 13/266 < 0.05 after 44 sampled
records. Reads leave database bytes unchanged, `POST` returns 405 and a restarted app
returns identical JSON; no models or network run. This is a **generated illustration of
executed output**, not browser footage or a benchmark on real literature; the
[measured transcript](assets/screening-stopping-rules.txt) is the text alternative.

## PRISMA 2020 flow diagram

[![Executed synthetic PRISMA 2020 flow: import, screening with reasons and the rendered diagram, not browser footage](assets/prisma-flow.png)](assets/prisma-flow.gif)

`python -m scripts.demo_prisma_flow --output-dir <new directory>` imports a RIS and a
CSL-JSON export with one overlapping paper through the JSON API, records six screening
decisions with reasons and downloads the [PRISMA flow](guides/PRISMA_FLOW_DIAGRAM_GUIDE.md)
in every format, with and without labelled full-text counts, plus the browser page. IDs and
the import clock are deterministic, so the committed
[example SVG](assets/prisma-flow-diagram.svg) is byte-identical to a rerun. The GIF's four
text frames are measured output and its last two frames are a browser rendering of that
SVG; the [measured transcript](assets/prisma-flow.txt) is the text alternative. Network,
model, retrieval and event calls stay at zero.

## Search update

![Executed synthetic search update: comparison, two flagged included papers and two added records, not browser footage](assets/search-update.gif)

`python -m scripts.demo_search_update --output-dir <new directory>` imports and screens five
synthetic PubMed records, compares two later exports with them and adds the two new records.
The [guide](guides/SEARCH_UPDATE_GUIDE.md) explains the report. The
[measured transcript](assets/search-update.txt) is the text alternative.

## Structured data extraction

[![Executed synthetic data extraction, not browser footage](assets/data-extraction.png)](assets/data-extraction.gif)

`uv run python -m scripts.demo_data_extraction --output-dir data-extraction-demo` defines a
five-field PICO form, lets a scripted offline model routed through `ModelRouter` suggest
values (its fabricated quote `metformin 1000 mg once daily` is dropped as
`quote_not_found`), rejects a human quote shifted by one code point with 422, keeps the
comparison blind (409) while the second extractor drafts, reports 4 agreeing fields and one
disagreement (sample size 120 vs 118), records a named consensus and exports a two-row CSV
evidence table whose formula-like value stays apostrophe-prefixed text. Network, retrieval
and run-event guards are never called. This is a **generated illustration of executed
output**, not browser footage; the [measured transcript](assets/data-extraction.txt) is the
text alternative and the [guide](guides/DATA_EXTRACTION_GUIDE.md) documents every step.

## Independent dual-reviewer screening

[![Executed synthetic dual-reviewer screening, not browser footage](assets/dual-reviewer-screening.png)](assets/dual-reviewer-screening.gif)

The [complete browser/API/Python guide](guides/DUAL_REVIEWER_SCREENING_GUIDE.md)
reproduces two simulated reviewers screening 12 synthetic papers blind through the
real API, the refused team view, per-paper lifting, an explicit unblinding, three
conflicts, two append-only resolutions and the agreement report (kappa 0.532, 95% CI
0.103 to 0.962, PABAK 0.625). No models or network run. This is a **generated
illustration of executed output**, not browser footage; the
[measured transcript](assets/dual-reviewer-screening.txt) is the text alternative.

## Native saved-run comparison workbench

[![Measured synthetic comparison preview, not browser footage](assets/saved-run-comparison-workbench.png)](assets/saved-run-comparison-workbench.gif)

The [complete browser/API/Python/portfolio guide](guides/SAVED_RUN_COMPARISON_WORKBENCH_GUIDE.md)
reproduces actual native selection, swap/same-run controls, exact frozen source
navigation and history return. Two fake-adapter queries save 16 events; each
side has two sources with one shared, one added and one removed pair. Comparison
and source HTML remain byte-identical after corpus deletion and restart.
The opt-in GIF is a **Pillow illustration of measured output**, not screenshots
or a fair A/B experiment. An [exact transcript](assets/saved-run-comparison-workbench.txt)
is available without animation. No live model credentials or browser tooling
are needed; the temporary fixture database is removed.

## Saved-run browser and frozen evidence

[![Still frame of the actual synthetic saved-run browser](assets/saved-run-browser.png)](assets/saved-run-browser.gif)

The [complete guide](guides/SAVED_RUN_BROWSER_GUIDE.md#reproduce-the-offline-demo-and-real-browser-gif)
reproduces actual native state filtering, first-event-ID pagination, frozen-source
navigation, legacy/incomplete errors and downloads. Two fake-adapter queries
and clearly inserted fixtures demonstrate the workflow; guarded reads make no
generation, retrieval or write calls. The current corpus is changed, deleted,
then the app is restarted; frozen evidence and downloads stay byte-identical.

The opt-in GIF contains four actual browser screenshots, not a recording,
generated UI or benchmark. Its still preview avoids autoplay in this guide.
The synthetic database persists only in the explicitly chosen output directory
for optional loopback inspection. No live model keys or real papers are needed.

## Source context around a displayed passage

The [source-context guide](guides/SOURCE_CONTEXT_GUIDE.md#reproduce-the-measured-demo-and-gif)
reproduces the bounded API/Python/browser workflow in a temporary synthetic
database. Its [actual-output GIF illustration](assets/source-context.gif) shows
numeric source ordering, the selected anchor, recentering, edge counts, explicit
truncation and restart/no-write measurements. It is not a screen recording,
retrieval benchmark or scientific validation.

## Local corpus explorer in a browser

The [explorer guide](guides/CORPUS_EXPLORER_GUIDE.md#reproduce-the-offline-demo-and-actual-browser-gif)
reproduces a persistent synthetic corpus, actual HTML responses, and a GIF made
from four real browser screenshots. It checks filtered catalog paging, exact
document scope, passage pagination/truncation, zero forbidden calls/events,
unchanged SQLite bytes, and identical pages after restart. The loopback demo
ignores ambient credentials and refuses overwrites; no papers or models are
downloaded. The GIF is a screenshot sequence, not a continuous recording.

## Offline HTML evidence reader

![Measured synthetic offline HTML reader](assets/offline-evidence-reader.gif)

This generated illustration comes from actual API execution, not a screen
recording: two synthetic notes, a saved fake answer, six local source links,
and byte-identical HTML/JSON/Markdown after corpus deletion and restart.
Export performs no generation, retrieval, event writes or network calls.

```bash
READER_DIR="$(mktemp -d)/offline-evidence-reader"
uv run --no-sync python -m scripts.demo_evidence_html --output-dir "$READER_DIR"
uv run --no-sync python -m scripts.create_evidence_html_gif \
  --transcript "$READER_DIR/transcript.txt" \
  --output "$READER_DIR/offline-evidence-reader.gif"
```

Open the saved HTML without the API and inspect the companion JSON, measured
checks and transcript. The scripts ignore ambient settings/provider keys and
refuse overwrites; the new temporary database is removed. The
[complete guide](guides/OFFLINE_EVIDENCE_READER_GUIDE.md) covers API/Python use,
literal text and CSP, limits, attribution, privacy and portfolio boundaries.

## Near-duplicate evidence collapse

![Measured synthetic evidence collapse](assets/near-duplicate-evidence.gif)

This actual-output illustration shows five passages becoming three, 435 context
bytes becoming 264, and a minimum-document query stopping without generation.
All measurements use synthetic fixtures, explicit isolated settings, a temporary
database, and zero live/fake model calls or external HTTP attempts.

```bash
COLLAPSE_DIR="$(mktemp -d)/near-duplicate-evidence"
uv run python -m scripts.demo_near_duplicate_evidence --output-dir "$COLLAPSE_DIR"
uv run python -m scripts.create_near_duplicate_evidence_gif \
  --transcript "$COLLAPSE_DIR/transcript.txt" \
  --output "$COLLAPSE_DIR/near-duplicate-evidence.gif"
```

Inspect the preview JSON, failed-run events, checks, and transcript. Files are
not overwritten. Equal term sets are not identical text or scientific equivalence;
see the [complete guide](guides/NEAR_DUPLICATE_COLLAPSE_GUIDE.md) before opting in.

## Minimum evidence documents

![Measured synthetic minimum-evidence check](assets/minimum-evidence-documents.gif)

This generated illustration uses actual offline results: three chunks from one
document fail a minimum of two without generation, while a two-paper collection
passes after cap 1. Failed evidence, exports, and policy-only comparisons remain
byte-identical after restart. Counts are not scientific support.

```bash
MINIMUM_DIR="$(mktemp -d)/minimum-evidence"
uv run python -m scripts.demo_minimum_evidence_documents --output-dir "$MINIMUM_DIR"
uv run python -m scripts.create_minimum_evidence_documents_gif \
  --transcript "$MINIMUM_DIR/transcript.txt" \
  --output "$MINIMUM_DIR/minimum-evidence-documents.gif"
```

Read `checks.json`, `failed-events.json`, the previews, both bundle formats,
and `comparison.json`. External HTTP is denied, ambient credentials/settings
are ignored, and the temporary database is removed. See the
[complete guide](guides/MINIMUM_EVIDENCE_DOCUMENTS_GUIDE.md) for API/Python
examples, provenance, errors, privacy, and limitations.

## Per-paper research evidence worksheets

For the native form workflow, open `/explore/worksheet` from the corpus explorer.
This still-preview link opens a four-frame illustration of executed synthetic
output, not browser screenshots or a recording:

[![Measured native worksheet workflow](assets/browser-worksheet.png)](assets/browser-worksheet.gif)

```bash
BROWSER_WORKSHEET_DIR="$(mktemp -d)/native-worksheet"
uv run python -m scripts.demo_browser_worksheet --output-dir "$BROWSER_WORKSHEET_DIR"
uv run python -m scripts.create_browser_worksheet_gif \
  --transcript "$BROWSER_WORKSHEET_DIR/transcript.txt" \
  --output "$BROWSER_WORKSHEET_DIR/browser-worksheet.gif"
```

Inspect the actual form/result/source HTML, JSON/Markdown, checks and transcript.
The demo measures exact-ID navigation, API/Python/browser parity, no
model/event/write/network calls, and unchanged-corpus restart. Each export
submission reruns retrieval; no frozen worksheet or server is created.
Existing output directories are refused. See the
[complete browser guide](guides/RESEARCH_WORKSHEET_GUIDE.md#native-browser-workflow).

The original API/Python-only demonstration remains available:

![Measured synthetic offline research worksheet](assets/research-worksheet.gif)

This generated illustration uses executed API/Python output: two questions,
two selected papers, four cells, no model calls or agent events, and portable
JSON/Markdown downloads. It is not a UI recording or a scientific finding.

```bash
WORKSHEET_DIR="$(mktemp -d)/worksheet-demo"
uv run python -m scripts.demo_research_worksheet --output-dir "$WORKSHEET_DIR"
uv run python -m scripts.create_research_worksheet_gif \
  --transcript "$WORKSHEET_DIR/transcript.txt" \
  --output "$WORKSHEET_DIR/research-worksheet.gif"
```

Read `checks.json`, both worksheet formats, and `transcript.txt` in the chosen
directory. The temporary database is removed and existing named artifacts are
not overwritten. The [worksheet guide](guides/RESEARCH_WORKSHEET_GUIDE.md)
explains API/Python use, bounds, failure behavior, and honest portfolio use.

## Generation-free retrieval preview

![Measured synthetic offline retrieval preview](assets/retrieval-preview.gif)

This original illustration is rendered from executed API/Python output, not a
screen recording or a model's scientific findings. It demonstrates shared context
preparation, scoped hybrid/graph evidence, unknown versus invalid IDs, zero
live/fake generation calls and agent events, and unchanged-corpus restart parity.

```bash
PREVIEW_DIR="$(mktemp -d)/retrieval-preview"
uv run python -m scripts.demo_retrieval_preview --output-dir "$PREVIEW_DIR"
uv run python -m scripts.create_retrieval_preview_gif \
  --transcript "$PREVIEW_DIR/transcript.txt" \
  --output "$PREVIEW_DIR/retrieval-preview.gif"
```

The temporary database is removed; the measured JSON previews and transcript
remain in the chosen directory. Explicit validated settings ignore ambient
provider keys and `.env`, and tests deny HTTP with all four dummy model keys
present. See the [complete guide](guides/RETRIEVAL_PREVIEW_GUIDE.md) for API,
Python, privacy, limits, and portfolio use.

## Evidence-export walkthrough

![Synthetic offline evidence-export walkthrough](assets/evidence-export.gif)

The four-frame animation is a generated illustration based on the synthetic
demo's actual transcript, not a recording of a research UI or live model
inference. It shows the inspectable engineering path: ingest text, query, record
evidence, and export an artifact.

After `uv sync --extra dev`, run from the repository root:

```bash
DEMO_DIR="$(mktemp -d)/evidence-demo"
uv run python -m scripts.demo_evidence_export --output-dir "$DEMO_DIR"
printf 'Demo artifacts: %s\n' "$DEMO_DIR"
uv run python -m json.tool "$DEMO_DIR/bundle.json"
```

Choose a fresh output directory: the demo refuses to overwrite its named output
files. It uses only synthetic text and explicitly selects the fake adapter
without provider credentials; inherited model keys do not turn this
demonstration into live inference.

| File | What to inspect |
| --- | --- |
| `bundle.json` | Versioned machine-readable evidence bundle |
| `bundle.md` | Human-readable rendering of the same recorded run |
| `demo.sqlite3` | Saved run events and evidence; the demo deliberately removes its synthetic corpus to demonstrate persistence |
| `transcript.txt` | Actual demo output used by the generated illustration |

Use the [evidence export guide](guides/EVIDENCE_EXPORT_GUIDE.md) for the schema,
error behavior, and animation reproduction instructions. Use the
[research workflow](guides/RESEARCH_WORKFLOW_GUIDE.md) to run your own API-based
comparison, hypothesis, evidence-review, and portfolio walkthrough.

## Persistent saved-answer reviews

![Actual synthetic offline review output](assets/answer-reviews.gif)

This generated illustration uses executed API output, not a UI recording or
fabricated results. It shows a real fake-adapter saved answer, human comments,
UUID retries and conflicts, frozen chunk validation after corpus deletion, and
ordered history after restart. A human judgment is not factual verification.

```bash
REVIEWS_DIR="$(mktemp -d)/answer-reviews"
uv run python -m scripts.demo_answer_reviews --output-dir "$REVIEWS_DIR"
uv run python -m scripts.create_answer_reviews_gif \
  --transcript "$REVIEWS_DIR/transcript.txt" \
  --output "$REVIEWS_DIR/answer-reviews.gif"
```

The temporary database is cleaned on success and failure. Real response JSON,
evidence Markdown, and the transcript remain in the output directory; existing
named artifacts are not overwritten. See the
[complete review guide](guides/ANSWER_REVIEWS_GUIDE.md) for contracts, errors,
privacy boundaries, artifact descriptions, and source-linked motivation.

## Run-history discovery after restart

![Synthetic offline run-history discovery](assets/run-history.gif)

This generated illustration uses actual offline demo output, not a UI recording
or real-model science. It shows completed and failed API queries, a labeled
partial-trace fixture, container recreation, paginated discovery, and export
through a recovered ID.

```bash
HISTORY_DIR="$(mktemp -d)/run-history-demo"
uv run python -m scripts.demo_run_history --output-dir "$HISTORY_DIR"
uv run python -m scripts.create_run_history_gif \
  --transcript "$HISTORY_DIR/transcript.txt" \
  --output "$HISTORY_DIR/run-history.gif"
```

Inspect `page-1.json`, `page-2.json`, `done.json`, `events.json`, `bundle.json`,
`bundle.md`, `history.sqlite3`, and `transcript.txt` in that directory. Neither
script overwrites an existing named artifact. The
[run-history guide](guides/RUN_HISTORY_GUIDE.md) explains the API/Python contracts
and why a recorded state is not a claim of active or resumable work.

## Document discovery after restart

![Measured synthetic document discovery](assets/document-catalog.gif)

This generated illustration uses actual offline responses: ingest three notes,
page through saved IDs without generation, restart, filter the corpus, and query
one selected paper with the fake provider. It is not a UI recording.

```bash
CATALOG_DIR="$(mktemp -d)/catalog-demo"
uv run python -m scripts.demo_document_catalog --output-dir "$CATALOG_DIR"
uv run python -m scripts.create_document_catalog_gif \
  --transcript "$CATALOG_DIR/transcript.txt" \
  --output "$CATALOG_DIR/document-catalog.gif"
```

The [document catalog guide](guides/DOCUMENT_CATALOG_GUIDE.md) describes every
saved artifact, the executable Python/API workflows, and pagination/privacy limits.

## Retrieval benchmark quality gates

![Measured synthetic retrieval comparison](assets/retrieval-benchmark.gif)

This generated illustration shows measured BM25/hybrid scores and both a failing
and passing gate on the same synthetic corpus, not a quality claim or live UI.

```bash
BENCHMARK_DIR="$(mktemp -d)/retrieval-benchmark"
uv run python -m scripts.demo_retrieval_benchmark --output-dir "$BENCHMARK_DIR"
uv run python -m scripts.create_retrieval_benchmark_gif \
  --transcript "$BENCHMARK_DIR/transcript.txt" \
  --output "$BENCHMARK_DIR/retrieval-benchmark.gif"
```

Read the [benchmark guide](guides/RETRIEVAL_BENCHMARK_GUIDE.md) for the dataset
schema, installed CLI, strict validation, per-case JSON reports, threshold exit
codes, Python API, and honest portfolio workflow.

## Small local smoke demo

```bash
uv run python scripts/demo_local.py
```

This explicitly uses `FakeLLMAdapter` and a temporary SQLite database. It prints
the plan and a cited placeholder answer; it does not synthesize scientific
findings, and its database is removed on exit. The
[Quickstart](../QUICKSTART.md) starts a separate, persistent API workspace.

## Retrieval-helper and source-connector guide demos

Guides for the offline retrieval, evaluation, and memory helpers and for the
scholarly source connectors embed demos rendered by
`scripts/render_guide_demos.py`. Each one runs the guide's own `python` example
verbatim in a subprocess (`PYTHONPATH=src`, scrubbed environment, sockets
disabled); a visible grey harness adds sample input and prints results, and the
GIF shows the code and the captured stdout. Connector demos never reach a live
API: `httpx.MockTransport` serves the recorded payloads from
`tests/test_connectors.py`, and any request without one aborts the render.

```bash
uv run python scripts/render_guide_demos.py --print --only bibtex-export.gif
uv run python scripts/render_guide_demos.py --only bibtex-export.gif
```

These are **generated illustrations of executed output** on synthetic or
recorded input, not screen recordings or evidence about real literature.

## Historical illustrations

Earlier assets remain available at their original paths:
[local flow](assets/demo.gif), [use cases](assets/use_cases.gif),
[planning trace](assets/planning_trace.gif), and
[grounding](assets/grounded_answer.gif).

These are scripted storyboards from `scripts/create_demo_gif.py`, not captured
application output. They contain historical shorthand such as "PDF upload" and
"dense semantics"; neither describes the current default API. They also do not
establish scientific quality or deterministic replay from old event-only runs.
Use [Architecture](../ARCHITECTURE.md),
[the provider model guide](guides/PROVIDER_MODELS_GUIDE.md), and the evidence demo
above as the current references rather than treating old animations as UI or
capability specifications.

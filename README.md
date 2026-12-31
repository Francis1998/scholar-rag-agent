# Scholar RAG Agent

[![CI](https://github.com/Francis1998/scholar-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Francis1998/scholar-rag-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**How does transit photometry differ from radial velocity?** Give Scholar RAG Agent
two short astronomy notes. It retrieves one passage about a dip in stellar
brightness and another about shifts in spectral lines, then records exactly
what reached the answer step. Withhold one note and require two documents:
the run stops before generating. [Read the actual run](docs/assets/exoplanet-review.txt)
or [inspect its full evidence JSON](docs/assets/exoplanet-evidence.json).

## Start offline

With Python 3.11+ and [uv](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/Francis1998/scholar-rag-agent.git
cd scholar-rag-agent
uv run --frozen python -m scripts.demo_exoplanet_review
```

Open **`exoplanet-demo/reader.html`** locally and follow a citation to its
frozen passage. The demo runs the public FastAPI routes in-process with a new
SQLite corpus. The two teaching notes are fixtures; retrieval, state transitions,
and exports are real. The `fake` adapter echoes the question, **not** a scientific
answer. No provider keys, cached model answers, remote indexes, or paper downloads
are used. Initial dependency installation may need internet access.

| What to check | Observed result |
| --- | --- |
| Which decision did the question trigger? | `comparison-evidence` and `contrast-findings` |
| Did the one-note control generate? | `ERROR`, `insufficient_evidence_documents`, zero generation records |
| What survived the two-note run? | `DONE`, two exact source passages, a `fake` generation record, and the same context digest as the preview |

The [portfolio walkthrough](docs/guides/EXOPLANET_REVIEW_GUIDE.md) shows how to
read the files, reopen the corpus through `scholar-rag-api`, or rerun in a fresh
directory. For your own permitted text, follow the [Quickstart](QUICKSTART.md).
Keep the unauthenticated service on loopback for trusted use: `/docs` is the
interactive API and `/explore` browses papers and saved runs, not a paper-chat
or PDF-upload UI. See [what actually runs](#what-actually-runs) before wiring
[offline cue extractors](#offline-evidence-extractors) or other
[catalog extensions](docs/README.md).

## Choose a workflow

New: [check your PubMed search and translate it to Web of Science and Scopus](docs/guides/SEARCH_STRATEGY_GUIDE.md)
offline, before you run it. Then [import the RIS, PubMed, CSL-JSON or CSV files your search exported](docs/guides/REFERENCE_IMPORT_GUIDE.md)
into a screening-ready collection, with a dry-run preview and duplicate detection. When you
run the search again later, [see what is new, missing, changed or retracted](docs/guides/SEARCH_UPDATE_GUIDE.md)
before you add anything. Two or
more reviewers can also [screen the same collection blind under pseudonymous labels,
resolve conflicts and report Cohen's kappa](docs/guides/DUAL_REVIEWER_SCREENING_GUIDE.md).
Then [draw the PRISMA 2020 flow diagram](docs/guides/PRISMA_FLOW_DIAGRAM_GUIDE.md) from those
imports and the resolved screening decisions.
After screening, [extract data from the included studies](docs/guides/DATA_EXTRACTION_GUIDE.md)
with a versioned form, values backed by verbatim quotes, double extraction with consensus
and a CSV evidence table.

| What you can do | Integrated path | Next guide |
| --- | --- | --- |
| Explore a corpus you own or may process | Ingest text, ask a question, inspect source IDs and snippets | [Quickstart](QUICKSTART.md) |
| Ingest a permitted local PDF safely | Inspect extracted text before persistence, wire OCR explicitly, and recover saved IDs after restart | [Executable local PDF guide](docs/guides/PDF_OCR_HOOK_GUIDE.md) |
| Browse stored papers in a normal browser | Filter the current catalog, copy exact IDs, and follow bounded passage pages without models or writes | [Local corpus explorer](docs/guides/CORPUS_EXPLORER_GUIDE.md) |
| Read around an exact stored passage | Follow a displayed chunk into a bounded, validated source-order window in the same paper; recenter without generation | [Source-context API/Python/browser reader](docs/guides/SOURCE_CONTEXT_GUIDE.md) |
| Recover paper IDs after restart | Browse bounded document summaries, filter by source/title, and select papers for queries | [Document catalog](docs/guides/DOCUMENT_CATALOG_GUIDE.md) |
| Find exact wording and read its source in a browser | Search from `/explore`, inspect highlighted Unicode spans, page within an exact paper/collection, and return from source context without generation | [Browser/API/Python passage search](docs/guides/BROWSER_PASSAGE_SEARCH_GUIDE.md) |
| Reuse a named paper selection after restart | Save a collection, then pass `collection_id` to `/query` or `/retrieve`; revisioned edits preserve old evidence | [Paper collections](docs/guides/PAPER_COLLECTIONS_GUIDE.md) |
| Check a PubMed search and run it in other databases | Find mistakes in a Boolean query, see how PubMed reads mixed AND/OR, and get the Web of Science and Scopus versions with explicit parentheses; a MeSH heading becomes a decision for you, never a silent keyword | [Search strategy: CLI/API/Python guide and executed GIF](docs/guides/SEARCH_STRATEGY_GUIDE.md) |
| Start a review from exported search results | Upload RIS, PubMed MEDLINE/NBIB, CSL-JSON or CSV/TSV files; preview skipped records (with line numbers), duplicates within the import and against the collection, then explicitly add only new papers with per-file provenance; imported labels never become decisions | [Reference import: browser/API/Python guide and executed GIF](docs/guides/REFERENCE_IMPORT_GUIDE.md) |
| Update a review when you run its search again | Compare the new export with a screened collection: new records, papers no longer returned, changed titles, years, DOIs and types, and new retractions or expressions of concern on included papers; then add only the new records | [Search update: browser/API/Python guide and executed GIF](docs/guides/SEARCH_UPDATE_GUIDE.md) |
| Create a named selection without curl or manual JSON | Filter a bounded catalog page, explicitly check exact papers, save a name and reopen persisted membership | [Native collection builder: offline/browser/API/Python/portfolio guide](docs/guides/NATIVE_COLLECTION_BUILDER_GUIDE.md) |
| Edit a collection without dropping hidden members | Rename, explicitly select additions/removals, preview the complete result and save against the current revision | [Native editor: browser/API/Python/portfolio guide and measured demo](docs/guides/NATIVE_COLLECTION_EDITOR_GUIDE.md) |
| Browse saved collections and human screening | Discover collections from `/explore`, inspect membership/status/reasons, follow exact readers and download revision-bound screening/duplicate outputs | [Native collection browser and executed demo](docs/guides/COLLECTION_BROWSER_GUIDE.md) |
| Inspect duplicate candidates before screening | Read a revision-checked selection in one bounded snapshot; review exact IDs, raw metadata, reasons and singletons without hiding or deleting papers | [Collection duplicate inspection and measured demo](docs/guides/COLLECTION_DUPLICATES_GUIDE.md) |
| Screen papers before choosing evidence | Save human include/exclude/unsure decisions, resume the queue, and explicitly preview current included IDs | [Human paper screening](docs/guides/PAPER_SCREENING_GUIDE.md) |
| Retrieve only current human-included papers | Pass a revision-checked `screened_collection` directly to preview/query; reject empty or stale selections without widening scope | [API/Python handoff, full guide and executed GIF](docs/guides/SCREENED_COLLECTION_GUIDE.md) |
| Record a human screening decision in a normal browser | Open an exact member/revision, read local paper/source links, explicitly submit a reasoned opinion, and recover append-only history after restart | [Native screening workbench: user/API/Python/portfolio guide](docs/guides/HUMAN_SCREENING_WORKBENCH_GUIDE.md) |
| Screen the most likely relevant papers first | Opt in to a local TF-IDF + Naive Bayes order of still-pending members, learned from your current includes/excludes, with per-paper scores and contributing terms; it never decides | [Screening prioritization: browser/API/Python guide, simulation and executed GIF](docs/guides/SCREENING_PRIORITIZATION_GUIDE.md) |
| Recheck prior exclusions | Compare each excluded paper with the included paper that shares the most weighted terms, then inspect the original decision before revising it | [Exclusion recheck guide and offline GIF](docs/guides/SCREENING_RECHECK_GUIDE.md) |
| Decide when it is reasonably safe to stop screening | Check consecutive excludes, a SAFE-style checkpoint and buscar's exact hypergeometric test of "recall < target" on a seeded random sample of the unscreened rest; advisory only, it never excludes or stops | [Screening stopping rules: browser/API/Python guide, worked numbers and executed GIF](docs/guides/SCREENING_STOPPING_RULES_GUIDE.md) |
| Screen with two independent, blind reviewers | Record decisions under pseudonymous labels, stay blind to others until you decide each paper, list conflicts, append resolutions that become final decisions, and report Cohen's kappa with a 95% CI, PABAK and PRISMA-style counts | [Dual-reviewer screening: browser/API/Python guide and executed GIF](docs/guides/DUAL_REVIEWER_SCREENING_GUIDE.md) |
| Extract data from included studies into an evidence table | Define a versioned PICO-style form, record typed values that each cite a verbatim quote verified at exact Unicode offsets, accept or reject model suggestions whose fabricated quotes are dropped, compare two blind extractors, record a named consensus and download a spreadsheet-safe CSV/JSON evidence table | [Data extraction: API/Python/browser guide and executed GIF](docs/guides/DATA_EXTRACTION_GUIDE.md) |
| Inspect how a human screening judgment changed | Read append-only decisions with exact reasons, original timestamps, revisions and an honest legacy boundary through Python/API/native browser pages | [Screening decision history and executed offline illustration](docs/guides/SCREENING_HISTORY_GUIDE.md) |
| Download complete human screening results | Export every current collection member in one read snapshot as bounded JSON or spreadsheet-safe CSV, including stale and unscreened states | [Screening exports and measured offline demo](docs/guides/SCREENING_EXPORT_GUIDE.md) |
| Save an auditable human screening progress report | Download complete JSON/literal Markdown with resolved/pending totals and exact exclusion-reason membership, derived from one export without models or writes | [Human progress report: browser/API/Python/portfolio guide and executed illustration](docs/guides/SCREENING_REPORT_GUIDE.md) |
| Report the PRISMA 2020 flow of your review | Draw identification, duplicates, screening, exclusion reasons and inclusion from saved imports and resolved decisions as SVG, Mermaid, Markdown, JSON or the PRISMA2020 CSV, with provenance per count, labelled user-supplied full-text counts and arithmetic checks | [PRISMA 2020 flow diagram: browser/API/Python guide, example SVG and executed GIF](docs/guides/PRISMA_FLOW_DIAGRAM_GUIDE.md) |
| Appraise study risk of bias (Cochrane RoB 2 & ROBINS-I) | Record quote-verified domain judgments for RCTs (RoB 2) and non-randomized studies (ROBINS-I), compute dual-reviewer Cohen's kappa and named consensus, and export `robvis`-style traffic-light SVGs, formula-safe CSV, Markdown, or JSON | [Cochrane Risk-of-Bias guide (RoB 2 & ROBINS-I) and executed GIF](docs/guides/RISK_OF_BIAS_GUIDE.md) |
| Pool study results in a meta-analysis with a forest plot | Compute risk ratios, odds ratios, risk or mean differences from raw numbers or extracted values with their quotes; pool them with fixed or random effects and see heterogeneity, a prediction interval and every exclusion with its reason, as JSON, SVG or CSV | [Meta-analysis guide, formulas, reference checks and executed GIF](docs/guides/META_ANALYSIS_GUIDE.md) |
| Rate the certainty of evidence and write a GRADE Summary of Findings table | Give your judgement and reason for each GRADE domain; get the certainty, effects per 1000 people from a pooled risk ratio or odds ratio, and observations from the data beside each judgement, as Markdown, HTML, CSV or JSON. It supports a human judgement and does not rate by itself | [GRADE Summary of Findings guide, Handbook checks and executed GIF](docs/guides/GRADE_SUMMARY_OF_FINDINGS_GUIDE.md) |
| See how fragile a pooled result is | Repeat the meta-analysis without each study and see which one changes the conclusion, draw a funnel plot as SVG, and get Egger's test with the Cochrane Handbook's restrictions; the numbers match metafor's printed output | [Sensitivity guide and executed GIF](docs/guides/META_ANALYSIS_SENSITIVITY_GUIDE.md) |
| Restrict a query to selected ingested papers | Pass `document_ids` through hybrid and graph retrieval; preserve scope in the saved evidence | [Document scope](docs/guides/DOCUMENT_SCOPE_GUIDE.md) |
| Inspect evidence before generating | `POST /retrieve` returns the actual prepared chunks and plan without any live/fake LLM call or agent-event writes | [Retrieval preview](docs/guides/RETRIEVAL_PREVIEW_GUIDE.md) |
| Preview a question's prepared context in the browser | Explicitly submit corpus scope and evidence policies; inspect complete ordered passages, provenance and minimum-document diagnostics without a saved run | [Native retrieval workbench: browser/API/Python guide and measured GIF](docs/guides/NATIVE_RETRIEVAL_WORKBENCH_GUIDE.md) |
| Compare evidence policies before generating | Two real previews share one query/scope and report exact source, provenance, and context-byte changes without saved runs | [Retrieval policy comparison and measured demo](docs/guides/RETRIEVAL_COMPARISON_GUIDE.md) |
| Collapse overlapping evidence before generating | Opt in to `near_duplicate_threshold` on `/query` or `/retrieve`; preserve exact survivors and reviewable transformation paths | [Near-duplicate evidence collapse](docs/guides/NEAR_DUPLICATE_COLLAPSE_GUIDE.md) |
| Limit how many passages one paper contributes | Opt in to `max_chunks_per_document` on `/query` or `/retrieve`; retain the quota and gate provenance in saved evidence | [Per-paper evidence limits](docs/guides/PER_PAPER_EVIDENCE_LIMITS_GUIDE.md) |
| Require a minimum number of evidence documents before generating | Opt in to `min_evidence_documents`; inspect count diagnostics with `/retrieve`, or retain exact evidence in an `ERROR` run without generation | [Minimum evidence documents](docs/guides/MINIMUM_EVIDENCE_DOCUMENTS_GUIDE.md) |
| Inspect the same questions against each selected paper | Submit a native browser form, inspect a question-by-paper grid and exact sources, or export JSON/Markdown/spreadsheet-safe CSV without generation | [Browser/API/Python research worksheets and CSV guide/demo](docs/guides/RESEARCH_WORKSHEET_GUIDE.md) |
| Compare methods or explore a hypothesis | Inspect comparison or supporting/counter-evidence retrieval tasks, then review the merged evidence | [Research workflow](docs/guides/RESEARCH_WORKFLOW_GUIDE.md) |
| Preserve a reviewable answer and its context | Export a completed run as JSON or Markdown with its exact recorded source chunks | [Evidence export](docs/guides/EVIDENCE_EXPORT_GUIDE.md) |
| Read a completed answer offline | Download one static HTML file with proposed/accepted citation links to frozen passages, recorded provenance and expandable trace; no scripts or network | [Offline evidence reader and measured demo](docs/guides/OFFLINE_EVIDENCE_READER_GUIDE.md) |
| Import only a saved answer's cited references | Download frozen-source BibTeX plus exact document/chunk provenance and metadata warnings; no generation or DOI lookup | [Saved bibliography and measured demo](docs/guides/SAVED_BIBLIOGRAPHY_GUIDE.md) |
| Record a human judgment on a saved answer | Append `accepted`, `needs_revision`, or `rejected` opinions with comments and frozen chunk references; recover history after restart | [Saved answer reviews](docs/guides/ANSWER_REVIEWS_GUIDE.md) |
| Author a saved-answer verdict in a normal browser | Inspect frozen evidence and warnings, choose your verdict/comment/citations, preview without writes, then explicitly save and reopen the precise opinion | [Saved-answer review workbench: user/API/Python/portfolio guide and actual browser GIF](docs/guides/SAVED_ANSWER_REVIEW_WORKBENCH_GUIDE.md) |
| Attach a human note to an exact saved passage | Validate frozen source IDs, SHA-256, Unicode offsets, and quote; keep immutable retry-safe notes after corpus changes and restart | [Exact frozen-evidence annotations](docs/guides/EVIDENCE_ANNOTATIONS_GUIDE.md) |
| Author an exact-source note in a normal browser | Choose a frozen span, preview your note without writes, explicitly save, and reopen the exact persisted quote with retry-safe identity | [Frozen annotation workbench: user/API/Python/portfolio guide and actual browser GIF](docs/guides/FROZEN_ANNOTATION_WORKBENCH_GUIDE.md) |
| Read saved human feedback in a normal browser | Open a completed run's notebook, page independent review/annotation histories, and highlight an annotation's exact occurrence in its frozen source | [Human-review notebook and actual browser GIF](docs/guides/HUMAN_REVIEW_NOTEBOOK_GUIDE.md) |
| Take the complete human-review notebook offline | Download JSON/literal Markdown with frozen evidence and both entire opinion histories in one bounded read-only snapshot, not just visible pages | [Portable notebook: API/Python/browser/portfolio guide and executed illustration](docs/guides/PORTABLE_REVIEW_NOTEBOOK_GUIDE.md) |
| Find a previous run after restart | Page through saved query previews and recorded states, then follow events/export links | [Run history](docs/guides/RUN_HISTORY_GUIDE.md) |
| Remember a fragment of an earlier original question | Search full saved questions literally before state/cursor pagination, even beyond the preview; keep the selection through native review navigation | [Original-question search: browser/API/Python/portfolio and measured GIF/still/text](docs/guides/SAVED_QUESTION_SEARCH_GUIDE.md) |
| Find a saved answer in a normal browser | Preserve state/cursor selection, validate a complete capture, follow frozen sources and download existing artifacts without rerunning | [Saved-run browser, API/Python guide and actual browser GIF](docs/guides/SAVED_RUN_BROWSER_GUIDE.md) |
| Review changes between two completed runs | Choose an explicit baseline in the native browser, compare recorded outputs side by side, swap direction and open exact frozen sources | [Saved-run comparison workbench: browser/API/Python/portfolio](docs/guides/SAVED_RUN_COMPARISON_WORKBENCH_GUIDE.md) |
| Check whether saved source chunks still match the local corpus | Read unchanged/changed/missing findings in frozen rank order, without regenerating or rewriting evidence | [Corpus drift and measured demo](docs/guides/CORPUS_DRIFT_GUIDE.md) |
| Demonstrate your engineering work | Use synthetic notes, review warnings, save artifacts, and explain limitations | [Portfolio walkthrough](docs/guides/RESEARCH_WORKFLOW_GUIDE.md#6-present-a-portfolio-demonstration) |
| Catch retrieval regressions before a release | Compare real BM25/hybrid rankings on labeled passages and enforce per-retriever quality gates | [Offline benchmarks](docs/guides/RETRIEVAL_BENCHMARK_GUIDE.md) |
| Find losses hidden by an unchanged average | Fail on any case that loses recall when switching retrievers | [Paired recall gate](docs/guides/PAIRED_RECALL_GUIDE.md) |
| Extend ingestion or retrieval | Explicitly wire Python connectors, ranking helpers, or screening utilities | [Categorized catalog](docs/README.md) |

## Import references from your search

[![Executed offline import: RIS + CSL-JSON with an overlapping paper, preview, commit and idempotent re-import](docs/assets/reference-import.png)](docs/assets/reference-import.gif)

Choose **Import references** from saved collections (or **Import more references into
this collection** on a collection page). Upload up to five files exported from PubMed
(MEDLINE/NBIB), Embase, Scopus, Web of Science, Zotero, Mendeley or EndNote (RIS,
CSL-JSON, CSV/TSV with ASReview-style columns) and preview first: per file you see the
detected format, records read, every skipped record with its reason and line number,
duplicates within the import and against the collection (exact DOI, PMID, identical
content, then a conservative title + year rule) and the papers that would be added. Only
an explicit **Import** stores new papers, adds them through the atomic collection store
and saves an import record with counts per file; each paper keeps its file, record and
original identifiers. `POST /collections/imports/preview` and `POST /collections/imports`
do the same over JSON or multipart.

Existing papers and members are never deleted, overwritten or reordered, and re-importing
a file reports duplicates instead of doubling the collection. Include/exclude labels in
the files are counted and ignored, so every imported paper starts unscreened. The
[complete guide](docs/guides/REFERENCE_IMPORT_GUIDE.md) has field-mapping tables, export
steps for common tools, limits and troubleshooting. The opt-in GIF is a **generated
illustration of executed offline output**, not browser footage; the
[measured transcript](docs/assets/reference-import.txt) is the text alternative.

## Build a paper collection in your browser

[![Measured native collection creation, atomic failures and restart](docs/assets/collection-builder.png)](docs/assets/collection-builder.gif)

Choose **Create a paper collection** from the corpus explorer or saved collections.
Filter one bounded page, check the exact papers yourself, name the selection,
then explicitly create it. Nothing is selected by default or carried silently
across pages. Atomic storage rejects missing papers and duplicate names; a 303
opens persisted membership with screening/search/worksheet links.

The [complete guide and reproducible offline demo](docs/guides/NATIVE_COLLECTION_BUILDER_GUIDE.md)
cover exact control-character IDs, restart, same-origin writes, finite bounds
and local/trusted privacy. The opt-in GIF is a **measured-output Pillow
illustration, not browser footage** or scientific findings; a
[text alternative](docs/assets/collection-builder.txt) records executed outcomes.
No models, retrieval, network or agent events run during creation, and membership
does not freeze paper contents.

## Edit a collection without deleting papers

[![Measured native editing, stale-save rejection and preserved history](docs/assets/collection-editor.png)](docs/assets/collection-editor.gif)

Choose **Edit collection name and membership** from a saved collection or list
card. Check explicit additions/removals, rename, preview the complete result,
then save. Filtering candidates never removes unchecked or off-page members.
Revision-checked atomic saves reject stale replays. Removing membership leaves
documents, frozen evidence, events and human opinion history intact; even a
rename makes earlier screening decisions stale.

The [complete browser/API/Python and portfolio guide](docs/guides/NATIVE_COLLECTION_EDITOR_GUIDE.md)
includes an executed credential-free demo, restart checks and finite limits.
The opt-in GIF is a **measured-output Pillow illustration, not browser footage**;
its [text alternative](docs/assets/collection-editor.txt) records actual results.
No models, retrieval, network or agent events run while editing.

## Explicitly screen a paper in your browser

[![Measured synthetic native screening: three decisions, rejected writes and restart recovery](docs/assets/human-screening-workbench.png)](docs/assets/human-screening-workbench.gif)

From a saved collection member, choose **Open explicit human screening form**,
read its exact paper/source context, then submit include/exclude/unsure with your
own reason. A local 303 redirect rereads the persisted decision and recent
append-only history. Stale revisions fail instead of overwriting; GET never
writes, and labels do not change retrieval selection implicitly.

This is for **local/trusted use**, not authenticated reviewer approval.
Strict same-origin browser writes, bounded form parsing and escaped script-free
HTML preserve the original JSON API. No models, network, automatic screening or
scientific validation are involved. ASReview LAB informed the workflow only,
not parity or a dependency. The [complete guide and offline demo](docs/guides/HUMAN_SCREENING_WORKBENCH_GUIDE.md)
reproduce this **measured-output illustration, not browser footage**.
The still makes animation opt-in; an [exact text alternative](docs/assets/human-screening-workbench.txt)
is available.

## Screen the most likely relevant papers first

[![Executed synthetic screening prioritization: cold start, learned order, browser queue and simulation](docs/assets/screening-priority.png)](docs/assets/screening-priority.gif)

On a saved collection, choose **Most likely relevant first** to open an opt-in,
read-only queue of the members still needing your decision. A deterministic,
offline TF-IDF + multinomial Naive Bayes model learns only from your current
include and exclude decisions; each card shows its rank, score and contributing
terms beside a link to the unchanged decision form.
`GET /collections/{collection_id}/screening-priority?collection_revision=N` returns
the same order as JSON. Before one include and one exclude exist, saved order is
kept and no score is invented. Nothing records, changes or suggests a decision.

On a templated synthetic set (100 papers, 20 relevant, mostly near misses), a
simulated reviewer found 19 of 20 relevant papers after a median of 25.5 papers in
prioritized order versus 94 in saved order across ten shuffles (median WSS@95 0.695
vs 0.01). That is synthetic evidence of the mechanism, not a recall guarantee. The
ordering itself reports no stopping signal; the separate advisory stopping rules below
do, under stated assumptions.
The [complete guide](docs/guides/SCREENING_PRIORITIZATION_GUIDE.md) gives exact
formulas, the API, cold start, limits and an ASReview/Covidence/Rayyan comparison.
The opt-in GIF is a **generated illustration of executed output**, not browser
footage; the [measured transcript](docs/assets/screening-priority.txt) is the text
alternative.

## Recheck exclusions against included papers

Were similar papers screened differently? Choose **Recheck exclusions against
included papers** on a saved collection. The read-only list pairs each current
single-reviewer exclusion with its closest overlapping inclusion, shows the
shared terms, and keeps unmatched papers visible. Open the original reason and
history before deciding whether to revise a label. Nothing changes automatically.

See the [browser, API and Python guide](docs/guides/SCREENING_RECHECK_GUIDE.md),
[four-frame synthetic demo](docs/assets/screening-recheck.gif) or
[text transcript](docs/assets/screening-recheck.txt).

## Decide when to stop screening, with evidence

[![Executed synthetic stopping rules: SAFE checkpoint, seeded sample, buscar p-values and advisory checks](docs/assets/screening-stopping-rules.png)](docs/assets/screening-stopping-rules.gif)

On a saved collection, choose **When could you stop screening?** to read three
published stopping rules over your recorded human decisions: ASReview's consecutive
irrelevant records (N records or a % of the collection), a SAFE-style checkpoint (key
papers found, twice the estimated relevant count and a minimum share screened, plus that
run), and buscar's test. For buscar you choose a seed, screen a reproducible SHA-256
random sample of the still-unscreened members in the listed order, and get an exact
hypergeometric p-value for H0 "recall < target", a recall estimate, a lower bound and
how many more irrelevant sample records would be needed.
`GET /collections/{collection_id}/screening-stopping?collection_revision=N` returns the
same assessment as JSON.

In the synthetic demo (100 papers, 20 relevant) the SAFE checkpoint is met after 43
prioritized decisions; then 44 sampled records, all irrelevant, give p = 13/266 = 0.049 <
0.05 and recall >= 0.952 at 95% confidence, with 13 papers never screened. It is
**strictly advisory**: nothing is recorded, excluded or stopped, decision times are
treated as a disclosed and checked assumption, and every response lists its assumptions
and limitations. The [complete guide](docs/guides/SCREENING_STOPPING_RULES_GUIDE.md)
derives every number by hand and compares ASReview LAB, SAFE, buscar and ASReview
Insights. The opt-in GIF is a **generated illustration of executed output**, not browser
footage; the [measured transcript](docs/assets/screening-stopping-rules.txt) is the text
alternative.

## Screen independently with two blind reviewers

[![Executed synthetic dual-reviewer screening: blind queues, conflicts, an append-only resolution and Cohen's kappa](docs/assets/dual-reviewer-screening.png)](docs/assets/dual-reviewer-screening.gif)

On a saved collection, each person chooses **Screen independently under your own
reviewer label** and decides every paper under a pseudonymous label such as `r1`.
Blind mode is on by default: until you decide a paper, your queue, decision form,
history and prioritized order reveal nothing about other reviewers' decisions on it,
and the team views are refused. A lead then turns blind mode off deliberately,
reviews the **conflicts** and records an **append-only resolution** that becomes the
paper's final decision without rewriting either reviewer's decision.

`GET /collections/{collection_id}/screening-agreement` reports confusion counts,
observed agreement, Cohen's kappa with a 95% CI (Fleiss-Cohen-Everitt standard error),
PABAK and the Landis-Koch band (with its caveat) as JSON, Markdown or CSV, and the
existing progress report gains PRISMA-style team counts. In the synthetic demo two
reviewers agree on 9 of 12 papers: kappa 0.532 (95% CI 0.103 to 0.962), PABAK 0.625;
resolving two conflicts leaves those numbers unchanged. Existing unlabeled decisions
keep working as the reviewer `default` through additive tables.

The [complete guide](docs/guides/DUAL_REVIEWER_SCREENING_GUIDE.md) covers exactly what
blind mode hides and when it lifts, the API, formulas, limits and a Covidence, Rayyan,
ASReview and Cochrane/PRISMA comparison. Labels are not authentication and blind mode is
not access control. The opt-in GIF is a **generated illustration of executed output**,
not browser footage; the [measured transcript](docs/assets/dual-reviewer-screening.txt)
is the text alternative. No models, retrieval or network calls are involved.

## Draw the PRISMA 2020 flow diagram from your records

[![Executed synthetic PRISMA 2020 flow: RIS + CSL-JSON import with an overlapping paper, screening with reasons and the rendered diagram](docs/assets/prisma-flow.png)](docs/assets/prisma-flow.gif)

Choose **PRISMA 2020 flow diagram** on a saved collection, or call
`GET /collections/{collection_id}/prisma-flow?collection_revision=N&format=svg`. Records
identified per uploaded file, duplicates and skipped records come from the saved
[reference-import](docs/guides/REFERENCE_IMPORT_GUIDE.md) records; records screened and
excluded (with exact reasons) come from **resolved** human decisions only: current
include/exclude decisions, or final team outcomes once named reviewers exist, and nothing
while blind mode is on. One screening stage is recorded, so the full-text boxes pass
through (dashed, †) until you supply counts, which every output labels as user-supplied (‡);
counts that break the arithmetic fail with 422 and the equation that failed.

In the synthetic demo two exports with one overlapping paper give 8 records identified,
1 duplicate and 1 untitled record removed, 6 screened, 3 excluded for two exact reasons and
3 included, and every output carries the collection revision and a digest of the flow data.
Downloads come as a standalone [SVG](docs/assets/prisma-flow-diagram.svg) (no scripts, styles or
external fonts), Mermaid, Markdown, JSON with import, member and decision provenance, and the
PRISMA2020 package's CSV template for its Shiny app. The
[complete guide](docs/guides/PRISMA_FLOW_DIAGRAM_GUIDE.md) compares Covidence, Rayyan, the
PRISMA2020 R package and ASReview, and documents every box, override, check and error. The
opt-in GIF is a **generated illustration of executed output** plus a browser rendering of
the demo's SVG; the [measured transcript](docs/assets/prisma-flow.txt) is the text alternative.
No models, retrieval or network calls are involved.

## Appraise risk of bias (Cochrane RoB 2 & ROBINS-I)

![Cochrane Risk-of-Bias offline workflow illustration](docs/assets/risk-of-bias.gif)

Appraise included RCTs with **Cochrane RoB 2** (5 domains) or non-randomized studies with
**ROBINS-I** (7 domains) via `PUT /collections/{id}/risk-of-bias/{doc_id}`. Overall judgments
follow the deterministic Cochrane worst-domain rules, optional domain quotes are verified
verbatim against the paper's stored text (HTTP 422 on mismatch), two-reviewer RoB 2 appraisals
report exact Cohen's kappa and surface conflicts for named `/consensus` resolution, and
`GET /collections/{id}/risk-of-bias` exports standalone sandboxed **`robvis`-style Traffic-Light
SVGs**, formula-safe CSV, Markdown, or JSON with a SHA-256 `summary_digest`. See the
[complete Risk-of-Bias guide](docs/guides/RISK_OF_BIAS_GUIDE.md).

## Pool studies in a meta-analysis

![Forest plot of 13 BCG vaccine trials and measured demo output](docs/assets/meta-analysis.gif)

`POST /meta-analysis` takes 2x2 counts, means with SDs, or published effects and returns the
pooled effect with its 95% interval, weights, Q, I², tau² and a prediction interval, or an SVG
forest plot or CSV. `POST /collections/{id}/meta-analysis` reads the numbers from the collection's
extraction records, so each one keeps its verified quote. Fixed-effect and random-effects models
(REML, DerSimonian-Laird, Paule-Mandel) are tested against output published by metafor and
statsmodels; the guide prints two examples next to metafor's numbers. Studies that cannot
contribute are listed with the reason, and nothing is pooled from a single study. Whether the
studies are comparable enough to pool remains your decision. See the [meta-analysis
guide](docs/guides/META_ANALYSIS_GUIDE.md).

## Rate the certainty of evidence with GRADE

![Summary of Findings table and measured demo output](docs/assets/grade-summary.gif)

```bash
scholar-rag-grade request.json --format html > table.html
```

This command and `POST /grade/summary-of-findings` turn your judgements into a Summary of
Findings table. You judge the five reasons to lower and the three to raise the certainty of each
outcome, with a written reason for every level; the certainty is the sum. A pooled risk ratio or
odds ratio and a baseline risk give the risk and the difference per 1000 people, tested against
examples printed in the Cochrane Handbook. I², the prediction interval, decision thresholds and
the weight of high-risk studies appear beside your judgement, also when they disagree with it. A
pooled study at critical risk of bias is named, with the advice to pool again without it. The
table supports a human judgement; it is not an automatic GRADE rating. See the [GRADE
guide](docs/guides/GRADE_SUMMARY_OF_FINDINGS_GUIDE.md).

![Funnel plot of 16 magnesium trials, with the one that changes the conclusion marked](docs/assets/meta-sensitivity.gif)

`"sensitivity": true` repeats the analysis without each study in turn and flags the studies whose
removal changes whether the interval includes no effect, or the direction of the effect. It also
adds Egger's regression test for funnel plot asymmetry, and `?format=funnel` draws the plot.
Asymmetry has several causes, so the result lists them instead of declaring publication bias. See
the [sensitivity guide](docs/guides/META_ANALYSIS_SENSITIVITY_GUIDE.md).

## Extract data from included studies

[![Executed offline extraction: PICO form, quoted values with a fabricated model quote dropped, blind double extraction resolved by consensus, CSV evidence table](docs/assets/data-extraction.png)](docs/assets/data-extraction.gif)

Define a versioned extraction form per collection (text, number, integer, boolean, enum
and date fields with units, instructions and required flags; edits append versions and
saved records keep theirs). Each extractor records typed values for a paper, and every
reported value cites a quote that must equal the paper's stored text at exact Unicode
code-point offsets under a pinned SHA-256: no normalization, trimming or fuzzy search, and
"not reported" is an explicit answer. `POST .../extraction/suggestions/{document_id}` asks
the routed model (for example GPT-6.2 Sol, Claude Opus 5.5, Gemini 4 Neon or Kimi K3.1 Pro)
for values with quotes; fabricated or ambiguous quotes are dropped and reported, and the
rest stay pending until the extractor accepts or rejects each one. Double extraction stays
blind until every started record is complete, then a named reviewer resolves each
disagreement. `GET .../extraction/evidence-table` exports one row per included paper as
JSON or apostrophe-prefixed CSV, and `/explore/collections/extraction` shows the form,
progress and downloads read-only.

Values are human transcriptions, not verified findings; nothing computes effect sizes.
The [complete guide](docs/guides/DATA_EXTRACTION_GUIDE.md) compares Covidence, Elicit,
SRDR+, PaperQA2 and the Cochrane Handbook and documents every endpoint, limit and error.
The opt-in GIF is a **generated illustration of executed offline output**, not browser
footage; the [measured transcript](docs/assets/data-extraction.txt) is the text
alternative.

## Browse papers and passages without generating

![Actual browser frames of the synthetic corpus explorer](docs/assets/corpus-explorer.gif)

`GET /explore` connects filtered document discovery to exact-scope passage
pages using script-free native forms and links. These are actual browser
screenshots of synthetic data, not a continuous recording or scientific claims.
The [complete guide and offline demo](docs/guides/CORPUS_EXPLORER_GUIDE.md)
cover restart, bounds, privacy, errors, and GIF reproduction.

## Read the surrounding source, not just an isolated passage

![Measured synthetic offline source-context reading](docs/assets/source-context.gif)

Choose **Read surrounding source context** in the corpus explorer, or call
`GET /documents/context` / `SQLiteSourceContext.read` with exact document and
chunk IDs. The selected passage stays anchored among up to five stored neighbors
per side, in validated numeric source order rather than lexicographic chunk-ID
order. Missing/ambiguous ordering fails explicitly; provenance and truncation
remain visible. Native links/forms preserve the original passage page.

This reads the **current corpus**, not frozen saved evidence or automatically
expanded retrieval. No models, network, events or corpus writes occur during
reads. The [complete guide](docs/guides/SOURCE_CONTEXT_GUIDE.md) covers bounds,
errors, restart/edits, privacy, and reproducing this actual-output illustration
with an isolated synthetic database. It is not a screen recording or a quality
benchmark.

## Find a saved answer and its frozen sources

[![Static preview of the actual synthetic saved-run browser](docs/assets/saved-run-browser.png)](docs/assets/saved-run-browser.gif)

Choose **Browse saved runs** in `/explore`, filter exact recorded states and
follow stable first-event-ID pagination. **Inspect saved evidence** opens a
bounded validated capture, with native citation links and JSON/Markdown/offline
HTML downloads. `DONE` is not a promise of exportability; incomplete and legacy
traces have honest errors. History return filters and mount prefixes survive
navigation; frozen passages stay readable after current-corpus deletion.

No scripts, models, retrieval, corpus reads or event writes run while opening
frozen evidence. The [complete browser/API/Python and portfolio guide](docs/guides/SAVED_RUN_BROWSER_GUIDE.md)
reproduces the measured offline workflow and the [four actual browser frames](docs/assets/saved-run-browser.gif).
The still preview makes animation opt-in; the GIF is a screenshot sequence,
not a continuous recording, benchmark or scientific result.

### Search the complete saved original question

[![Measured synthetic original-question matching beyond the preview, pagination and restart](docs/assets/saved-question-search.png)](docs/assets/saved-question-search.gif)

Use **Original question contains (literal)** in saved history, or
`GET /runs?question=GraphRAG`. Search is case-sensitive, accepts 1-200 Unicode
code points and checks the complete first PLANNING question, not just its
300-character preview. State filtering and stable pagination still apply;
reader, comparison, notebook and authoring return links keep the selection.
There is no answer-body search, relevance scoring, model call or event write.

The [complete guide](docs/guides/SAVED_QUESTION_SEARCH_GUIDE.md) documents exact
Unicode/legacy/error behavior, limits and URL privacy. The opt-in GIF is an
**executed synthetic-output illustration, not browser footage**; its
[text alternative](docs/assets/saved-question-search.txt) records the measurements.

### Compare two saved answers without rerunning

[![Executed synthetic comparison measurements: 16 events and one shared, added and removed source pair](docs/assets/saved-run-comparison-workbench.png)](docs/assets/saved-run-comparison-workbench.gif)

Choose **Compare saved runs** or **Use as comparison baseline** in saved-run
history. Native GET controls preserve exact IDs, including controls and slashes;
inspect query/scope/configuration/provider-model/answer/evidence changes side by
side, explicitly swap direction, or compare a run to itself. Source links open
that side's precise frozen rank and retain the original history page.

The [complete user/API/Python/portfolio guide](docs/guides/SAVED_RUN_COMPARISON_WORKBENCH_GUIDE.md)
reproduces this **measured-output Pillow illustration, not browser footage**;
an [exact text transcript](docs/assets/saved-run-comparison-workbench.txt) is
available. The static preview makes animation opt-in. Bounded read-only events
and fail-closed HTML add no model calls, retrieval, writes or migration.
No-change is not a quality verdict, safe-release decision, full trace equality
or a fair A/B experiment. The existing JSON comparison API is unchanged.

### Inspect human feedback beside that answer

[![Actual synthetic human-review notebook preview](docs/assets/human-review-notebook.png)](docs/assets/human-review-notebook.gif)

Choose **Human-review notebook** from a saved-run entry or its evidence reader.
Read exact append-only decisions/comments and annotations, page each history
independently, then follow a stable annotation into its full frozen source with
only the recorded occurrence highlighted. Human opinions remain separate from
model grounding and scientific truth; no browser writes or model calls occur.
The [user/portfolio guide](docs/guides/HUMAN_REVIEW_NOTEBOOK_GUIDE.md) reproduces
this actual screenshot sequence, including corpus deletion/restart checks.

### Author your own saved-answer verdict

[![Actual native browser view of the synthetic saved answer](docs/assets/saved-answer-review-workbench.png)](docs/assets/saved-answer-review-workbench.gif)

Choose **Review this saved answer** from its reader or notebook. Inspect both
warning sets and full frozen passages, explicitly choose accepted/needs_revision/
rejected, enter your comment and optionally select actual frozen IDs. Preview
without writes, then **Save review** for a same-origin POST and a 303 to that
precise persisted UUID. Exact retries preserve sequence/time; different content
under the same UUID conflicts. The original JSON API and notebook pagination
are unchanged. No models, retrieval, event changes, automatic acceptance or
authenticated approval are implied.

The [complete user/API/Python/portfolio guide](docs/guides/SAVED_ANSWER_REVIEW_WORKBENCH_GUIDE.md)
reproduces the guarded synthetic HTTP workflow and four actual browser renderings
of those already-executed responses, not recorded/live-click browser footage or a
scientific result. HTTP persistence is verified separately. A
[text alternative](docs/assets/saved-answer-review-workbench.txt) is available;
the still makes animation opt-in.

### Preview and save an exact frozen-source note

[![Actual native browser view of the synthetic frozen source](docs/assets/frozen-annotation-workbench.png)](docs/assets/frozen-annotation-workbench.gif)

Choose **Annotate this exact frozen passage** in the saved evidence reader, or
select a source in its notebook. Explicit Unicode code-point offsets distinguish
repeated wording. Preview the highlighted occurrence and your own note, then
press **Save annotation** for a same-origin POST and a 303 to the persisted
exact-quote view. GET/preview never write; unchanged UUID retries retain the
original record and timestamp. No model, retrieval or current-corpus read runs.

The [complete guide and isolated demo](docs/guides/FROZEN_ANNOTATION_WORKBENCH_GUIDE.md)
cover API/Python use, return pagination, bounds and local/trusted deployment.
This opt-in GIF contains actual synthetic browser screenshots, not continuous
footage or scientific claims; a [text alternative](docs/assets/frozen-annotation-workbench.txt)
records executed outcomes. There is no authentication or scientific validation.

### Take the complete review notebook offline

[![Executed synthetic notebook export: 23 human reviews and 23 annotations remain separate from model grounding](docs/assets/portable-review-notebook.png)](docs/assets/portable-review-notebook.gif)

Choose **Download complete notebook (JSON/Markdown)** on that notebook.
`GET /runs/{run_id}/notebook` reads frozen evidence and both whole histories
in one read-only snapshot, retaining original sequences, UUIDs, decisions,
timestamps, exact quotes/offsets/digests and source provenance. The query-addressed
native links preserve opaque IDs and mount prefixes. Fixed record/UTF-8 limits
return 413 rather than a partial notebook; ordinary paginated APIs are unchanged.

The [complete guide and portfolio walkthrough](docs/guides/PORTABLE_REVIEW_NOTEBOOK_GUIDE.md)
reproduces an offline demo with 23 reviews/23 annotations versus 20 on each
default page, unchanged exports after corpus deletion/restart, and JSON that
reproduces Markdown after removing the database. Human opinions are not
scientific validation or authenticated peer review. The opt-in GIF is an
executed-output Pillow illustration, not browser footage; a
[text transcript](docs/assets/portable-review-notebook.txt) is also available.

## Read saved evidence without the server

![Measured synthetic offline HTML evidence reader](docs/assets/offline-evidence-reader.gif)

`GET /runs/{run_id}/export?format=html` saves a single script-free file with
browser-native citation links, collapsible trace, Find and Print support.
Proposed references are distinguished from accepted-by-recorded-grounding IDs;
missing references stay explicit. Full frozen passages, scores, paths, metadata
and digests remain available after corpus deletion and restart. This measured
synthetic illustration is not a screen recording or scientific validation.
The [complete API/Python guide](docs/guides/OFFLINE_EVIDENCE_READER_GUIDE.md) covers
hash-only CSS CSP, literal text safety, the fail-not-truncate 4 MiB cap, privacy,
workflow sources and reproducible artifacts. JSON remains the default.

## Compare retrieval policies without generating

![Measured synthetic offline retrieval-policy comparison](docs/assets/retrieval-comparison.gif)

`POST /research/compare-retrieval` compares exactly two named baseline/candidate
policies using the real preview path. Full passages, plans, effective limits,
minimum assessments, exact identity/provenance changes and context byte
sizes/digests remain inspectable in bounded JSON/Markdown downloads. No fake or
live generation, events, or corpus writes occur. Two awaits can see concurrent
corpus changes: this is not a controlled experiment or a quality metric.
The [API/Python and portfolio guide](docs/guides/RETRIEVAL_COMPARISON_GUIDE.md)
reproduces this actual-output illustration, not a screen recording.

## Catch a lost case even when mean recall holds steady

![BM25 and hybrid tie at 0.70, but hybrid loses images and gains checks](docs/assets/paired-recall.gif)

In this synthetic run, hybrid finds a review passage but misses the image
passage BM25 found. Both means pass. `--guard-recall bm25 hybrid` fails the
run and lists the lost case ID without printing the query. The
[paired recall guide](docs/guides/PAIRED_RECALL_GUIDE.md) reproduces the
animation from real offline scores and shows how to gate your own labels.
If a code change hurts both retrievers at once, `--baseline-report` finds it by
[comparing with an earlier run](docs/guides/PAIRED_RECALL_GUIDE.md#compare-with-an-earlier-run).

## Inspect near-duplicate evidence before generating

![Measured synthetic offline evidence collapse](docs/assets/near-duplicate-evidence.gif)

`near_duplicate_threshold` reuses the existing lexical collapser after reranking,
before paper quotas and minimum-document assessment. The measured fixture drops
five passages to three and changes context from 435 to 264 UTF-8 bytes, with zero
model/network calls. Threshold `1` means equal meaningful-term sets, not identical
text. Similar passages may contain important differences: inspect a baseline and
the [complete guide](docs/guides/NEAR_DUPLICATE_COLLAPSE_GUIDE.md), not a scientific
equivalence claim. Omission leaves existing behavior unchanged.

## Find exact wording without ranking

![Browser passage search illustrated from actual synthetic offline output](docs/assets/browser-passage-search.gif)

Choose **Search passages** or **Search this paper** in `/explore`. Native GET
forms reuse `SQLiteLiteralSearch` and `POST /research/search`, showing escaped
first-match highlights, exact Unicode offsets and bounded excerpts in stable
ID order. Narrow to one paper or saved collection, follow the exact result
into source context, and return to the same search page without losing scope.
Invalid/empty scopes never become whole-corpus searches.

No scripts, retrieval, generation, events or corpus writes occur. GET queries
appear in URLs/history/logs. The [complete browser/API/Python guide](docs/guides/BROWSER_PASSAGE_SEARCH_GUIDE.md)
covers limits, errors, privacy and reproducible offline output. This generated
actual-output illustration is not a recording or quality benchmark; the
[existing literal API contract](docs/guides/LITERAL_SEARCH_GUIDE.md) is unchanged.

## Compare selected papers before generating

[![Executed synthetic browser-worksheet output illustration](docs/assets/browser-worksheet.png)](docs/assets/browser-worksheet.gif)

Choose **Build research worksheet** in `/explore`, or start with **Inspect this
paper in a worksheet** on a document page. A script-free native form inspects
up to five questions against each of up to ten selected papers. Follow the
question-by-paper grid into excerpts, provenance and exact current-source links,
or submit for JSON/Markdown/spreadsheet-safe CSV downloads. CSV retains empty
cells and provenance and reversibly prefixes every text field with an apostrophe.
See the [CSV contract and executed illustration](docs/guides/RESEARCH_WORKSHEET_GUIDE.md#spreadsheet-safe-csv-contract).
No model calls, saved runs, or corpus writes occur.

This extends `POST /research/worksheet`, not its retrieval algorithm. Passages
are not answers or scientific judgments; each submission reruns retrieval
against the current corpus, not a frozen result. The [complete browser/API/Python
and portfolio guide](docs/guides/RESEARCH_WORKSHEET_GUIDE.md) covers bounds,
errors, privacy and reproduction. The linked GIF illustrates measured synthetic
output, not browser screenshots, a recording or a quality benchmark.

## Browse saved collections and human screening

![Executed synthetic collection-browser output illustration](docs/assets/collection-browser.gif)

Choose **Browse saved collections** in `/explore`. Inspect current membership,
human statuses/counts/reasons and stale decisions, then follow exact paper/source
readers or open collection-scoped search and worksheet forms. Revision-bound
links download the existing screening JSON/CSV and duplicate JSON/Markdown.
Membership is not screened inclusion; separate requests are not one snapshot.
No models, network or writes run during these collection reads. The
[complete end-user/API/Python and portfolio guide](docs/guides/COLLECTION_BROWSER_GUIDE.md)
covers bounds, errors, privacy and reproduction. The GIF illustrates executed
synthetic output, not a recording or benchmark.

## Inspect duplicate candidates without losing papers

![Measured synthetic offline collection duplicate inspection](docs/assets/collection-duplicates.gif)

`GET /collections/{collection_id}/duplicates?collection_revision=N` and
`SQLiteCollectionDuplicates.inspect` inspect at most 100 saved members using
existing DOI/title heuristics. Complete JSON and literal-safe Markdown preserve
exact IDs, raw title/source/DOI, cluster-building reasons and every singleton.
Both formats must fit 256 KiB; oversized evidence fails rather than being clipped
into a match. One read-only snapshot ties membership and metadata together.

No papers are deleted, hidden, relabeled or automatically selected; no model,
network, retrieval or event writes occur during inspection. Transitive groups
and conflicting metadata are candidates, not proof of the same scientific work.
The [API/Python and portfolio guide](docs/guides/COLLECTION_DUPLICATES_GUIDE.md)
reproduces this actual-output illustration, not a browser recording or benchmark,
and hands explicit human-chosen IDs to preview or screening.

## Screen papers before retrieving evidence

![Measured synthetic human paper-screening workflow](docs/assets/paper-screening.gif)

Collection screening saves human labels and reasons without generation or agent
events. Resume after restart, inspect stale decisions after a collection edit,
and explicitly pass current included IDs to retrieval. It is not automated
screening or scientific validation. The [complete guide](docs/guides/PAPER_SCREENING_GUIDE.md)
includes API/Python usage, revision conflicts, privacy limits, and GIF reproduction.

## Inspect human screening decision history

![Executed synthetic screening-history output illustration](docs/assets/screening-history.gif)

Choose **Inspect human decision history** on a collection member. Each new
successful submission appends its original reason, timestamp and revisions in
the same transaction as the latest decision. Bounded query-selected JSON,
Python and script-free browser readers expose the first retained revision
without backfilling legacy decisions. Historical includes never imply current
inclusion; removed/re-added members retain stale semantics. Existing queue and
export shapes remain unchanged.

The [complete user/API/Python and portfolio guide](docs/guides/SCREENING_HISTORY_GUIDE.md)
covers legacy boundaries, concurrency, pagination, errors, privacy and reproduction.
The GIF illustrates executed synthetic offline output, not browser frames or a
scientific benchmark. Reads run no model, network, retrieval or storage writes.

## Export complete human screening results

![Measured synthetic offline screening-result exports](docs/assets/screening-exports.gif)

`GET /collections/{collection_id}/screening/export?collection_revision=N&format=json|csv`
downloads all current members, labels, reasons, timestamps, revisions and counts
in one read transaction. Stale includes never become current retrieval IDs.
CSV text cells use a reversible apostrophe prefix; oversized full downloads fail
instead of silently dropping rows. This measured synthetic/offline illustration
is not a live UI, active learning, a PRISMA audit or frozen paper contents.
The [complete API/Python guide](docs/guides/SCREENING_EXPORT_GUIDE.md) covers
escaping, limits, errors, privacy, peer workflow attribution and reproduction.

## Save an auditable human screening progress report

[![Executed synthetic screening progress report preview](docs/assets/screening-progress-report.png)](docs/assets/screening-progress-report.gif)

Choose **Human screening progress JSON/Markdown** under a collection's
**Revision-bound downloads**. `GET /collections/{collection_id}/screening-report`
requires the current revision and derives a complete report from one existing
screening export. Current includes/excludes are resolved; unsure, unscreened
and stale opinions still need human review. Exact case/whitespace-sensitive
reason groups retain every excluded member ID, original reason and the complete
source snapshot, with a digest identifying those exact values.

The [user/API/Python and portfolio guide](docs/guides/SCREENING_REPORT_GUIDE.md)
reproduces nine synthetic members despite one visible row: five resolved,
four needing review, and four current exclusions in reason groups `[2, 1, 1]`.
It measures restart-identical bytes, explicit revision conflicts, and zero
models/network/retrieval/writes. This is not PRISMA, automatic screening,
deduplication, scientific validation or a recall/stopping estimate.
The static preview links to an opt-in **generated illustration of executed
output**, not browser footage; the
[measured transcript](docs/assets/screening-progress-report.txt) is also available.

## Export cited sources to a reference manager

![Measured synthetic offline saved bibliography export](docs/assets/saved-bibliography.gif)

`GET /runs/{run_id}/bibliography` downloads BibTeX from only the completed saved
answer's cited chunks, deduplicated by exact document ID in frozen rank order.
Add `?format=json` for captured metadata, cited-chunk mappings, and explicit
conflict/empty-citation warnings. No current corpus, model, or DOI service is
consulted. Metadata is unverified; review before import, not by compiling LaTeX.
The [complete guide](docs/guides/SAVED_BIBLIOGRAPHY_GUIDE.md) includes offline
API/Python usage and reproduction of this actual-output illustration.

## Keep human notes on exact frozen quotes

![Measured synthetic offline exact-quote annotations](docs/assets/evidence-annotations.gif)

`POST /runs/{run_id}/annotations` saves a human note at an exact Unicode
character span in completed frozen evidence. Repeated phrases stay tied to
their selected occurrence; UUID retries are idempotent and changed payloads
conflict instead of overwriting. GET recovers bounded history after restart
even when the current corpus is removed. No model, retrieval, or agent-event
write is involved. A note is an opinion and a quote is provenance, not proof.
The [complete API/Python guide](docs/guides/EVIDENCE_ANNOTATIONS_GUIDE.md) covers
selectors, errors, privacy, and reproduction from measured synthetic results.

## Inspect a recorded run

To inspect retrieval **without creating a run**, use `POST /retrieve` or
`await container.runner.preview(...)`. The [retrieval preview guide](docs/guides/RETRIEVAL_PREVIEW_GUIDE.md)
includes a reproducible offline GIF, Python/API examples, exact chunk/rank/path
and context-digest contracts, scope, and errors. This is the shared `/query`
context preparation, not semantic entailment or a promise about a changed corpus.

To block answer generation below a chosen distinct-document count, use
[`min_evidence_documents`](docs/guides/MINIMUM_EVIDENCE_DOCUMENTS_GUIDE.md).
Previews with an unmet minimum keep their passages; queries with an unmet
minimum preserve a diagnostic and snapshot without generating. Operational
preview failures return errors, not partial evidence. Passing a count is not
proof of scientific support.

![Synthetic offline evidence-export walkthrough](docs/assets/evidence-export.gif)

This generated animation illustrates the synthetic offline evidence-export demo,
not a live research UI or a real model's scientific findings. Follow the
[demo reproduction instructions](docs/DEMO.md) to inspect the actual output.

Forgot the run ID? `GET /runs?limit=20` discovers persisted runs with bounded
query previews and creation-ordered pagination. Its recorded state is not a
liveness claim; see [run history and restart recovery](docs/guides/RUN_HISTORY_GUIDE.md).

`GET /runs/{run_id}/export?format=json|markdown|html` reconstructs a completed run from
stored evidence, without another retrieval or generation call. Keep the query,
plan, answer, claims, exact source chunks, trace, and nonsecret model provenance
together for review. The saved context survives corpus changes and restart; this
is not a guarantee of identical output from a new LLM run or a signed audit record.

`POST /runs/{run_id}/reviews` records a bounded human judgment and comment in a
separate SQLite table. `GET /runs/{run_id}/reviews` reads retry-safe, paginated
history after restart without changing the saved answer or events. Acceptance is
an opinion, not factual verification or an authenticated approval. See the
[review guide and actual-output offline GIF](docs/guides/ANSWER_REVIEWS_GUIDE.md).

![Measured synthetic offline corpus-drift report](docs/assets/corpus-drift.gif)

`GET /runs/{run_id}/corpus-drift` compares frozen chunk/document identities and
exact field digests with current persisted chunks in one read-only transaction.
It reports changed or missing evidence without retrieval, generation, or event
writes. “Unchanged” means matching chunk fields, not whole-paper equality or
scientific validity. The [guide](docs/guides/CORPUS_DRIFT_GUIDE.md) includes bounded
API/Python usage and reproduction of this actual-output offline illustration.

## What actually runs

The Python 3.11+ FastAPI service uses a hand-written **Observe -> Decide -> Act**
state machine, not LangGraph. Pydantic validates settings and schemas; HTTPX
connects optional live providers; SQLite stores documents, graph data, and
durable run events. Development checks use ruff, mypy, and pytest.

| Stage | Default behavior |
| --- | --- |
| Ingest | `/ingest/text` normalizes text into fixed-size overlapping chunks and indexes entity co-mentions |
| Plan | Keyword-based intent analysis creates bounded retrieval tasks and a rationale trace |
| Retrieve | Deterministic HyDE template expansion, hash-vector cosine retrieval, BM25, and reciprocal rank fusion |
| Expand | Bounded traversal of an entity co-mention graph; paths are retrieval aids, not reasoning proofs |
| Rerank | Lexical overlap via `AdaptiveReranker`, not a learned cross-encoder |
| Generate and check | A routed provider or the fake adapter; claim/source-ID mapping with token-overlap checks |
| Record | SQLite events and frozen evidence for completed-run exports |

`DenseRetriever` uses `HashEmbeddingModel`: deterministic lexical hash vectors,
**not learned semantic embeddings**. Installing optional ML dependencies does not
switch the API to semantic embeddings or cross-encoder reranking. MMR, multi-HyDE,
query rewriting, screening checklists, metadata boosts, paper chat memory, and
most other cataloged helpers require explicit library integration.

For the exact wiring and storage lifecycle, see [Architecture](ARCHITECTURE.md).
For current model IDs, per-provider overrides, routing, and dated official
sources, use the [provider model guide](docs/guides/PROVIDER_MODELS_GUIDE.md).

The **2026-11-19 America/Los_Angeles** direct review of the official catalogs
adds OpenAI's GPT-6.2 Astra and GPT-6.2 Sol (2026-11-17), which supersede GPT-6 Astra and GPT-6.1 Sol,
and Google's Gemini 4 Neon (2026-11-18), between Gemini 4 Hydrogen and Carbon.
The OpenAI default is `gpt-6.3-astra` (verified 2026-12-13; supersedes
`gpt-6.2-astra` at the same $8 / $40 per 1M list price).
The Anthropic default is now `claude-sonnet-5-6` (verified 2026-12-22).
[Sonnet 5.6](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide)
always uses adaptive thinking. We request low effort and raise the output cap from
1,024 to 4,096 tokens, because thinking and answer text share it. To keep the
previous no-tools behavior, pin
`SCHOLAR_RAG_ANTHROPIC_MODEL=claude-sonnet-5-5` and restart.
The **2026-12-06** lifecycle recheck records Google's deprecation of Gemini 4 Argon
(2026-12-01): from **2026-12-15** every `gemini-4-argon` request is served by
`gemini-4-carbon` at Carbon rates. No repository default selects Argon; replace an
explicit override with `gemini-4-carbon` (direct replacement) or `gemini-4-neon`
(faster, lower per-turn spend) as the
[Argon deprecation notes](docs/guides/PROVIDER_MODELS_GUIDE.md#gemini-4-argon-deprecation) describe.
The [provider guide](docs/guides/PROVIDER_MODELS_GUIDE.md#model-lineup-verified-2026-12-06)
lists the verified lineup with dated list prices, the per-role defaults decision,
and the earlier, separately dated compatibility checks.

| Provider | Repository default | Provider guidance from the dated catalog review (not live-tested here) |
| --- | --- | --- |
| OpenAI | `gpt-6.3-astra` | [OpenAI models](https://developers.openai.com/api/docs/models): [`gpt-6.3-astra`](https://developers.openai.com/api/docs/models/gpt-6.3-astra) (verified 2026-12-13; supersedes `gpt-6.2-astra` and `gpt-6-astra`) is the flagship for complex reasoning and coding, [`gpt-6.2-sol`](https://developers.openai.com/api/docs/models/gpt-6.2-sol) (supersedes `gpt-6.1-sol`) the go-to model for everyday work at lower cost, `gpt-6.1-terra` targets efficient visual/writing work, and `gpt-6-luna` cost-sensitive volume. These are provider descriptions, not implemented vision/tools or measured tradeoffs here. |
| Anthropic | `claude-sonnet-5-6` | The [Claude catalog](https://platform.claude.com/docs/en/models/overview) recommends `claude-opus-5-6` for most workloads and `claude-fable-5-2` for demanding reasoning. This adapter uses the latest Sonnet for bounded text synthesis. |
| Google | `gemini-helium` | [Gemini catalog](https://aistudio.google.com/docs/models): `gemini-4-carbon` is the strongest reasoning model, [`gemini-4-neon`](https://aistudio.google.com/docs/whats-new-gemini-4-neon) (paid tier only) offers complex work with fast end-to-end completion, the deprecated `gemini-4-argon` is served by Carbon from 2026-12-15, and [`gemini-helium`](https://aistudio.google.com/docs/whats-new-gemini-helium) (checked 2026-12-31) succeeds `gemini-4-hydrogen` for fast, high-volume work. It is the [SPEED-route default](docs/guides/PROVIDER_MODELS_GUIDE.md#gemini-helium) now that Gemini 3.8 Flash rises to the same list price on 2027-01-01. Neon is an opt-in override. |
| Kimi | `kimi-k3.1-pro` | [Kimi catalog](https://platform.kimi.ai/docs/models): K3.1 Pro is the latest flagship, with `kimi-k3.1-pro-highspeed` as an optional variant, not an automatic fallback. [`kimi-k3.2-flash`](docs/guides/PROVIDER_MODELS_GUIDE.md#kimi-k32-flash) (checked 2026-12-29) is a cheaper opt-in for high-volume work. |

Use the [selection and migration checklist](docs/guides/PROVIDER_MODELS_GUIDE.md#selection-and-migration-checklist)
for an explicit GPT-6.2 Sol, Terra, Gemini Helium, Gemini 4 Neon, or Fable 5.2 override, bounded
evaluation, saved provider/model evidence, and rollback. Kimi's [K2 notice](docs/guides/PROVIDER_MODELS_GUIDE.md#kimi-legacy-overrides-and-retirement-notice)
closed the K2 series, including `kimi-k2.7-code`, `kimi-k2.7-code-highspeed`, and
`kimi-k2.6`, to newly registered users on **2026-10-31**; users registered
**before November 1, 2026** can keep using those IDs until Kimi retires the
series by the **end of December 2026**. Already discontinued K2/moonshot IDs are
not revived by this notice.
Check legacy overrides; the repository's K3.1 default already needs no migration.

These remain stateless, single-turn text adapters: OpenAI and Kimi use Chat
Completions, Anthropic Messages, and Gemini `generateContent`. Selecting another
ID does not add image input, tool loops, streaming, or a different endpoint.
GPT-6.2 and Terra tool calling require Responses, which this adapter does not implement.
The OpenAI body is only `model` plus messages: it never sends the reasoning effort
`none` that GPT-6.2 rejects, or sampling, logprob, or tool fields.
Earlier Kimi and Sonnet migration checks are dated separately in the provider guide;
explicit `kimi-k3` rollback overrides remain available.
Routing and budgets are unchanged. Catalog guidance is not a repository
benchmark, account-entitlement check, or live inference verification.
Human screening progress reports and screening prioritization use none of these models or
provider endpoints.
Gemini `CONTINUATION` hops fail explicitly instead of becoming completed
answers; there is no long-decode loop or increase to the current 60-second
HTTPX timeouts and default reasoning deadline.
`/query` requests the reasoning route; the default-provider setting is not a
universal override. Provider availability depends on your account and credentials.

## Boundaries to understand

- **A citation is not verification.** `CitationGrounder` checks token overlap and
  source IDs, not factual correctness or entailment. Review original passages,
  opposing evidence, and warnings even when `grounded` is true.
- **This is not a complete review platform.** Supporting/counter-evidence tasks
  do not constitute a systematic review, novelty proof, or medical decision.
  The offline demo is a plumbing demonstration, not a quality evaluation.
- **Local-first is not production-hardened.** There is no built-in authentication,
  tenant isolation, or PDF-upload endpoint/UI. Keep the API on loopback.
- **Evidence exports contain source text.** Queries, documents, answers, and
  local metadata may be sensitive. Live providers receive retrieved context;
  review permissions and content before transmitting or sharing anything.

Read [Safety](SAFETY.md) before using non-synthetic material.

## Offline evidence extractors

Examples include
[`ColliderStratificationResidualCueExtractor`](docs/guides/COLLIDER_STRATIFICATION_RESIDUAL_CUE_EXTRACTOR_GUIDE.md),
[`HealthyWorkerResidualCueExtractor`](docs/guides/HEALTHY_WORKER_RESIDUAL_CUE_EXTRACTOR_GUIDE.md),
and [`EValueResidualCueExtractor`](docs/guides/E_VALUE_RESIDUAL_CUE_EXTRACTOR_GUIDE.md).
These lexical pattern matchers make no model calls and do not calculate effects or diagnose bias.

Clinical and statistical cue extractors are **opt-in Python helpers**, not
additional `/query` stages or clinical assessments. Browse the
[categorized cue guides](docs/README.md#clinical-and-statistical-evidence-cues)
for study-design, outcome, statistical, and reporting cues. Each guide retains
its usage examples and illustration; these heuristics do not validate findings.
Helper-guide prose names the provider flagships verified on 2026-11-07; older
illustrations may still show historical model names, which are not current
defaults or compatibility promises. Use the [provider guide](docs/guides/PROVIDER_MODELS_GUIDE.md).

Existing cue illustrations remain available without interrupting the introduction:

| Opt-in helper | Illustration |
| --- | --- |
| [HealthyAdhererBiasCueExtractor](docs/guides/HEALTHY_ADHERER_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/healthy-adherer-bias-cues.gif) |
| [MeasurementScaleShiftCueExtractor](docs/guides/MEASUREMENT_SCALE_SHIFT_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/measurement-scale-shift-cues.gif) |
| [OveradjustmentBiasCueExtractor](docs/guides/OVERADJUSTMENT_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/overadjustment-bias-cues.gif) |
| [CompetingRiskInformativeCensoringCueExtractor](docs/guides/COMPETING_RISK_INFORMATIVE_CENSORING_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/competing-risk-informative-censoring-cues.gif) |
| [TargetTrialEmulationCueExtractor](docs/guides/TARGET_TRIAL_EMULATION_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/target-trial-emulation-cues.gif) |
| [InstrumentStrengthCueExtractor](docs/guides/INSTRUMENT_STRENGTH_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/instrument-strength-cues.gif) |
| [HealthyWorkerSurvivorCueExtractor](docs/guides/HEALTHY_WORKER_SURVIVOR_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/healthy-worker-survivor-cues.gif) |
| [WinnerCurseCueExtractor](docs/guides/WINNER_CURSE_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/winner-curse-cues.gif) |
| [InformativeCensoringCueExtractor](docs/guides/INFORMATIVE_CENSORING_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/informative-censoring-cues.gif) |
| [GComputationCueExtractor](docs/guides/G_COMPUTATION_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/g-computation-cues.gif) |
| [SurveyModeEffectCueExtractor](docs/guides/SURVEY_MODE_EFFECT_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/survey-mode-effect-cues.gif) |
| [ColliderBiasInteractionCueExtractor](docs/guides/COLLIDER_BIAS_INTERACTION_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/collider-bias-interaction-cues.gif) |
| [AscertainmentDifferentialResidualCueExtractor](docs/guides/ASCERTAINMENT_DIFFERENTIAL_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/ascertainment-differential-residual-cues.gif) |
| [NeymanBiasCueExtractor](docs/guides/NEYMAN_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/neyman-bias-cues.gif) |
| [ObserverExpectancyBiasCueExtractor](docs/guides/OBSERVER_EXPECTANCY_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/observer-expectancy-bias-cues.gif) |
| [LossToFollowupBiasCueExtractor](docs/guides/LOSS_TO_FOLLOWUP_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/loss-to-followup-bias-cues.gif) |
| [LateLookerBiasCueExtractor](docs/guides/LATE_LOOKER_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/late-looker-bias-cues.gif) |
| [RightTruncationBiasCueExtractor](docs/guides/RIGHT_TRUNCATION_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](assets/demo/right-truncation-bias-cues.gif) |
| [PerProtocolAnalysisCueExtractor](docs/guides/PER_PROTOCOL_ANALYSIS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/per-protocol-analysis-cue-extractor.gif) |
| [BayesianInterimPriorCueExtractor](docs/guides/BAYESIAN_INTERIM_PRIOR_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/bayesian-interim-prior-cue-extractor.gif) |
| [DifferenceInDifferencesCueExtractor](docs/guides/DIFFERENCE_IN_DIFFERENCES_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/difference-in-differences-cue-extractor.gif) |
| [NegativeControlExposureCueExtractor](docs/guides/NEGATIVE_CONTROL_EXPOSURE_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/negative-control-exposure-cue-extractor.gif) |
| [EValueSensitivityCueExtractor](docs/guides/EVALUE_SENSITIVITY_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/evalue-sensitivity-cue-extractor.gif) |
| [DoseResponseCueExtractor](docs/guides/DOSE_RESPONSE_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/dose-response-cue-extractor.gif) |
| [SpilloverInterferenceCueExtractor](docs/guides/SPILLOVER_INTERFERENCE_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/spillover-interference-cue-extractor.gif) |
| [PlaceboTestCueExtractor](docs/guides/PLACEBO_TEST_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/placebo-test-cue-extractor.gif) |
| [HeterogeneousTreatmentEffectCueExtractor](docs/guides/HETEROGENEOUS_TREATMENT_EFFECT_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/heterogeneous-treatment-effect-cue-extractor.gif) |
| [RegressionDiscontinuityCueExtractor](docs/guides/REGRESSION_DISCONTINUITY_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/regression-discontinuity-cue-extractor.gif) |
| [InterruptedTimeSeriesCueExtractor](docs/guides/INTERRUPTED_TIME_SERIES_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/interrupted-time-series-cue-extractor.gif) |
| [PropensityScoreMatchingCueExtractor](docs/guides/PROPENSITY_SCORE_MATCHING_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/propensity-score-matching-cue-extractor.gif) |
| [SyntheticControlCueExtractor](docs/guides/SYNTHETIC_CONTROL_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/synthetic-control-cue-extractor.gif) |
| [NegativeControlOutcomeCueExtractor](docs/guides/NEGATIVE_CONTROL_OUTCOME_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/negative-control-outcome-cue-extractor.gif) |
| [MendelianRandomizationCueExtractor](docs/guides/MENDELIAN_RANDOMIZATION_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/mendelian-randomization-cue-extractor.gif) |
| [InstrumentalVariableStrengthCueExtractor](docs/guides/INSTRUMENTAL_VARIABLE_STRENGTH_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/instrumental-variable-strength-cue-extractor.gif) |
| [TimeVaryingConfoundingCueExtractor](docs/guides/TIME_VARYING_CONFOUNDING_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/time-varying-confounding-cue-extractor.gif) |
| [MediationAnalysisCueExtractor](docs/guides/MEDIATION_ANALYSIS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/mediation-analysis-cue-extractor.gif) |
| [CompetingRiskCueExtractor](docs/guides/COMPETING_RISK_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/competing-risk-cue-extractor.gif) |
| [TransportabilityCueExtractor](docs/guides/TRANSPORTABILITY_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/transportability-cue-extractor.gif) |
| [ConfoundingAdjustmentCueExtractor](docs/guides/CONFOUNDING_ADJUSTMENT_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/confounding-adjustment-cue-extractor.gif) |
| [MissingDataMechanismCueExtractor](docs/guides/MISSING_DATA_MECHANISM_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/missing-data-mechanism-cue-extractor.gif) |
| [EstimandIchE9CueExtractor](docs/guides/ESTIMAND_ICH_E9_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/estimand-ich-e9-cue-extractor.gif) |
| [SimpsonParadoxCueExtractor](docs/guides/SIMPSON_PARADOX_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/simpson-paradox-cues.gif) |
| [ResidualConfoundingCueExtractor](docs/guides/RESIDUAL_CONFOUNDING_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/residual-confounding-cues.gif) |
| [IntervalCensoringCueExtractor](docs/guides/INTERVAL_CENSORING_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/interval-censoring-cues.gif) |
| [EcologicalFallacyCueExtractor](docs/guides/ECOLOGICAL_FALLACY_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/ecological-fallacy-cues.gif) |
| [DetectionBiasCueExtractor](docs/guides/DETECTION_BIAS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/detection-bias-cues.gif) |
| [HealthyUserBiasCueExtractor](docs/guides/HEALTHY_USER_BIAS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/healthy-user-bias-cues.gif) |
| [InformationBiasCueExtractor](docs/guides/INFORMATION_BIAS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/information-bias-cues.gif) |
| [NoveltyBiasCueExtractor](docs/guides/NOVELTY_BIAS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/novelty-bias-cues.gif) |
| [ChannelingBiasCueExtractor](docs/guides/CHANNELING_BIAS_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/channeling-bias-cues.gif) |
| [PrevalenceIncidenceBiasCueExtractor](docs/guides/PREVALENCE_INCIDENCE_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/prevalence-incidence-bias-cues.gif) |
| [IncorporationBiasCueExtractor](docs/guides/INCORPORATION_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/incorporation-bias-cues.gif) |
| [WillRogersPhenomenonCueExtractor](docs/guides/WILL_ROGERS_PHENOMENON_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/will-rogers-phenomenon-cues.gif) |
| [ReferralBiasCueExtractor](docs/guides/REFERRAL_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/referral-bias-cues.gif) |
| [HawthorneEffectCueExtractor](docs/guides/HAWTHORNE_EFFECT_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/hawthorne-effect-cues.gif) |
| [RightCensoringCueExtractor](docs/guides/RIGHT_CENSORING_CUE_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/right-censoring-cues.gif) |
| [DiagnosticAccessBiasCueExtractor](docs/guides/DIAGNOSTIC_ACCESS_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/diagnostic-access-bias-cues.gif) |
| [NonDifferentialMisclassificationCueExtractor](docs/guides/NON_DIFFERENTIAL_MISCLASSIFICATION_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/non-differential-misclassification-cues.gif) |
| [SocialDesirabilityBiasCueExtractor](docs/guides/SOCIAL_DESIRABILITY_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/social-desirability-bias-cues.gif) |
| [IndexEventBiasCueExtractor](docs/guides/INDEX_EVENT_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/index-event-bias-cues.gif) |
| [CompetingEventBiasCueExtractor](docs/guides/COMPETING_EVENT_BIAS_CUES_EXTRACTOR_GUIDE.md) | [GIF](docs/assets/competing-event-bias-cues.gif) |

Narrower variants flag three fixed phrases each, case-insensitively and with a
space or hyphen between words, in a paper's title, abstract, summary, methods,
results, or discussion text. A match is a lexical hint, not a finding. Each guide
has a usage example; a GIF is linked only where it shows that helper, because
the other guides' GIFs are blank or repeat another helper's title card.

| Opt-in helper | Phrases flagged | Illustration |
| --- | --- | --- |
| [AdaptiveEnrichmentCueExtractor](docs/guides/ADAPTIVE_ENRICHMENT_CUES_EXTRACTOR_GUIDE.md) | adaptive enrichment; enrichment design; biomarker enrichment | — |
| [AdaptiveRandomizationCueExtractor](docs/guides/ADAPTIVE_RANDOMIZATION_CUES_EXTRACTOR_GUIDE.md) | adaptive randomization; response-adaptive randomization; covariate-adaptive randomization | — |
| [AttritionResidualCueExtractor](docs/guides/ATTRITION_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | attrition residual; differential attrition residual; loss to follow-up residual | — |
| [ClusterCrossoverResidualCueExtractor](docs/guides/CLUSTER_CROSSOVER_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | cluster crossover residual; cluster crossover design; stepped wedge residual | — |
| [ColliderBiasOpeningCueExtractor](docs/guides/COLLIDER_BIAS_OPENING_CUES_EXTRACTOR_GUIDE.md) | collider bias opening; conditioning on collider; collider stratification | — |
| [CompetingRisksResidualCueExtractor](docs/guides/COMPETING_RISKS_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | competing risk(s) residual; residual competing risk; unmodeled competing event | — |
| [DoseResponseResidualCueExtractor](docs/guides/DOSE_RESPONSE_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | dose-response residual; exposure gradient residual; nonlinear dose residual | [GIF](assets/demo/dose-response-residual-cues.gif) |
| [FalsificationTestResidualCueExtractor](docs/guides/FALSIFICATION_TEST_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | falsification test residual; placebo outcome residual; pre-trend falsification | — |
| [HeapingBiasResidualCueExtractor](docs/guides/HEAPING_BIAS_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | heaping bias residual; digit preference residual; age heaping residual | — |
| [ImmortalTimeResidualCueExtractor](docs/guides/IMMORTAL_TIME_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | immortal time residual; immortal time bias; guaranteed survival window | — |
| [InstrumentalVariableExclusionCueExtractor](docs/guides/INSTRUMENTAL_VARIABLE_EXCLUSION_CUES_EXTRACTOR_GUIDE.md) | instrumental variable exclusion; IV exclusion restriction; exclusion restriction violation | — |
| [InstrumentalVariableWeakResidualCueExtractor](docs/guides/INSTRUMENTAL_VARIABLE_WEAK_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | IV weak residual; weak instrument residual; first-stage F residual | [GIF](assets/demo/instrumental-variable-weak-residual-cues.gif) |
| [MediationBiasCueExtractor](docs/guides/MEDIATION_BIAS_CUES_EXTRACTOR_GUIDE.md) | mediation bias; biased mediation estimate; mediator collider bias | — |
| [MediationPathResidualCueExtractor](docs/guides/MEDIATION_PATH_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | mediation path residual; indirect effect residual; path-specific residual | — |
| [MendelianRandomizationWeakCueExtractor](docs/guides/MENDELIAN_RANDOMIZATION_WEAK_CUES_EXTRACTOR_GUIDE.md) | weak instrument; weak Mendelian randomization; Mendelian randomization weak instrument | [GIF](assets/demo/mendelian-randomization-weak-cues.gif) |
| [OutcomeSwitchingCueExtractor](docs/guides/OUTCOME_SWITCHING_CUES_EXTRACTOR_GUIDE.md) | outcome switching; switched primary outcome; changed primary endpoint | [GIF](assets/demo/outcome-switching-cues.gif) |
| [PrincipalStratumResidualCueExtractor](docs/guides/PRINCIPAL_STRATUM_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | principal stratum residual; principal stratum effect; complier average residual | — |
| [ProtocolAmendmentCueExtractor](docs/guides/PROTOCOL_AMENDMENT_CUES_EXTRACTOR_GUIDE.md) | protocol amendment; amended primary endpoint; mid-study protocol change | — |
| [SelectionBiasResidualCueExtractor](docs/guides/SELECTION_BIAS_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | selection bias residual; sample selection residual; Berkson residual | — |
| [SelectionIntoTreatmentCueExtractor](docs/guides/SELECTION_INTO_TREATMENT_CUES_EXTRACTOR_GUIDE.md) | selection into treatment; treatment selection bias; self-selection into treatment | [GIF](assets/demo/selection-into-treatment-cues.gif) |
| [TwinStudiesResidualCueExtractor](docs/guides/TWIN_STUDIES_RESIDUAL_CUES_EXTRACTOR_GUIDE.md) | twin studies residual; monozygotic discordance; dizygotic control residual | [GIF](assets/demo/twin-studies-residual-cues.gif) |

## Documentation

| Guide | Purpose |
| --- | --- |
| [Quickstart](QUICKSTART.md) | Working offline setup and first API request |
| [Research workflow and portfolio](docs/guides/RESEARCH_WORKFLOW_GUIDE.md) | Corpus, questions, evidence review, export, and acceptance checklist |
| [API and library examples](docs/EXAMPLES.md) | Copyable requests and clearly separated network adapters |
| [Configuration](CONFIGURATION.md) | Runtime settings and provider setup |
| [Architecture](ARCHITECTURE.md) | Integrated pipeline and persistence |
| [Safety](SAFETY.md) | Timeouts, scope bounds, evidence privacy, and the limits of each workflow |
| [Provider models](docs/guides/PROVIDER_MODELS_GUIDE.md) | Dated model lineup, repository defaults, migration checklist, and payload contracts |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Fixes for install, empty evidence, PDF text, port, export, provider, and CI problems |
| [Documentation catalog](docs/README.md) | All existing extension/source guides, operations, and historical records |
| [Contributing](CONTRIBUTING.md) / [Security](SECURITY.md) | Contribution workflow and vulnerability reporting |

## Quality gates

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src/
uv run pytest tests/ -n auto --cov=src --cov-fail-under=70
```

[CI](.github/workflows/ci.yml) runs on Python 3.11 and 3.12.
[Security Scan](.github/workflows/security.yml) also audits dependencies and runs
Bandit. Passing these checks is not a scientific-accuracy benchmark.

## License

[Apache-2.0](LICENSE). Source papers and third-party service content retain their
own licenses and access terms.

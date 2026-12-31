# Update a review: what changed since the last search

A systematic review runs its search again before publication, often months after the first
run. A *living* review, one that is kept current, does so repeatedly. Give this feature the
new search export and the paper collection you already screened, and it reports:

- **new records** that nobody has screened yet;
- records **already in the collection**, with their current screening status;
- papers from an earlier import that the new export **no longer returns**;
- papers whose **title, year, DOI or publication type changed**;
- above all, a **new retraction or expression of concern** on a paper you already included.
  An expression of concern is a journal's public warning that a paper may be unreliable.

The comparison writes nothing. Adding the new records is a separate step that uses the
existing [reference import](REFERENCE_IMPORT_GUIDE.md). No model or network is used.

![Executed offline demo: compare a re-run search with a screened collection, see two flagged included papers, then add only the two new records](../assets/search-update.gif)

The GIF shows the measured output of the offline demo below on synthetic records. It is not a
screen recording. The [transcript](../assets/search-update.txt) has the same text.

## Contents

- [Try it offline](#try-it-offline)
- [Compare your own export](#compare-your-own-export)
- [Add the new records](#add-the-new-records)
- [Read the report](#read-the-report)
- [Retractions and expressions of concern](#retractions-and-expressions-of-concern)
- [What counts as a change](#what-counts-as-a-change)
- [Counts for the PRISMA 2020 diagram](#counts-for-the-prisma-2020-diagram)
- [Python](#python)
- [Errors](#errors)
- [Limits](#limits)
- [How other tools handle updates](#how-other-tools-handle-updates)

## Try it offline

From a development install ([Quickstart](../../QUICKSTART.md)):

```bash
PYTHONPATH=src:. python -m scripts.demo_search_update --output-dir demo-output/search-update
```

The demo imports five synthetic PubMed records, screens them, compares two December exports
with the collection and adds the two new records. It saves the exports, the report in all
three formats and `transcript.txt`. It refuses to overwrite an existing directory.

## Compare your own export

You need a collection that you built with the [reference import](REFERENCE_IMPORT_GUIDE.md)
(or any other way), its ID and its current revision number. Both are on the collection's page
under `http://127.0.0.1:8000/explore/collections`. Then:

1. Run the **complete** search again in each database, not only the months since the last
   run. A date-limited search makes almost every older paper look missing.
2. Export the results as RIS, PubMed/NBIB, CSL-JSON or CSV/TSV. PubMed's own format
   (**Send to > Citation manager**) carries the most retraction information.
3. Send one to five files. In the browser, open the collection, choose **Import more
   references into this collection**, choose the files and then **Download a comparison
   report (saves nothing)**. Or use the API:

```bash
COLLECTION=col_...   # the collection's ID
REVISION=1           # its current revision
curl -s -F "files=@december.nbib" -F "files=@december.ris" \
  -F "collection_id=$COLLECTION" -F "collection_revision=$REVISION" \
  "http://127.0.0.1:8000/collections/search-updates/preview?output=markdown" -o update.md
```

`output` is `json` (default), `markdown` or `csv`. The body is the same as for
`POST /collections/imports/preview`, as multipart or JSON, with the same optional `format`
field. The same files and the same saved data always give the same bytes.

## Add the new records

In the browser, choose the same files on the same page, set **Purpose** to **Search update:
the same search, run again** and choose **Preview import**. With the API, send the same files to the
import preview with `search_update=true`, then commit the draft it returns:

```bash
curl -s -F "files=@december.nbib" -F "files=@december.ris" \
  -F "collection_id=$COLLECTION" -F "collection_revision=$REVISION" -F "search_update=true" \
  http://127.0.0.1:8000/collections/imports/preview > preview.json
curl -s -H "Content-Type: application/json" \
  -d "{\"draft_id\": \"$(python -c 'import json; print(json.load(open("preview.json"))["draft_id"])')\"}" \
  http://127.0.0.1:8000/collections/imports
```

- Only the new records are added, at the end of the collection. The comparison and the import
  share one matching function, so for the same revision they agree on what is new.
- The saved import record has `"kind": "search_update"`. `GET /collections/{id}/imports` lists
  it next to the first import (`"kind": "import"`), with the file and record of every paper.
- Every earlier decision, reason and history entry stays as it was.

**Earlier decisions then show as `stale`.** This is the repository's existing rule for any
change to a collection: a decision belongs to the collection revision it was made at. The
decision and its reason stay visible, and the next comparison still reports it as the last
decision. But exports, the PRISMA diagram and retrieval over included papers count a paper
again only after someone confirms its decision at the new revision. To see only the new
papers, ask for the unscreened ones:

```bash
curl -s "http://127.0.0.1:8000/collections/$COLLECTION/screening?collection_revision=2&status=unscreened"
```

## Read the report

The Markdown report starts with what needs action. This is real output of the demo, shortened:

```text
## New retractions and expressions of concern

| Paper | Screening | What the export says |
| Caffeine timing and sleep onset in adolescents ... | include | retraction (publication type, file 1 record 2): Retracted Publication |
| Caffeine withdrawal and sleep quality in night shift nurses. | include | expression of concern (ECI, file 1 record 3): J Synth Sleep. 2026 Aug;15(8):410. PMID: 90000091 |
```

| JSON field | Meaning |
| --- | --- |
| `totals` | All counts. Look at `included_papers_with_new_notices` and `included_papers_to_check_by_hand` first |
| `check_by_hand[]` | Notices whose paper is not certain, with every paper they may concern ([below](#notices-to-check-by-hand)) |
| `new_records[]` | Records the import would add. `duplicate_records` lists further copies in the export. `possible_papers` lists papers in the collection that the record may repeat |
| `papers[]` | Every paper in the collection, in saved order |
| `papers[].outcome` | `returned`: the import matches a record to it. `possibly_returned`: a record shares an identifier or the title, but the import would not match it to this paper. `not_returned`: an earlier import added it and the export lacks it. `not_from_an_import`: the export lacks it, but it never came from an import |
| `papers[].status`, `last_decision` | The status now, and the latest decision even when it is stale. `last_decision` is null when a team has no current outcome |
| `papers[].recorded_decisions[]` | Each reviewer's latest saved decision and any resolution, with its collection revision and a stale mark |
| `papers[].notices[]`, `changes[]` | See the next sections. `record` is `[file, record]` in the new export |
| `earlier_files[]` | For each earlier file, how many of its papers came back |
| `files[]` | The import's own summary for each new file, with every record it could not read |
| `can_apply`, `blocking_reason` | `nothing_new`, or `capacity_exceeded` above 100 papers |

The CSV has one row for each new record, each notice to check by hand, each paper in the
collection and each unreadable record. Every text cell starts with an apostrophe, so a spreadsheet never runs it as a formula.

**Not returned is only information.** Databases correct their indexing, and a PubMed file
cannot return a paper that only Embase holds. `earlier_files` makes that visible: if every
paper of `embase-2025.ris` is missing, you probably did not send the new Embase export. A
record that could not be read also looks like a missing paper, so the report lists those too.

**Named reviewers.** With [dual-reviewer screening](DUAL_REVIEWER_SCREENING_GUIDE.md) the
status is the team's current outcome. Once the collection has changed, that outcome is stale.
The report then shows the saved votes and resolutions with their revisions and does not work
out a verdict from them. A paper with any saved include vote is still listed among the
included papers that have a new notice. While blind mode is on, every status, vote and
decision count is withheld.

## Retractions and expressions of concern

| Where | About the paper itself | About another paper (the record is the notice) |
| --- | --- | --- |
| PubMed/NBIB comment fields | `RIN` "Retraction in", `ECI` "Expression of concern in" | `ROF` "Retraction of", `ECF` "Expression of concern for" |
| Type: PubMed `PT`, RIS `M3`, every type or status column of a CSV/TSV file, Web of Science `DT` | `Retracted Publication`, `Retracted Article`, `Retracted`, `Publication with Expression of Concern` | `Retraction Notice`, `Retraction of Publication`, `Retraction` |
| CSL-JSON `status` | `retracted` | |
| Notes: RIS `N1`; CSL-JSON `note`, `references`, `annote`; CSV/TSV columns `note`, `notes`, `extra` | `Retraction in:`, `Expression of concern in:` | `Retraction of:`, `Expression of concern for:` |
| Start of the title | `RETRACTED:`, `RETRACTED ARTICLE:`, `[Retracted]` | `Retraction:`, `Retraction of:`, `Retraction notice`, `Retraction note` |

The type or title `Expression of Concern` alone leaves open which of the two it is: PubMed
gives this type to the notice. It counts for a paper stored with the record's own DOI or PMID.
Otherwise it is listed to check by hand.

- The report quotes the text it relied on, so you can check it.
- A record that the import must skip, for example because it has more than 100 authors, still
  gives its identifiers and notices to the comparison. The exception is a table row whose
  columns do not line up: nothing in it can be trusted, so it is only listed as unreadable.
- A separate notice may name several papers. Every DOI and PMID in it is followed.
- `already_recorded` is true when the stored paper's title or type already shows the same kind
  of notice, or when this collection's own import stored the paper with it. Those notices are
  listed in a section of their own and not counted as new. A notice that only another
  collection's import has seen counts as new here.
- The stored paper is not changed, so a new retraction is reported again at every later
  update.
- A new record that is already retracted is flagged too.
- At most 20 notices of each kind are listed for one paper. `notices_omitted` counts the rest.

### Notices to check by hand

A notice is attached to a paper only when an identifier says so: the paper has the DOI or PMID,
or it is the only paper that other records in the export tie to that DOI or PMID. A matching
title is enough only when the import matches the record to that paper, no other paper has the
title, and no identifier contradicts it.

Everything else goes to **Notices to check by hand**, with every paper it may concern and the
included ones first. Expect some false alarms there, because a missed retraction is worse:

- a `RETRACTED:` title without a shared DOI or PMID;
- several papers in the collection with the same title, or tied to the same identifier;
- a notice that names no paper, whose title contains the title of a paper;
- a notice for which no paper in the collection was found.

No flag does not mean that a paper is sound. RIS and CSV exports often leave retractions out.

## What counts as a change

Records are matched to papers by the import's
[duplicate rules](REFERENCE_IMPORT_GUIDE.md#duplicate-detection-rules): exact DOI, exact
PMID, identical content, then the same title and year. One record matches at most one paper.
For a matched paper:

- A field changed only if both sides have a value and **no** matching record still gives the
  stored one. A second database that spells the title differently is not a change.
- Titles are compared without case, accents and punctuation.
- Publication types are compared only when the new file has the same format as the file the
  paper came from, because each format has its own vocabulary (`JOUR`, `Journal Article`).
  PubMed's `Research Support, ...` types are left out, because they describe funding.

## Counts for the PRISMA 2020 diagram

PRISMA 2020 has a [separate diagram for updated reviews](https://www.prisma-statement.org/prisma-2020-flow-diagram).
It keeps the studies of the previous version apart from the new search. The report gives:

| Box | Field in `prisma_updated_review` |
| --- | --- |
| Studies included in previous version of review | `previous_version.included`, of which `included_stale` await confirmation. `unknown` counts papers whose team outcome is stale; confirm those first |
| Records identified | `records_identified` |
| Duplicate records removed | `records_already_in_collection` + `duplicates_in_export` |
| Records removed for other reasons | `records_removed_for_other_reasons` (could not be read) |
| Records screened | `records_to_screen`, once you have screened them |

The last four always add up to the records identified. "Previous version" means the collection
as it is before you add this export, including papers from earlier updates. Papers are counted,
not studies: several reports of one study count separately. The later boxes depend on
screening that has not happened yet. The existing
[PRISMA diagram](PRISMA_FLOW_DIAGRAM_GUIDE.md) still draws the layout for new reviews and adds
up all imports.

## Python

```python
from pathlib import Path

from api.dependencies import create_container
from ingestion.reference_import import ImportTarget, UploadedFile
from scripts.demo_evidence_export import offline_settings
from storage.search_update import compare_search_update, export_search_update

container = create_container(offline_settings(Path("review.sqlite3")))
files = [UploadedFile("december.nbib", Path("december.nbib").read_bytes())]
target = ImportTarget(collection_id="col_...", collection_revision=1, search_update=True)

report = compare_search_update(container.paper_screening, files, target)
print(report.totals.model_dump())
Path("update.csv").write_bytes(export_search_update(report, "csv").content)

if report.can_apply:
    preview = container.reference_imports.preview(files, target)
    result = container.reference_imports.commit(preview.draft_id)
    print(result.record.kind, result.collection.revision)
```

## Errors

| Code | Meaning |
| --- | --- |
| 404 `collection_not_found` | No collection has that ID |
| 409 `collection_revision_conflict` | The collection changed. Read its current revision and compare again |
| 413 `reference_file_too_large`, `reference_file_too_many_records` | Over the import's limits; split the export |
| 413 `search_update_history_too_large` | More than 1,000 saved imports in one collection |
| 409 `search_update_metadata_too_large` | A paper in the collection has more than 65,536 characters of metadata, which the import does not read in full |
| 413 `search_update_too_many_candidates` | The report would name possible papers more than 200,000 times; split the export |
| 413 `search_update_markdown_too_large` | The Markdown report would name possible papers more than 50,000 times; use `output=json` or `csv` |
| 413 `search_update_too_many_notices` | More than 20,000 retraction or concern notes in one request; split the export |
| 422 `invalid_search_update` | `output` is unknown, or the request names a new collection |
| 422 `invalid_reference_import` | The body is not valid; the message says what to send |

## Limits

- Files, records and fields have the [import's limits](REFERENCE_IMPORT_GUIDE.md#limits): five
  files, 2,097,152 bytes and 1,000 records per file, and 100 papers per collection.
- The browser offers the report only as a Markdown download. There is no report page.
- After an update, earlier decisions need confirmation at the new revision, as described above.
- **The import may add a paper again** when only its title changed to `RETRACTED: ...`, or when
  the new record shares no identifier with the stored paper. The import is deliberately
  careful, because a false match would silently drop a study. The report lists such a record
  under **New records** with the paper it may repeat. Remove the copy in the
  [collection editor](NATIVE_COLLECTION_EDITOR_GUIDE.md) after importing.
- A paper whose DOI, PMID and title all changed looks like one missing paper and one new record.
- No retraction database is queried.
- Changes of the type in RIS `M3` or Web of Science `DT` are not reported. These fields are
  searched for notices only.
- Some notices are retracted themselves, for example when a journal withdraws an expression of
  concern (PMID 35567464 and 35503674). The report flags such a notice as retracted, but does
  not conclude that the paper it was about is cleared. Read both notices.
- A notice that is stored in the collection as a paper can itself be listed as possibly
  affected when nothing but its title marks it as a notice.
- Markup in a title, such as `<i>`, counts as words and can show up as a title change.

## How other tools handle updates

| Tool | Updating a review |
| --- | --- |
| [Covidence](https://support.covidence.org/help/updating-a-review-with-new-studies) | Import at any time; duplicates are checked against all previous imports. Its guide suggests tags, or saving the PRISMA chart before each import, to tell updates apart |
| [Rayyan](https://help.rayyan.ai/hc/en-us/articles/17216953358353-How-to-Import-References-into-Rayyan) | Add references to an existing review under a named import |
| [EPPI-Reviewer](https://eppi.ioe.ac.uk/cms/er4/help/openalex-in-eppi-reviewer/keeping-a-review-up-to-date-auto-update) | Can subscribe a review to new OpenAlex records that a model finds relevant |
| **This repository** | Compares the export with the collection before anything is added, and names missing, changed and newly retracted papers. It does not fetch new records by itself |

The linked pages were read on 2026-12-31. They may not describe everything these tools do.

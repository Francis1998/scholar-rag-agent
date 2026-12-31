"""Compare a re-run search export with a collection: what is new, missing and changed.

Read-only. Files are parsed and matched by the reference import itself, so a record reported
as new here is exactly a record that the import would add. Adding the new records is a
separate, explicit import with ``search_update`` set. Pure and offline: no model, network,
retrieval or write, and no draft is stored.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from ingestion.reference_files import (
    NoticeKind,
    ReferenceFormat,
    ReferenceRecord,
    notice_kind_of_title,
    notice_kind_of_type,
    split_types,
    title_words,
)
from ingestion.reference_import import (
    ImportCandidate,
    ImportFileSummary,
    ImportKind,
    ImportTarget,
    MatchReason,
    ReferenceImportRecord,
    SQLiteReferenceImports,
    UploadedFile,
    _keys,
    _Member,
    _members,
    _plan,
    _prepare,
    _Prepared,
    _signals,
    _Stored,
    _stored,
    parse_uploads,
)
from retrieval.scope import MAX_DOCUMENT_IDS
from storage.csv_export import csv_cell
from storage.dual_screening import _basis, _read
from storage.paper_collections import (
    CollectionError,
    CollectionId,
    CollectionName,
    PaperCollection,
    Revision,
)
from storage.paper_screening import Decision, ScreeningDownload, SQLitePaperScreening
from storage.prisma_flow import MAX_IMPORT_RECORDS, ScreeningMode, _has_team
from storage.prisma_render import _md

SearchUpdateFormat = Literal["json", "markdown", "csv"]
SEARCH_UPDATE_FORMATS: tuple[SearchUpdateFormat, ...] = get_args(SearchUpdateFormat)
PaperStatus = Literal[
    "unscreened",
    "include",
    "exclude",
    "unsure",
    "stale",
    "single_review",
    "conflict",
    "withheld",
]
Outcome = Literal["returned", "not_returned", "not_from_an_import"]
ChangedField = Literal["title", "year", "doi", "publication_type"]
Position = tuple[int, int]
_NOTICE_NAMES: dict[NoticeKind, str] = {
    "retraction": "retraction",
    "expression_of_concern": "expression of concern",
}
_IGNORED_TYPE_PREFIX = "research support"
NOTES = (
    "This comparison is read-only: no draft, paper, collection or screening decision was "
    "written. To add the new records, import the same files into the same collection revision "
    "with search_update set.",
    "Records are matched by the reference import's own rules: exact DOI, exact PMID, identical "
    "imported content, then the same normalized title and year.",
    "Not returned is information, not a reason to exclude. Databases correct their indexing, "
    "and a file from one database cannot return papers that only another database holds. It "
    "means something only when the complete search was run again.",
    "A retraction or expression of concern is reported when the export carries it. The absence "
    "of one is not a check that a paper is sound.",
    "Adding papers creates a new collection revision. Earlier decisions and their history are "
    "kept unchanged, but they show as stale until someone confirms them at the new revision.",
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class UpdateNotice(_Model):
    """One retraction or expression of concern found in the new export."""

    kind: NoticeKind
    already_recorded: bool
    from_notice_record: bool
    field: str
    text: str
    record: Position


class FieldChange(_Model):
    field: ChangedField
    before: str
    after: str
    record: Position


class ComparedPaper(_Model):
    """One current member, in collection order, and what the new export says about it."""

    document_id: str
    title: str
    year: str
    doi: str
    pmid: str
    outcome: Outcome
    status: PaperStatus
    last_decision: Decision | None
    match_reason: MatchReason | None
    records: tuple[Position, ...]
    import_id: str | None
    import_file: str | None
    notices: tuple[UpdateNotice, ...]
    changes: tuple[FieldChange, ...]


class NewRecord(_Model):
    """One record the import would add, with the export's own duplicates of it."""

    record: Position
    line: int | None
    title: str
    year: str
    doi: str
    pmid: str
    document_id: str
    duplicate_records: tuple[Position, ...]
    notices: tuple[UpdateNotice, ...]


class EarlierFile(_Model):
    """How many papers added by one earlier file the new export still returns."""

    import_id: str
    kind: ImportKind
    imported_at: datetime
    file_name: str
    papers: int
    returned: int
    not_returned: int


class UpdateTotals(_Model):
    records_read: int
    records_skipped: int
    duplicates_in_export: int
    records_already_in_collection: int
    new_records: int
    papers_in_collection: int
    papers_returned: int
    papers_not_returned: int
    papers_not_from_an_import: int
    papers_changed: int
    papers_with_new_notices: int
    included_papers_with_new_notices: int | None


class PreviousVersion(_Model):
    """Latest recorded decisions on the papers the collection already holds."""

    papers: int
    included: int
    included_stale: int
    excluded: int
    undecided: int


class PrismaUpdateCounts(_Model):
    """Counts for the PRISMA 2020 flow diagram for updated reviews, before new screening."""

    previous_version: PreviousVersion | None
    records_identified: int
    records_already_in_collection: int
    duplicates_in_export: int
    records_removed_for_other_reasons: int
    records_to_screen: int


class SearchUpdateReport(_Model):
    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    collection_name: CollectionName
    collection_revision: Revision
    screening_mode: ScreeningMode
    screening_withheld: bool
    can_apply: bool
    blocking_reason: Literal["nothing_new", "capacity_exceeded"] | None
    totals: UpdateTotals
    prisma_updated_review: PrismaUpdateCounts
    new_records: tuple[NewRecord, ...]
    papers: tuple[ComparedPaper, ...]
    files: tuple[ImportFileSummary, ...]
    earlier_files: tuple[EarlierFile, ...]
    notes: tuple[str, ...] = NOTES


@dataclass(frozen=True)
class _Status:
    status: PaperStatus
    last_decision: Decision | None = None


@dataclass
class _Matches:
    """The new export's records for one member or one new record, in file order."""

    primary: list[tuple[_Prepared, ReferenceFormat]] = field(default_factory=list)
    reason: MatchReason | None = None
    notices: dict[tuple[NoticeKind, str, str], UpdateNotice] = field(default_factory=dict)


def _screening(
    screening: SQLitePaperScreening, connection: sqlite3.Connection, collection: PaperCollection
) -> tuple[ScreeningMode, dict[str, _Status] | None]:
    """Status now and the latest decision, stale or not; None while team blind mode is on."""
    result: dict[str, _Status] = {}
    if not _has_team(connection, collection.collection_id):
        reviews = screening._reviews(connection, collection)
        for document_id in collection.document_ids:
            review = reviews.get(document_id)
            if review is None:
                result[document_id] = _Status("unscreened")
            elif review.collection_revision == collection.revision:
                result[document_id] = _Status(review.decision, review.decision)
            else:
                result[document_id] = _Status("stale", review.decision)
        return "single_reviewer", result
    snapshot = _read(screening, connection, collection)
    if snapshot.protocol.blind:
        return "team", None
    for document_id in collection.document_ids:
        final = snapshot.final(document_id)
        if final.decision is not None:
            result[document_id] = _Status(final.decision, final.decision)
        elif final.status == "stale":
            decisions = snapshot.decisions(document_id)
            last: Decision | None = None
            if final.resolution is not None and final.resolution.basis == _basis(decisions):
                last = final.resolution.decision
            elif len(decisions) > 1 and len({entry.decision for entry in decisions}) == 1:
                last = decisions[0].decision
            result[document_id] = _Status("stale", last)
        elif final.status == "conflict":
            result[document_id] = _Status("conflict")
        elif final.status == "single_review":
            result[document_id] = _Status("single_review")
        else:
            result[document_id] = _Status("unscreened")
    return "team", result


def _recorded_notices(paper: _Stored) -> set[NoticeKind]:
    """Notice kinds the stored paper already carries from its own import or connector."""
    found = {notice_kind_of_title(paper.title)}
    found.update(map(notice_kind_of_type, split_types(paper.metadata.get("publication_type", ""))))
    stored = split_types(paper.metadata.get("import_notices", ""))
    found.update(kind for kind in _NOTICE_NAMES if kind in stored)
    if any(
        paper.metadata.get(name, "").strip().casefold() in {"true", "1", "yes"}
        for name in ("is_retracted", "retracted")
    ):
        found.add("retraction")
    return {kind for kind in found if kind is not None}


def _types(values: Iterable[str]) -> dict[str, str]:
    """Types by comparison key; funding types say nothing about the study and are left out."""
    return {
        value.casefold(): value
        for joined in values
        for value in split_types(joined)
        if not value.casefold().startswith(_IGNORED_TYPE_PREFIX)
    }


def _position(item: _Prepared) -> Position:
    return item.file_index, item.record.record_index


def _changes(paper: _Stored, member: _Member, matches: _Matches) -> tuple[FieldChange, ...]:
    """Fields for which no matching record still gives the stored value.

    A value missing on either side is not a change. Type vocabularies differ between formats,
    so types are compared only with records in the format the paper was imported from.
    """
    changes: list[FieldChange] = []
    words = title_words(paper.title)
    comparisons: tuple[tuple[ChangedField, str, str, list[tuple[str, str]]], ...] = (
        (
            "title",
            paper.title,
            words,
            [(item.record.title, title_words(item.record.title)) for item, _ in matches.primary],
        ),
        (
            "year",
            paper.year,
            paper.year,
            [(item.record.year, item.record.year) for item, _ in matches.primary],
        ),
        (
            "doi",
            member.doi,
            member.doi,
            [(item.record.doi, item.record.doi) for item, _ in matches.primary],
        ),
    )
    for name, before, before_key, found in comparisons:
        values = [
            (after, key, _position(item))
            for (after, key), (item, _) in zip(found, matches.primary, strict=True)
            if key
        ]
        if before_key and values and all(key != before_key for _, key, _ in values):
            after, _, position = values[0]
            changes.append(FieldChange(field=name, before=before, after=after, record=position))
    same_format = [
        item
        for item, source_format in matches.primary
        if source_format == paper.metadata.get("import_format") and item.record.publication_type
    ]
    stored_types = _types([paper.metadata.get("publication_type", "")])
    new_types = _types(item.record.publication_type for item in same_format)
    if stored_types and new_types and stored_types.keys() != new_types.keys():
        changes.append(
            FieldChange(
                field="publication_type",
                before="; ".join(stored_types.values()),
                after="; ".join(new_types.values()),
                record=_position(same_format[0]),
            )
        )
    return tuple(changes)


def _add_notices(
    record: ReferenceRecord,
    position: Position,
    targets: Iterable[tuple[_Matches, set[NoticeKind]]],
    *,
    about_other: tuple[str, str] | None = None,
) -> None:
    """Attach a record's own signals, or those of a published notice about ``about_other``."""
    pairs = list(targets)
    for notice in record.notices:
        if notice.is_notice_for != (about_other is not None) or (
            about_other is not None and about_other != (notice.of_pmid, notice.of_doi)
        ):
            continue
        for matches, recorded in pairs:
            matches.notices.setdefault(
                (notice.kind, notice.field, notice.text),
                UpdateNotice(
                    kind=notice.kind,
                    already_recorded=notice.kind in recorded,
                    from_notice_record=notice.is_notice_for,
                    field=notice.field,
                    text=notice.text,
                    record=position,
                ),
            )


@dataclass(frozen=True)
class _Compared:
    members: dict[str, _Matches]
    new: dict[Position, _Matches]
    duplicates: dict[Position, list[Position]]


def _match(
    prepared: Sequence[_Prepared],
    candidates: Sequence[ImportCandidate],
    formats: Sequence[ReferenceFormat],
    members: Sequence[_Member],
    stored: Mapping[str, _Stored],
) -> _Compared:
    """Group records by the import's own match; notices also follow a shared DOI or PMID."""
    result = _Compared({member.document_id: _Matches() for member in members}, {}, {})
    recorded = {name: _recorded_notices(paper) for name, paper in stored.items()}
    shared: dict[tuple[str, str], list[tuple[_Matches, set[NoticeKind]]]] = {}
    for member in members:
        target = (result.members[member.document_id], recorded[member.document_id])
        for name, value in (("doi", member.doi), ("pmid", member.pmid)):
            if value:
                shared.setdefault((name, value), []).append(target)
    for item, candidate in zip(prepared, candidates, strict=True):
        position = _position(item)
        record = item.record
        targets = [
            target
            for key in (("doi", record.doi), ("pmid", record.pmid))
            for target in shared.get(key, ())
        ]
        if candidate.matched_document_id is not None:
            matches = result.members[candidate.matched_document_id]
            matches.primary.append((item, formats[item.file_index - 1]))
            matches.reason = matches.reason or candidate.match_reason
            targets.append((matches, recorded[candidate.matched_document_id]))
        else:
            first = candidate.matched_record or position
            matches = result.new.setdefault(first, _Matches())
            if candidate.matched_record is not None:
                result.duplicates.setdefault(first, []).append(position)
            else:
                for name, value in (("doi", record.doi), ("pmid", record.pmid)):
                    if value:
                        shared.setdefault((name, value), []).append((matches, set()))
            targets.append((matches, set()))
        _add_notices(record, position, targets)
    for item in prepared:
        for about in dict.fromkeys(
            (notice.of_pmid, notice.of_doi)
            for notice in item.record.notices
            if notice.is_notice_for and (notice.of_pmid or notice.of_doi)
        ):
            pmid, doi = about
            targets = [*shared.get(("doi", doi), ()), *shared.get(("pmid", pmid), ())]
            _add_notices(item.record, _position(item), targets, about_other=about)
    return result


def _history(
    connection: sqlite3.Connection, collection: PaperCollection
) -> list[ReferenceImportRecord]:
    records = SQLiteReferenceImports._read_history(
        connection, collection.collection_id, limit=MAX_IMPORT_RECORDS + 1
    )
    if len(records) > MAX_IMPORT_RECORDS:
        raise CollectionError(
            "search_update_history_too_large",
            f"The collection has more than {MAX_IMPORT_RECORDS} import records; nothing was "
            "compared.",
            413,
        )
    return records


def _earlier_files(
    history: Sequence[ReferenceImportRecord], papers: Sequence[ComparedPaper]
) -> tuple[EarlierFile, ...]:
    """Oldest import first; only papers that are still members and that this file added."""
    result = []
    for record in reversed(history):
        for file in record.files:
            added = {
                paper.document_id for paper in record.papers if paper.file_index == file.file_index
            }
            current = [
                paper
                for paper in papers
                if paper.import_id == record.import_id and paper.document_id in added
            ]
            if current:
                returned = sum(paper.outcome == "returned" for paper in current)
                result.append(
                    EarlierFile(
                        import_id=record.import_id,
                        kind=record.kind,
                        imported_at=record.created_at,
                        file_name=file.file_name,
                        papers=len(current),
                        returned=returned,
                        not_returned=len(current) - returned,
                    )
                )
    return tuple(result)


def compare_search_update(
    screening: SQLitePaperScreening, files: Sequence[UploadedFile], target: ImportTarget
) -> SearchUpdateReport:
    """Report what a re-run search changes for one exact collection revision; write nothing."""
    if target.collection_id is None or target.collection_revision is None:
        raise CollectionError(
            "invalid_search_update",
            "Compare with an existing collection: send collection_id and collection_revision.",
            422,
        )
    parsed = parse_uploads(files)
    prepared, skipped = _prepare(parsed)
    with screening.collections.resolved_collection(
        target.collection_id, expected_revision=target.collection_revision
    ) as (connection, collection):
        stored = _stored(connection, collection.document_ids)
        history = _history(connection, collection)
        mode, statuses = _screening(screening, connection, collection)
    members = _members(stored, collection.document_ids)
    plan = _plan(parsed, prepared, skipped, members, set(), history)
    compared = _match(prepared, plan.candidates, [file.format for file in parsed], members, stored)
    exported: dict[tuple[MatchReason, object], list[Position]] = {}
    for item in prepared:
        for key in _keys(_signals(item)):
            if key[1] is not None:
                exported.setdefault(key, []).append(_position(item))
    added_by: dict[str, tuple[str, str]] = {}
    for record in history:
        names = {file.file_index: file.file_name for file in record.files}
        for paper in record.papers:
            origin = (record.import_id, names.get(paper.file_index, ""))
            added_by.setdefault(paper.document_id, origin)
    papers: list[ComparedPaper] = []
    for member in members:
        paper_stored = stored[member.document_id]
        matches = compared.members[member.document_id]
        source = added_by.get(member.document_id)
        # The import matches a record to one paper. A second copy of that paper is returned too.
        found = next((key for key in _keys(member) if key in exported), None)
        records = tuple(_position(item) for item, _ in matches.primary)
        status = _Status("withheld") if statuses is None else statuses[member.document_id]
        papers.append(
            ComparedPaper(
                document_id=member.document_id,
                title=paper_stored.title,
                year=paper_stored.year,
                doi=member.doi,
                pmid=member.pmid,
                outcome="returned"
                if found is not None
                else "not_returned"
                if source is not None
                else "not_from_an_import",
                status=status.status,
                last_decision=status.last_decision,
                match_reason=matches.reason or (found[0] if found else None),
                records=records or tuple(exported[found] if found else ()),
                import_id=source[0] if source else None,
                import_file=source[1] if source else None,
                notices=tuple(matches.notices.values()),
                changes=_changes(paper_stored, member, matches),
            )
        )
    new_records = tuple(
        NewRecord(
            record=(item.file_index, item.record_index),
            line=item.line,
            title=item.title,
            year=item.year,
            doi=item.doi,
            pmid=item.pmid,
            document_id=item.document_id,
            duplicate_records=tuple(
                compared.duplicates.get((item.file_index, item.record_index), ())
            ),
            notices=tuple(compared.new[item.file_index, item.record_index].notices.values()),
        )
        for item in plan.candidates
        if item.status == "new"
    )
    outcomes = [paper.outcome for paper in papers]
    alerted = [paper for paper in papers if _new_notices(paper)]
    totals = UpdateTotals(
        records_read=plan.totals.records_read,
        records_skipped=plan.totals.records_skipped,
        duplicates_in_export=plan.totals.duplicates_in_import,
        records_already_in_collection=plan.totals.duplicates_in_collection,
        new_records=len(new_records),
        papers_in_collection=len(papers),
        papers_returned=outcomes.count("returned"),
        papers_not_returned=outcomes.count("not_returned"),
        papers_not_from_an_import=outcomes.count("not_from_an_import"),
        papers_changed=sum(bool(paper.changes) for paper in papers),
        papers_with_new_notices=len(alerted),
        included_papers_with_new_notices=None
        if statuses is None
        else sum(paper.last_decision == "include" for paper in alerted),
    )
    included = [paper for paper in papers if paper.last_decision == "include"]
    excluded = sum(paper.last_decision == "exclude" for paper in papers)
    blocking: Literal["nothing_new", "capacity_exceeded"] | None = (
        "nothing_new"
        if not new_records
        else "capacity_exceeded"
        if len(papers) + len(new_records) > MAX_DOCUMENT_IDS
        else None
    )
    return SearchUpdateReport(
        collection_id=collection.collection_id,
        collection_name=collection.name,
        collection_revision=collection.revision,
        screening_mode=mode,
        screening_withheld=statuses is None,
        can_apply=blocking is None,
        blocking_reason=blocking,
        totals=totals,
        prisma_updated_review=PrismaUpdateCounts(
            previous_version=None
            if statuses is None
            else PreviousVersion(
                papers=len(papers),
                included=len(included),
                included_stale=sum(paper.status == "stale" for paper in included),
                excluded=excluded,
                undecided=len(papers) - len(included) - excluded,
            ),
            records_identified=totals.records_read,
            records_already_in_collection=totals.records_already_in_collection,
            duplicates_in_export=totals.duplicates_in_export,
            records_removed_for_other_reasons=totals.records_skipped,
            records_to_screen=totals.new_records,
        ),
        new_records=new_records,
        papers=tuple(papers),
        files=plan.files,
        earlier_files=_earlier_files(history, papers),
    )


def _new_notices(paper: ComparedPaper) -> list[UpdateNotice]:
    return [notice for notice in paper.notices if not notice.already_recorded]


def _status_text(paper: ComparedPaper) -> str:
    if paper.status == "stale":
        return f"stale (last decision: {paper.last_decision or 'none agreed'})"
    return paper.status.replace("_", " ")


def _notice_text(notice: UpdateNotice) -> str:
    source = "a separate notice, " if notice.from_notice_record else ""
    return (
        f"{_NOTICE_NAMES[notice.kind]} ({source}{notice.field}, file {notice.record[0]} record "
        f"{notice.record[1]}): {notice.text}"
    )


def _change_text(change: FieldChange) -> str:
    return f"{change.field.replace('_', ' ')}: {change.before} -> {change.after}"


def _records_text(records: Sequence[Position]) -> str:
    return ", ".join(f"{file}:{record}" for file, record in records)


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(_md(cell, 1_200) or "-" for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _section(title: str, header: Sequence[str], rows: Sequence[Sequence[str]], none: str) -> str:
    return f"## {title}\n\n" + (_table(header, rows) if rows else none + "\n")


def _markdown(report: SearchUpdateReport) -> str:
    totals, prisma = report.totals, report.prisma_updated_review
    withheld = "withheld (blind mode)"
    alerted = sorted(
        (paper for paper in report.papers if _new_notices(paper)),
        key=lambda paper: paper.last_decision != "include",
    )
    sections = [
        "# Search update report\n",
        f"Collection {_md(report.collection_name)}, revision {report.collection_revision} "
        f"(`{report.collection_id}`), compared with "
        + ", ".join(_md(file.file_name) for file in report.files)
        + ".\n",
    ]
    if report.screening_withheld:
        sections.append("Screening decisions are withheld because the team's blind mode is on.\n")
    sections += [
        _section(
            "New retractions and expressions of concern",
            ("Paper", "Screening", "What the export says"),
            [
                (paper.title, _status_text(paper), _notice_text(notice))
                for paper in alerted
                for notice in _new_notices(paper)
            ],
            "None on papers already in the collection.",
        ),
        "## Summary\n\n"
        + _table(
            ("Count", "n"),
            [
                (name.replace("_", " "), withheld if value is None else str(value))
                for name, value in totals.model_dump().items()
            ],
        ),
        _section(
            "New records",
            ("Record", "Title", "Year", "DOI", "PMID", "Notices"),
            [
                (
                    _records_text([item.record]),
                    item.title,
                    item.year,
                    item.doi,
                    item.pmid,
                    "; ".join(map(_notice_text, item.notices)),
                )
                for item in report.new_records
            ],
            "The export contains no new record.",
        ),
        _section(
            "Changed papers",
            ("Paper", "Screening", "Change"),
            [
                (paper.title, _status_text(paper), _change_text(change))
                for paper in report.papers
                for change in paper.changes
            ],
            "No title, year, DOI or publication type changed.",
        ),
        _section(
            "Papers the new export does not return",
            ("Paper", "Screening", "Added by"),
            [
                (paper.title, _status_text(paper), paper.import_file or "")
                for paper in report.papers
                if paper.outcome == "not_returned"
            ],
            "Every paper from an earlier import is in the new export.",
        ),
    ]
    if report.earlier_files:
        sections.append(
            _table(
                ("Earlier file", "Papers", "Returned", "Not returned"),
                [
                    (item.file_name, str(item.papers), str(item.returned), str(item.not_returned))
                    for item in report.earlier_files
                ],
            )
        )
    skipped = [(file.file_index, item) for file in report.files for item in file.skipped]
    if skipped:
        sections.append(
            _section(
                "Records that could not be read",
                ("Record", "Line", "Reason"),
                [
                    (f"{index}:{item.record_index}", str(item.line or ""), item.message)
                    for index, item in skipped
                ],
                "",
            )
            + "\nA paper listed as not returned may be one of these records.\n"
        )
    previous = prisma.previous_version
    sections += [
        "## Counts for the PRISMA 2020 flow diagram for updated reviews\n\n"
        + _table(
            ("Box", "n"),
            [
                (
                    "Studies included in previous version of review",
                    str(previous.included) if previous else withheld,
                ),
                *(
                    [("- of these, still to confirm (stale)", str(previous.included_stale))]
                    if previous and previous.included_stale
                    else []
                ),
                ("Records identified from this export", str(prisma.records_identified)),
                (
                    "Duplicate records removed: already in the collection",
                    str(prisma.records_already_in_collection),
                ),
                (
                    "Duplicate records removed: within the export",
                    str(prisma.duplicates_in_export),
                ),
                (
                    "Records removed for other reasons (could not be read)",
                    str(prisma.records_removed_for_other_reasons),
                ),
                ("Records to screen", str(prisma.records_to_screen)),
            ],
        ),
        _section(
            "Papers already in the collection",
            ("Paper", "Screening", "Matched by", "Records"),
            [
                (
                    paper.title,
                    _status_text(paper),
                    (paper.match_reason or "").replace("_", " "),
                    _records_text(paper.records),
                )
                for paper in report.papers
                if paper.outcome == "returned"
            ],
            "None.",
        ),
        "## Notes\n\n" + "\n".join(f"- {note}" for note in report.notes) + "\n",
    ]
    return "\n".join(sections)


CSV_FIELDS = (
    "csv_text_encoding",
    "category",
    "records",
    "document_id",
    "title",
    "year",
    "doi",
    "pmid",
    "screening_status",
    "last_decision",
    "match_reason",
    "new_notices",
    "recorded_notices",
    "changes",
    "earlier_import_id",
    "earlier_import_file",
    "skipped_reason",
)


def _csv(report: SearchUpdateReport) -> str:
    """One row per new record, per paper in the collection, and per unreadable record."""
    rows: list[dict[str, str | None]] = []
    for item in report.new_records:
        rows.append(
            {
                "category": "new",
                "records": _records_text([item.record, *item.duplicate_records]),
                "document_id": item.document_id,
                "title": item.title,
                "year": item.year,
                "doi": item.doi,
                "pmid": item.pmid,
                "new_notices": "; ".join(map(_notice_text, item.notices)),
            }
        )
    for paper in report.papers:
        rows.append(
            {
                "category": paper.outcome,
                "records": _records_text(paper.records),
                "document_id": paper.document_id,
                "title": paper.title,
                "year": paper.year,
                "doi": paper.doi,
                "pmid": paper.pmid,
                "screening_status": paper.status,
                "last_decision": paper.last_decision,
                "match_reason": paper.match_reason,
                "new_notices": "; ".join(map(_notice_text, _new_notices(paper))),
                "recorded_notices": "; ".join(
                    _notice_text(notice) for notice in paper.notices if notice.already_recorded
                ),
                "changes": "; ".join(map(_change_text, paper.changes)),
                "earlier_import_id": paper.import_id,
                "earlier_import_file": paper.import_file,
            }
        )
    for file in report.files:
        for skipped in file.skipped:
            rows.append(
                {
                    "category": "skipped",
                    "records": _records_text([(file.file_index, skipped.record_index)]),
                    "skipped_reason": skipped.reason,
                }
            )
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=CSV_FIELDS, quoting=csv.QUOTE_ALL, lineterminator="\r\n"
    )
    writer.writeheader()
    for row in rows:
        values: dict[str, str | None] = {"csv_text_encoding": "apostrophe-prefix-v1", **row}
        writer.writerow({name: csv_cell(values.get(name) or None) for name in CSV_FIELDS})
    return output.getvalue()


def export_search_update(
    report: SearchUpdateReport, format: SearchUpdateFormat = "json"
) -> ScreeningDownload:
    """Serialize one report; the same report always gives the same bytes."""
    if format == "json":
        content, media_type, extension = (
            report.model_dump_json(indent=2) + "\n",
            "application/json",
            "json",
        )
    elif format == "markdown":
        content, media_type, extension = _markdown(report), "text/markdown; charset=utf-8", "md"
    else:
        content, media_type, extension = _csv(report), "text/csv; charset=utf-8", "csv"
    return ScreeningDownload(
        content=content.encode("utf-8", "replace"),
        media_type=media_type,
        filename=f"search-update-{report.collection_id}-r{report.collection_revision}.{extension}",
    )

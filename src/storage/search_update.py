"""Compare a re-run search export with a collection: what is new, missing and changed.

Read-only. Files are parsed and matched by the reference import itself, so a record reported
as new here is exactly a record that the import would add. Adding the new records is a
separate, explicit import with ``search_update`` set. Pure and offline: no model, network,
retrieval or write, and no draft is stored.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from ingestion.reference_files import (
    MAX_TITLE_CHARACTERS,
    NoticeKind,
    ParsedReferenceFile,
    RecordNotice,
    ReferenceFormat,
    ReferenceRecord,
    SkippedRecord,
    base_title,
    notice_of_title,
    notice_of_type,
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
    _Member,
    _members,
    _plan,
    _prepare,
    _Prepared,
    _Stored,
    _stored,
    parse_uploads,
)
from retrieval.scope import MAX_DOCUMENT_IDS
from storage.csv_export import csv_cell
from storage.dual_screening import DEFAULT_REVIEWER, _read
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
Outcome = Literal["returned", "possibly_returned", "not_returned", "not_from_an_import"]
ChangedField = Literal["title", "year", "doi", "publication_type"]
Position = tuple[int, int]
_NOTICE_NAMES: dict[NoticeKind, str] = {
    "retraction": "retraction",
    "expression_of_concern": "expression of concern",
}
_IGNORED_TYPE_PREFIX = "research support"
MAX_NOTICES = 20_000
# Per paper and kind. One is enough for the warning; the rest are counted, not listed.
MAX_NOTICES_PER_PAPER = 20
MAX_MARKDOWN_MENTIONS = 50_000
MAX_MENTIONS = 200_000
_MAX_STORED_METADATA = 65_536
NOTES = (
    "This comparison is read-only: no draft, paper, collection or screening decision was "
    "written. To add the new records, import the same files into the same collection revision "
    "with search_update set.",
    "Records are matched by the reference import's own rules: exact DOI, exact PMID, identical "
    "imported content, then the same normalized title and year.",
    "Not returned is information, not a reason to exclude. Databases correct their indexing, "
    "and a file from one database cannot return papers that only another database holds. It "
    "means something only when the complete search was run again.",
    "A retraction or expression of concern is reported when the export carries it. Where the "
    "export does not say clearly which paper it concerns, it is listed to check by hand with "
    "every paper it may concern. The absence of one is not a check that a paper is sound.",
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


class NoticeToCheck(_Model):
    """A notice whose paper is not certain. ``candidates`` are document IDs, included first."""

    record: Position
    title: str
    notices: tuple[UpdateNotice, ...]
    candidates: tuple[str, ...]


class RecordedDecision(_Model):
    """One saved decision exactly as recorded; stale means at an earlier collection revision."""

    reviewer: str
    is_resolution: bool
    decision: Decision
    decision_revision: int
    collection_revision: int
    stale: bool


class FieldChange(_Model):
    field: ChangedField
    before: str
    after: str
    record: Position


class ComparedPaper(_Model):
    """One current member, in collection order, and what the new export says about it.

    ``last_decision`` is null when a team has no current outcome: no verdict is worked out from
    stale votes, and ``recorded_decisions`` lists them as they were saved.
    """

    document_id: str
    title: str
    year: str
    doi: str
    pmid: str
    outcome: Outcome
    status: PaperStatus
    last_decision: Decision | None
    recorded_decisions: tuple[RecordedDecision, ...]
    match_reason: MatchReason | None
    records: tuple[Position, ...]
    import_id: str | None
    import_file: str | None
    notices: tuple[UpdateNotice, ...]
    notices_omitted: int
    changes: tuple[FieldChange, ...]


class NewRecord(_Model):
    """One record the import would add, with the export's own duplicates of it.

    ``possible_papers`` are papers in the collection that it may repeat, although no import
    rule matches them.
    """

    record: Position
    line: int | None
    title: str
    year: str
    doi: str
    pmid: str
    document_id: str
    duplicate_records: tuple[Position, ...]
    possible_papers: tuple[str, ...]
    notices: tuple[UpdateNotice, ...]
    notices_omitted: int


class EarlierFile(_Model):
    """How many papers added by one earlier file the new export still returns."""

    import_id: str
    kind: ImportKind
    imported_at: datetime
    file_name: str
    papers: int
    returned: int
    possibly_returned: int
    not_returned: int


class UpdateTotals(_Model):
    records_read: int
    records_skipped: int
    duplicates_in_export: int
    records_already_in_collection: int
    new_records: int
    papers_in_collection: int
    papers_returned: int
    papers_possibly_returned: int
    papers_not_returned: int
    papers_not_from_an_import: int
    papers_changed: int
    papers_with_new_notices: int
    included_papers_with_new_notices: int | None
    notices_to_check_by_hand: int
    included_papers_to_check_by_hand: int | None


class PreviousVersion(_Model):
    """Latest decisions on the papers the collection already holds.

    ``unknown`` counts papers whose team decision is stale and must be confirmed first.
    """

    papers: int
    included: int
    included_stale: int
    excluded: int
    undecided: int
    unknown: int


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
    check_by_hand: tuple[NoticeToCheck, ...]
    new_records: tuple[NewRecord, ...]
    papers: tuple[ComparedPaper, ...]
    files: tuple[ImportFileSummary, ...]
    earlier_files: tuple[EarlierFile, ...]
    notes: tuple[str, ...] = NOTES


@dataclass(frozen=True)
class _Status:
    status: PaperStatus
    last_decision: Decision | None = None
    recorded: tuple[RecordedDecision, ...] = ()

    @property
    def maybe_included(self) -> bool:
        """Included now or last time, or by any saved vote while there is no team outcome."""
        if self.last_decision is not None:
            return self.last_decision == "include"
        return any(item.decision == "include" for item in self.recorded)


@dataclass
class _Matches:
    """The new export's records for one member or one new record, in file order."""

    primary: list[tuple[_Prepared, ReferenceFormat]] = field(default_factory=list)
    reason: MatchReason | None = None
    notices: dict[tuple[NoticeKind, str, str], UpdateNotice] = field(default_factory=dict)
    kinds: dict[NoticeKind, int] = field(default_factory=dict)
    omitted: int = 0

    def add(self, notice: UpdateNotice) -> None:
        key = (notice.kind, notice.field, notice.text)
        if key in self.notices:
            return
        count = self.kinds.get(notice.kind, 0)
        if count >= MAX_NOTICES_PER_PAPER:
            self.omitted += 1
            return
        self.kinds[notice.kind] = count + 1
        self.notices[key] = notice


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
                continue
            stale = review.collection_revision != collection.revision
            recorded = RecordedDecision(
                reviewer=DEFAULT_REVIEWER,
                is_resolution=False,
                decision=review.decision,
                decision_revision=review.revision,
                collection_revision=review.collection_revision,
                stale=stale,
            )
            status: PaperStatus = "stale" if stale else review.decision
            result[document_id] = _Status(status, review.decision, (recorded,))
        return "single_reviewer", result
    snapshot = _read(screening, connection, collection)
    if snapshot.protocol.blind:
        return "team", None
    for document_id in collection.document_ids:
        final = snapshot.final(document_id)
        votes = [
            RecordedDecision(
                reviewer=entry.reviewer,
                is_resolution=False,
                decision=entry.decision,
                decision_revision=entry.revision,
                collection_revision=entry.collection_revision,
                stale=not entry.current,
            )
            for entry in snapshot.decisions(document_id)
        ]
        if final.resolution is not None:
            votes.append(
                RecordedDecision(
                    reviewer=final.resolution.resolver,
                    is_resolution=True,
                    decision=final.resolution.decision,
                    decision_revision=final.resolution.revision,
                    collection_revision=final.resolution.collection_revision,
                    stale=final.resolution_status != "current",
                )
            )
        if final.decision is not None:
            result[document_id] = _Status(final.decision, final.decision, tuple(votes))
        else:
            result[document_id] = _Status(_TEAM_STATUS[final.status], None, tuple(votes))
    return "team", result


_TEAM_STATUS: dict[str, PaperStatus] = {
    "stale": "stale",
    "conflict": "conflict",
    "single_review": "single_review",
    "unscreened": "unscreened",
}


def _recorded_notices(paper: _Stored, imported_here: bool) -> set[NoticeKind]:
    """Notice kinds a reviewer of this collection could already know.

    The title and type are part of the paper. A comment field is trusted only if this
    collection's own import stored the paper; another collection may have seen it first.
    """
    signals = [notice_of_title(paper.title)]
    signals += map(notice_of_type, split_types(paper.metadata.get("publication_type", "")))
    found = {signal[0] for signal in signals if signal is not None and signal[1] != "other_record"}
    if imported_here:
        stored = split_types(paper.metadata.get("import_notices", ""))
        found.update(kind for kind in _NOTICE_NAMES if kind in stored)
    return found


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
    stored_types = _types([paper.metadata.get("publication_type", "")])
    new_types = [
        (_types([item.record.publication_type]), _position(item))
        for item, source_format in matches.primary
        if source_format == paper.metadata.get("import_format")
    ]
    new_types = [(types, position) for types, position in new_types if types]
    if stored_types and new_types and all(t.keys() != stored_types.keys() for t, _ in new_types):
        types, position = new_types[0]
        changes.append(
            FieldChange(
                field="publication_type",
                before="; ".join(stored_types.values()),
                after="; ".join(types.values()),
                record=position,
            )
        )
    return tuple(changes)


@dataclass(frozen=True)
class _Evidence:
    """One record of the export, importable or not, and what the import does with it."""

    position: Position
    record: ReferenceRecord
    candidate: ImportCandidate | None


class _Groups:
    """Union-find over papers, identifiers and titles that belong together."""

    def __init__(self) -> None:
        self._parent: dict[Hashable, Hashable] = {}

    def root(self, node: Hashable) -> Hashable:
        parent = self._parent.setdefault(node, node)
        while parent != node:
            self._parent[node] = self._parent[parent]
            node, parent = parent, self._parent[parent]
        return node

    def join(self, nodes: Sequence[Hashable]) -> None:
        for node in nodes[1:]:
            self._parent[self.root(node)] = self.root(nodes[0])


def _identifiers(doi: str, pmid: str) -> list[Hashable]:
    return [(name, value) for name, value in (("doi", doi), ("pmid", pmid)) if value]


def _title_node(title: str) -> list[Hashable]:
    """The import's rule for titles, at least four words, but without the year."""
    words = base_title(title)
    return [("title", words)] if words.count(" ") >= 3 else []


class _Linker:
    """Which papers a notice concerns, and which it may concern.

    A paper is certain when it has the identifier itself, or when it is the only paper that the
    export's records tie to that identifier. Everything reached through a title, or through an
    identifier that leads to several papers, is only possible.
    """

    def __init__(
        self,
        members: Sequence[_Member],
        stored: Mapping[str, _Stored],
        evidence: Sequence[_Evidence],
    ) -> None:
        self._order = [member.document_id for member in members]
        self._owners: dict[Hashable, list[str]] = {}
        self._titles: dict[str, list[str]] = {}
        self._words: list[tuple[str, str]] = []
        self.notices = {
            name for name, paper in stored.items() if paper.notice_mark == "other_record"
        }
        self._exact, self._loose = _Groups(), _Groups()
        for member in members:
            identifiers = _identifiers(member.doi, member.pmid)
            title = stored[member.document_id].title
            for node in identifiers:
                self._owners.setdefault(node, []).append(member.document_id)
            if member.document_id in self.notices:
                continue
            self._exact.join([member.document_id, *identifiers])
            self._loose.join([member.document_id, *identifiers, *_title_node(title)])
            words = base_title(title)
            if words:
                self._titles.setdefault(words, []).append(member.document_id)
                if words.count(" ") >= 3:
                    self._words.append((f" {words} ", member.document_id))
        for item in evidence:
            if item.record.notice_mark != "other_record":
                identifiers = _identifiers(item.record.doi, item.record.pmid)
                self._exact.join(identifiers)
                self._loose.join([*identifiers, *_title_node(item.record.title)])
        self._exact_members = self._by_root(self._exact)
        self._loose_members = self._by_root(self._loose)
        self._positions: dict[Hashable, list[Position]] = {}
        for item in evidence:
            nodes = self._nodes(item.record)
            if nodes and item.record.notice_mark != "other_record":
                self._positions.setdefault(self._loose.root(nodes[0]), []).append(item.position)

    def _by_root(self, groups: _Groups) -> dict[Hashable, list[str]]:
        result: dict[Hashable, list[str]] = {}
        for name in self._order:
            if name not in self.notices:
                result.setdefault(groups.root(name), []).append(name)
        return result

    @staticmethod
    def _nodes(record: ReferenceRecord) -> list[Hashable]:
        return [*_identifiers(record.doi, record.pmid), *_title_node(record.title)]

    def owners(self, record: ReferenceRecord) -> set[str]:
        """Papers stored with one of the record's own identifiers."""
        nodes = _identifiers(record.doi, record.pmid)
        return {name for node in nodes for name in self._owners.get(node, ())}

    def possible(self, record: ReferenceRecord) -> set[str]:
        """Papers a record may repeat, through identifiers of other records or its title."""
        return {
            name
            for node in self._nodes(record)
            for name in self._loose_members.get(self._loose.root(node), ())
        }

    def positions(self, document_id: str) -> tuple[Position, ...]:
        return tuple(self._positions.get(self._loose.root(document_id), ()))

    def _named(self, nodes: Sequence[Hashable]) -> tuple[set[str], set[str]]:
        certain: set[str] = set()
        possible: set[str] = set()
        for node in nodes:
            group = self._exact_members.get(self._exact.root(node), [])
            own = self._owners.get(node, [])
            certain.update(own or (group if len(group) == 1 else ()))
            possible.update(group, self._loose_members.get(self._loose.root(node), ()))
        return certain, possible

    def link(self, item: _Evidence, notice: RecordNotice) -> tuple[set[str], set[str]]:
        """Certain and other possible papers for one notice of one record."""
        record = item.record
        matched = item.candidate.matched_document_id if item.candidate is not None else None
        if notice.about == "this_record":
            certain, possible = self._named(_identifiers(record.doi, record.pmid))
            certain |= self.owners(record)
            possible |= self.possible(record)
            possible.update(self._titles.get(base_title(record.title), ()))
            if matched is not None:
                possible.add(matched)
                if possible == {matched} and not self._conflicts(matched, record):
                    certain.add(matched)
            return certain, possible - certain
        certain, possible = self._named(notice.of)
        own = self.owners(record)
        if notice.about == "unclear":
            certain |= own
            possible |= self.possible(record)
        possible |= {name for name in own if name not in self.notices}
        title = f" {title_words(record.title)} "
        possible.update(name for words, name in self._words if words in title)
        return certain, possible - certain

    def _conflicts(self, document_id: str, record: ReferenceRecord) -> bool:
        """The paper is stored with another DOI or PMID than the record that repeats its title."""
        kinds = {node[0] for node in self._owned(document_id)}
        nodes = _identifiers(record.doi, record.pmid)
        return any(
            isinstance(node, tuple)
            and node[0] in kinds
            and document_id not in self._owners.get(node, ())
            for node in nodes
        )

    def _owned(self, document_id: str) -> list[tuple[str, str]]:
        return [
            node
            for node, names in self._owners.items()
            if document_id in names and isinstance(node, tuple)
        ]


@dataclass(frozen=True)
class _Compared:
    members: dict[str, _Matches]
    new: dict[Position, _Matches]
    duplicates: dict[Position, list[Position]]
    by_hand: list[NoticeToCheck]


def _evidence(
    prepared: Sequence[_Prepared],
    candidates: Sequence[ImportCandidate],
    skipped: Mapping[int, Sequence[SkippedRecord]],
) -> list[_Evidence]:
    """Every record in file order, with those the import skips because of a limit or an error."""
    found = [
        _Evidence(_position(item), item.record, candidate)
        for item, candidate in zip(prepared, candidates, strict=True)
    ]
    found += [
        _Evidence((file_index, item.record_index), item.record, None)
        for file_index, items in skipped.items()
        for item in items
        if item.record is not None
    ]
    return sorted(found, key=lambda item: item.position)


def _notice(notice: RecordNotice, position: Position, recorded: bool) -> UpdateNotice:
    return UpdateNotice(
        kind=notice.kind,
        already_recorded=recorded,
        from_notice_record=notice.about == "other_record",
        field=notice.field,
        text=notice.text,
        record=position,
    )


def _match(
    prepared: Sequence[_Prepared],
    candidates: Sequence[ImportCandidate],
    evidence: Sequence[_Evidence],
    parsed: Sequence[ParsedReferenceFile],
    linker: _Linker,
    stored: Mapping[str, _Stored],
    statuses: Mapping[str, _Status],
    imported_here: frozenset[str],
) -> _Compared:
    """Group records by the import's own match, then link every notice to papers."""
    result = _Compared({name: _Matches() for name in stored}, {}, {}, [])
    recorded = {
        name: _recorded_notices(paper, name in imported_here) for name, paper in stored.items()
    }
    new_by_identifier: dict[Hashable, dict[int, _Matches]] = {}
    for item, candidate in zip(prepared, candidates, strict=True):
        position, record = _position(item), item.record
        if candidate.matched_document_id is not None:
            name = candidate.matched_document_id
            if record.notice_mark == "other_record" and name not in linker.notices:
                continue  # A notice that shares the paper's DOI is not the paper.
            matches = result.members[name]
            matches.primary.append((item, parsed[item.file_index - 1].format))
            matches.reason = matches.reason or candidate.match_reason
            continue
        first = candidate.matched_record or position
        matches = result.new.setdefault(first, _Matches())
        if candidate.matched_record is not None:
            result.duplicates.setdefault(first, []).append(position)
        for node in _identifiers(record.doi, record.pmid):
            new_by_identifier.setdefault(node, {})[id(matches)] = matches
    ranks = {name: rank for rank, name in enumerate(stored)}
    for source in evidence:
        unsure: dict[str, None] = {}
        listed: list[UpdateNotice] = []
        links: dict[Hashable, tuple[set[str], set[str]]] = {}
        for notice in source.record.notices:
            key = (notice.about, notice.of)
            if key not in links:
                links[key] = linker.link(source, notice)
            certain, possible = links[key]
            targets = [(result.members[name], recorded[name]) for name in certain]
            new = _new_targets(source, notice, result.new, new_by_identifier)
            targets += [(matches, set()) for matches in new]
            for matches, known in targets:
                matches.add(_notice(notice, source.position, notice.kind in known))
            if possible or not targets:
                known_everywhere = bool(possible) and all(
                    notice.kind in recorded[name] for name in possible
                )
                listed.append(_notice(notice, source.position, known_everywhere))
                unsure.update(dict.fromkeys(possible))
        if listed:
            result.by_hand.append(
                NoticeToCheck(
                    record=source.position,
                    title=source.record.title[:MAX_TITLE_CHARACTERS],
                    notices=tuple(listed),
                    candidates=tuple(
                        sorted(
                            unsure,
                            key=lambda name: (
                                name not in statuses or not statuses[name].maybe_included,
                                ranks[name],
                            ),
                        )
                    ),
                )
            )
    return result


def _new_targets(
    source: _Evidence,
    notice: RecordNotice,
    new: Mapping[Position, _Matches],
    by_identifier: Mapping[Hashable, Mapping[int, _Matches]],
) -> list[_Matches]:
    """New records that the notice marks or names."""
    if notice.about == "unclear":
        return []
    if notice.about == "other_record":
        nodes: Sequence[Hashable] = notice.of
    else:
        nodes = _identifiers(source.record.doi, source.record.pmid)
    found: dict[int, _Matches] = {}
    for node in nodes:
        found.update(by_identifier.get(node, {}))
    if notice.about == "this_record" and source.candidate is not None:
        own = new.get(source.candidate.matched_record or source.position)
        if own is not None:
            found[id(own)] = own
    return list(found.values())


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
                outcomes = [paper.outcome for paper in current]
                result.append(
                    EarlierFile(
                        import_id=record.import_id,
                        kind=record.kind,
                        imported_at=record.created_at,
                        file_name=file.file_name,
                        papers=len(current),
                        returned=outcomes.count("returned"),
                        possibly_returned=outcomes.count("possibly_returned"),
                        not_returned=outcomes.count("not_returned"),
                    )
                )
    return tuple(result)


def _require_readable(connection: sqlite3.Connection, collection: PaperCollection) -> None:
    """Refuse papers whose metadata is not read in full; their identifiers would be missing."""
    row = connection.execute(
        "SELECT COUNT(*) FROM documents WHERE document_id IN (SELECT value FROM json_each(?)) "
        "AND typeof(metadata) = 'text' AND length(metadata) > ?",
        (json.dumps(collection.document_ids), _MAX_STORED_METADATA),
    ).fetchone()
    if row[0]:
        raise CollectionError(
            "search_update_metadata_too_large",
            f"{row[0]} papers in the collection have more than {_MAX_STORED_METADATA} characters "
            "of metadata, so a notice about them could be missed. Nothing was compared.",
            409,
        )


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
        _require_readable(connection, collection)
        stored = _stored(connection, collection.document_ids)
        history = _history(connection, collection)
        mode, statuses = _screening(screening, connection, collection)
    members = _members(stored, collection.document_ids)
    plan = _plan(parsed, prepared, skipped, members, set(), history)
    known = {member.document_id: stored[member.document_id] for member in members}
    evidence = _evidence(prepared, plan.candidates, skipped)
    if sum(len(item.record.notices) for item in evidence) > MAX_NOTICES:
        raise CollectionError(
            "search_update_too_many_notices",
            f"The export has more than {MAX_NOTICES} retraction or concern notes; split it. "
            "Nothing was compared.",
            413,
        )
    linker = _Linker(members, known, evidence)
    imported_here = frozenset(
        paper.document_id for record in history for paper in record.papers if paper.created
    )
    compared = _match(
        prepared, plan.candidates, evidence, parsed, linker, known, statuses or {}, imported_here
    )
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
        # The import matches a record to one paper; others it may repeat are only possible.
        records = tuple(_position(item) for item, _ in matches.primary)
        possible = () if records else linker.positions(member.document_id)
        status = _Status("withheld") if statuses is None else statuses[member.document_id]
        papers.append(
            ComparedPaper(
                document_id=member.document_id,
                title=paper_stored.title,
                year=paper_stored.year,
                doi=member.doi,
                pmid=member.pmid,
                outcome="returned"
                if records
                else "possibly_returned"
                if possible
                else "not_returned"
                if source is not None
                else "not_from_an_import",
                status=status.status,
                last_decision=status.last_decision,
                recorded_decisions=status.recorded,
                match_reason=matches.reason,
                records=records or possible,
                import_id=source[0] if source else None,
                import_file=source[1] if source else None,
                notices=tuple(matches.notices.values()),
                notices_omitted=matches.omitted,
                changes=_changes(paper_stored, member, matches),
            )
        )
    possible_papers: dict[Position, tuple[str, ...]] = {}
    for prepared_item in prepared:
        exported = prepared_item.record
        similar = set() if exported.notice_mark == "other_record" else linker.possible(exported)
        possible_papers[_position(prepared_item)] = tuple(name for name in known if name in similar)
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
            possible_papers=possible_papers[item.file_index, item.record_index],
            notices=tuple(compared.new[item.file_index, item.record_index].notices.values()),
            notices_omitted=compared.new[item.file_index, item.record_index].omitted,
        )
        for item in plan.candidates
        if item.status == "new"
    )
    mentions = sum(len(item.candidates) for item in compared.by_hand)
    mentions += sum(len(item.possible_papers) for item in new_records)
    if mentions > MAX_MENTIONS:
        raise CollectionError(
            "search_update_too_many_candidates",
            f"The report would name possible papers {mentions} times (at most {MAX_MENTIONS}). "
            "Split the export; nothing was left out silently.",
            413,
        )
    outcomes = [paper.outcome for paper in papers]
    alerted = [paper for paper in papers if _new_notices(paper)]
    to_check = [item for item in compared.by_hand if not _recorded_everywhere(item)]
    unsure = {name for item in to_check for name in item.candidates}
    totals = UpdateTotals(
        records_read=plan.totals.records_read,
        records_skipped=plan.totals.records_skipped,
        duplicates_in_export=plan.totals.duplicates_in_import,
        records_already_in_collection=plan.totals.duplicates_in_collection,
        new_records=len(new_records),
        papers_in_collection=len(papers),
        papers_returned=outcomes.count("returned"),
        papers_possibly_returned=outcomes.count("possibly_returned"),
        papers_not_returned=outcomes.count("not_returned"),
        papers_not_from_an_import=outcomes.count("not_from_an_import"),
        papers_changed=sum(bool(paper.changes) for paper in papers),
        papers_with_new_notices=len(alerted),
        included_papers_with_new_notices=None
        if statuses is None
        else sum(statuses[paper.document_id].maybe_included for paper in alerted),
        notices_to_check_by_hand=len(to_check),
        included_papers_to_check_by_hand=None
        if statuses is None
        else sum(statuses[name].maybe_included for name in unsure),
    )
    included = [paper for paper in papers if paper.last_decision == "include"]
    excluded = sum(paper.last_decision == "exclude" for paper in papers)
    unknown = sum(paper.status == "stale" and paper.last_decision is None for paper in papers)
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
                undecided=len(papers) - len(included) - excluded - unknown,
                unknown=unknown,
            ),
            records_identified=totals.records_read,
            records_already_in_collection=totals.records_already_in_collection,
            duplicates_in_export=totals.duplicates_in_export,
            records_removed_for_other_reasons=totals.records_skipped,
            records_to_screen=totals.new_records,
        ),
        check_by_hand=tuple(compared.by_hand),
        new_records=new_records,
        papers=tuple(papers),
        files=plan.files,
        earlier_files=_earlier_files(history, papers),
    )


def _new_notices(paper: ComparedPaper) -> list[UpdateNotice]:
    return [notice for notice in paper.notices if not notice.already_recorded]


def _recorded_everywhere(item: NoticeToCheck) -> bool:
    return all(notice.already_recorded for notice in item.notices)


def _maybe_included(paper: ComparedPaper) -> bool:
    return _Status(paper.status, paper.last_decision, paper.recorded_decisions).maybe_included


def _decision_text(item: RecordedDecision) -> str:
    who = f"{item.reviewer}'s resolution" if item.is_resolution else item.reviewer
    stale = ", stale" if item.stale else ""
    return f"{who}: {item.decision} (collection revision {item.collection_revision}{stale})"


def _status_text(paper: ComparedPaper) -> str:
    status = paper.status.replace("_", " ")
    if paper.status == "stale" and paper.last_decision is not None:
        return f"stale (last decision: {paper.last_decision})"
    if paper.last_decision is None and paper.recorded_decisions:
        return f"{status}; " + "; ".join(map(_decision_text, paper.recorded_decisions))
    return status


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


# Cells hold bounded values, so this only guards the layout and never hides a notice.
_MAX_CELL = 1_000_000


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(_md(cell, _MAX_CELL) or "-" for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _section(title: str, header: Sequence[str], rows: Sequence[Sequence[str]], none: str) -> str:
    return f"## {title}\n\n" + (_table(header, rows) if rows else none + "\n")


def _markdown(report: SearchUpdateReport) -> str:
    totals, prisma = report.totals, report.prisma_updated_review
    withheld = "withheld (blind mode)"
    alerted = sorted(
        (paper for paper in report.papers if _new_notices(paper)),
        key=lambda paper: not _maybe_included(paper),
    )
    by_id = {paper.document_id: paper for paper in report.papers}
    mentions = sum(len(item.notices) * len(item.candidates) for item in report.check_by_hand)
    mentions += sum(len(item.possible_papers) for item in report.new_records)
    if mentions > MAX_MARKDOWN_MENTIONS:
        raise CollectionError(
            "search_update_markdown_too_large",
            f"The Markdown report would name possible papers {mentions} times (at most "
            f"{MAX_MARKDOWN_MENTIONS}). Use output=json or csv; nothing was left out silently.",
            413,
        )

    def named(identifiers: Iterable[str]) -> str:
        return "; ".join(
            f"{by_id[name].title[:300]} [{_status_text(by_id[name])}]" for name in identifiers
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
            ]
            + [
                (paper.title, _status_text(paper), f"{paper.notices_omitted} more notices")
                for paper in alerted
                if paper.notices_omitted
            ],
            "None that clearly names a paper in the collection.",
        ),
        _section(
            "Notices to check by hand",
            ("Record", "Title of the record", "What the export says", "Papers it may concern"),
            [
                (
                    _records_text([item.record]),
                    item.title,
                    _notice_text(notice),
                    named(item.candidates) or "no paper in the collection found",
                )
                for item in report.check_by_hand
                for notice in item.notices
                if not notice.already_recorded
            ],
            "None.",
        ),
        _section(
            "Retractions and concerns on new records",
            ("Record", "Title", "What the export says"),
            [
                (_records_text([item.record]), item.title, _notice_text(notice))
                for item in report.new_records
                for notice in item.notices
            ]
            + [
                (_records_text([item.record]), item.title, f"{item.notices_omitted} more notices")
                for item in report.new_records
                if item.notices_omitted
            ],
            "None.",
        ),
        _section(
            "Notices already recorded at import",
            ("Paper", "Screening", "What the export says"),
            [
                (paper.title, _status_text(paper), _notice_text(notice))
                for paper in report.papers
                for notice in paper.notices
                if notice.already_recorded
            ]
            + [
                (by_id[name].title, _status_text(by_id[name]), _notice_text(notice))
                for item in report.check_by_hand
                for notice in item.notices
                if notice.already_recorded
                for name in item.candidates
            ],
            "None.",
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
            ("Record", "Title", "Year", "DOI", "PMID", "May repeat"),
            [
                (
                    _records_text([item.record]),
                    item.title,
                    item.year,
                    item.doi,
                    item.pmid,
                    named(item.possible_papers),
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
            "None.",
        ),
        _section(
            "Papers the new export may return",
            ("Paper", "Screening", "Records"),
            [
                (paper.title, _status_text(paper), _records_text(paper.records))
                for paper in report.papers
                if paper.outcome == "possibly_returned"
            ],
            "None.",
        ),
    ]
    if report.earlier_files:
        sections.append(
            _table(
                ("Earlier file", "Papers", "Returned", "Possibly returned", "Not returned"),
                [
                    (
                        item.file_name,
                        *map(
                            str,
                            (
                                item.papers,
                                item.returned,
                                item.possibly_returned,
                                item.not_returned,
                            ),
                        ),
                    )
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
                *(
                    [("- team decision unknown until confirmed (stale)", str(previous.unknown))]
                    if previous and previous.unknown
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
    "recorded_decisions",
    "match_reason",
    "possible_papers",
    "new_notices",
    "recorded_notices",
    "notices_omitted",
    "changes",
    "earlier_import_id",
    "earlier_import_file",
    "skipped_reason",
)


def _notice_columns(notices: Sequence[UpdateNotice], omitted: int) -> dict[str, str | None]:
    return {
        "new_notices": "; ".join(
            _notice_text(item) for item in notices if not item.already_recorded
        ),
        "recorded_notices": "; ".join(
            _notice_text(item) for item in notices if item.already_recorded
        ),
        "notices_omitted": str(omitted) if omitted else None,
    }


def _csv(report: SearchUpdateReport) -> str:
    """One row per new record, notice to check, paper in the collection and unreadable record."""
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
                "possible_papers": "; ".join(item.possible_papers),
                **_notice_columns(item.notices, item.notices_omitted),
            }
        )
    for check in report.check_by_hand:
        rows.append(
            {
                "category": "check_by_hand",
                "records": _records_text([check.record]),
                "title": check.title,
                "possible_papers": "; ".join(check.candidates),
                **_notice_columns(check.notices, 0),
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
                "recorded_decisions": "; ".join(map(_decision_text, paper.recorded_decisions)),
                "match_reason": paper.match_reason,
                **_notice_columns(paper.notices, paper.notices_omitted),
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

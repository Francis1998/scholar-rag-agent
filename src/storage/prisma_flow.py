"""PRISMA 2020 flow diagram counts derived from this repository's own auditable records.

Identification comes from saved reference-import records (records read per uploaded file,
duplicates and skipped records) and current collection membership. Screening comes from
saved human decisions at one exact collection revision: the unlabeled reviewer's current
include/exclude decisions, or, once named reviewers exist, final team outcomes (a current
resolution first, then agreement of two or more current independent decisions). The
repository records one screening stage, mapped to "Records screened/excluded"; later
full-text boxes pass through unless the user supplies labelled counts. Pure and offline:
no model, network, retrieval or write.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from ingestion.reference_import import ReferenceImportRecord
from retrieval.scope import MAX_DOCUMENT_IDS
from storage.document_catalog import Identity
from storage.dual_screening import DEFAULT_REVIEWER, _read
from storage.paper_collections import (
    CollectionError,
    CollectionId,
    CollectionName,
    PaperCollection,
    Revision,
)
from storage.paper_screening import Reason, SQLitePaperScreening

MAX_COUNT = 100_000_000
MAX_SOURCE_OVERRIDES = 64
MAX_REASON_OVERRIDES = 50
MAX_OVERRIDE_TEXT = 200
MAX_IMPORT_RECORDS = 1_000
MAX_FLOW_BYTES = 1_048_576
TEMPLATE = (
    "PRISMA 2020 flow diagram for new systematic reviews which included searches of "
    "databases and registers only"
)
CITATION = (
    "Adapted from the PRISMA 2020 flow diagram template: Page MJ, McKenzie JE, Bossuyt PM, "
    "et al. BMJ 2021;372:n71. CC BY 4.0."
)
Basis = Literal["recorded", "derived", "user_supplied", "withheld"]
SourceKind = Literal["database", "register"]
ScreeningMode = Literal["single_reviewer", "team"]
OutcomeStatus = Literal["include", "exclude", "awaiting"]
AwaitingStatus = Literal[
    "unscreened", "unsure", "stale", "single_review", "agreed_unsure", "conflict"
]
DecisionBasis = Literal["single_reviewer_decision", "team_agreement", "team_resolution"]
_SOURCE_TYPE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_FORMATS = {"ris": "RIS", "medline": "MEDLINE", "csl_json": "CSL-JSON", "csv": "CSV", "tsv": "TSV"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
REASONS_DIFFER = "No single recorded reason (independent reviewers gave different reasons)"
REMOVED = "imported, then removed from the collection"
SCREENED_THEN_REMOVED = (
    "imported, screened at an earlier revision, then removed from the collection"
)
_Count = Annotated[int, Field(strict=True, ge=0, le=MAX_COUNT)]


def _single_line(value: str) -> str:
    if not value.strip() or _CONTROL.search(value):
        raise ValueError("Use one nonblank line without control characters.")
    return value


OverrideText = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_OVERRIDE_TEXT),
    AfterValidator(_single_line),
]
SourceKey = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        max_length=80,
        pattern=r"^(?:imp_[0-9a-f]{32}:[1-9][0-9]{0,2}|direct:[a-z0-9][a-z0-9._-]{0,63})$",
    ),
]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceOverride(_Model):
    """Relabel or reclassify one source, or state its search hit count, as the user."""

    label: OverrideText | None = None
    kind: SourceKind | None = None
    records: _Count | None = None

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if self.label is None and self.kind is None and self.records is None:
            raise ValueError("A source override needs a label, kind or records count.")
        return self


class ReasonCount(_Model):
    reason: OverrideText
    count: Annotated[int, Field(strict=True, ge=1, le=MAX_COUNT)]


class PrismaOverrides(_Model):
    """Explicit user-supplied counts; every one is labelled user_supplied in all outputs."""

    sources: dict[SourceKey, SourceOverride] = Field(
        default_factory=dict, max_length=MAX_SOURCE_OVERRIDES
    )
    duplicates_removed: _Count | None = None
    automation_excluded: _Count | None = None
    other_removed: _Count | None = None
    reports_not_retrieved: _Count | None = None
    reports_excluded: tuple[ReasonCount, ...] | None = Field(
        default=None, max_length=MAX_REASON_OVERRIDES
    )
    studies_included: _Count | None = None

    @model_validator(mode="after")
    def _distinct_reasons(self) -> Self:
        reasons = [item.reason for item in self.reports_excluded or ()]
        if len(reasons) != len(set(reasons)):
            raise ValueError("Each reports_excluded reason may appear once.")
        return self

    def full_text(self) -> bool:
        return (
            self.reports_not_retrieved is not None
            or self.reports_excluded is not None
            or self.studies_included is not None
        )


class DecisionRef(_Model):
    """Which saved decision made a member's screening outcome final."""

    document_id: Identity
    basis: DecisionBasis
    reviewers: tuple[str, ...] = Field(min_length=1, max_length=10)
    revisions: tuple[int, ...] = Field(min_length=1, max_length=10)


class MemberOutcome(_Model):
    """One current member: a resolved include/exclude, or still awaiting a decision."""

    document_id: Identity
    status: OutcomeStatus
    awaiting: AwaitingStatus | None = None
    exclusion_reason: Reason | None = None
    decision: DecisionRef | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        resolved = self.status != "awaiting"
        if (
            resolved != (self.decision is not None)
            or resolved == (self.awaiting is not None)
            or (self.exclusion_reason is not None and self.status != "exclude")
            or (self.decision is not None and self.decision.document_id != self.document_id)
        ):
            raise ValueError("Outcome status, decision and awaiting state must agree.")
        return self


class ScreeningOutcomes(_Model):
    """Resolved outcomes in membership order; empty and withheld while team blind mode is on."""

    mode: ScreeningMode
    blind: bool
    withheld: bool
    outcomes: tuple[MemberOutcome, ...] = Field(max_length=MAX_DOCUMENT_IDS)

    @model_validator(mode="after")
    def _withheld_means_empty(self) -> Self:
        if self.withheld != (self.mode == "team" and self.blind) or (
            self.withheld and self.outcomes
        ):
            raise ValueError("Only team blind mode withholds outcomes, and then lists none.")
        return self


class PrismaInputs(_Model):
    """Everything the pure builder reads, taken from one database snapshot."""

    collection: PaperCollection
    imports: tuple[ReferenceImportRecord, ...] = Field(max_length=MAX_IMPORT_RECORDS)
    member_source_types: dict[str, str]
    screening: ScreeningOutcomes
    # Imported papers no longer in the collection that have a saved screening decision, so
    # they were screened while members (decisions need membership) before their removal.
    screened_before_removal: tuple[str, ...] = Field(default=(), max_length=MAX_IMPORT_RECORDS)

    @model_validator(mode="after")
    def _members_match(self) -> Self:
        members = self.collection.document_ids
        if (
            set(self.member_source_types) != set(members)
            or (
                not self.screening.withheld
                and tuple(item.document_id for item in self.screening.outcomes) != members
            )
            or set(self.screened_before_removal) & set(members)
        ):
            raise ValueError("Inputs must describe exactly the current members, in order.")
        if any(record.collection_id != self.collection.collection_id for record in self.imports):
            raise ValueError("Import records must belong to this collection.")
        return self


class Provenance(_Model):
    import_ids: tuple[str, ...] = ()
    document_ids: tuple[Identity, ...] = ()
    decisions: tuple[DecisionRef, ...] = ()


class PrismaCount(_Model):
    """One box count, how it was obtained, and what a user override replaced."""

    count: int | None = Field(strict=True, ge=0)
    basis: Basis
    replaced_count: int | None = None
    provenance: Provenance = Provenance()

    @model_validator(mode="after")
    def _basis_rules(self) -> Self:
        if (self.basis == "withheld") != (self.count is None) or (
            (self.basis == "user_supplied") != (self.replaced_count is not None)
        ):
            raise ValueError("Only withheld counts are empty; only user counts replace one.")
        return self


class PrismaSource(_Model):
    """Records identified from one uploaded file, or members added without an import record."""

    key: SourceKey
    label: str
    recorded_label: str
    label_basis: Literal["recorded", "user_supplied"]
    kind: SourceKind
    kind_basis: Literal["default", "user_supplied"]
    records: int = Field(strict=True, ge=0)
    recorded_records: int = Field(strict=True, ge=0)
    records_basis: Literal["recorded", "user_supplied"]
    import_id: str | None = None
    imported_at: AwareDatetime | None = None
    file_index: int | None = None
    file_name: str | None = None
    format: str | None = None
    file_sha256: str | None = None
    document_ids: tuple[Identity, ...] = ()


class ReasonGroup(_Model):
    """Exact reason text (None: no single recorded reason) with its count and members."""

    reason: str | None
    count: int = Field(strict=True, ge=1)
    basis: Literal["recorded", "user_supplied"]
    document_ids: tuple[Identity, ...] = ()
    import_ids: tuple[str, ...] = ()


class ConsistencyCheck(_Model):
    """``left relation right`` must hold; equations also require nonnegative counts."""

    name: str
    equation: str
    left: int
    relation: Literal["=", "<="] = "="
    right: int
    holds: bool


class ImportedOccurrence(_Model):
    """An imported paper that is no longer the current member it was imported as."""

    import_id: str
    document_id: Identity


def _canonical(data: object) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


class PrismaFlow(_Model):
    """Every PRISMA 2020 box count with its basis and provenance, plus checks and notes."""

    schema_version: Literal["1.0"] = "1.0"
    template: str = TEMPLATE
    citation: str = CITATION
    collection_id: CollectionId
    collection_name: CollectionName
    collection_revision: Revision
    screening_mode: ScreeningMode
    blind_mode: bool
    screening_withheld: bool
    complete: bool
    current_members: int = Field(strict=True, ge=1, le=MAX_DOCUMENT_IDS)
    import_ids: tuple[str, ...]
    sources: tuple[PrismaSource, ...]
    identified: PrismaCount
    databases: int = Field(strict=True, ge=0)
    registers: int = Field(strict=True, ge=0)
    duplicates_removed: PrismaCount
    duplicates_within_import: int = Field(strict=True, ge=0)
    duplicates_of_existing_members: int = Field(strict=True, ge=0)
    automation_excluded: PrismaCount
    other_removed: PrismaCount
    other_removed_reasons: tuple[ReasonGroup, ...]
    removed_after_import: tuple[ImportedOccurrence, ...]
    records_screened: PrismaCount
    records_excluded: PrismaCount
    records_excluded_reasons: tuple[ReasonGroup, ...]
    records_awaiting: PrismaCount
    awaiting_breakdown: dict[str, int]
    reports_sought: PrismaCount
    reports_not_retrieved: PrismaCount
    reports_assessed: PrismaCount
    reports_excluded: PrismaCount
    reports_excluded_reasons: tuple[ReasonGroup, ...]
    studies_included: PrismaCount
    reports_included: PrismaCount
    checks: tuple[ConsistencyCheck, ...]
    overrides: PrismaOverrides
    notes: tuple[str, ...]
    flow_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _digest_and_checks(self) -> Self:
        if flow_digest(self.model_dump(mode="json")) != self.flow_sha256:
            raise ValueError("flow_sha256 must be the digest of every other field.")
        if not all(check.holds for check in self.checks):
            raise ValueError("A PRISMA flow must satisfy every consistency check.")
        return self

    def validated(self) -> Self:
        """Revalidate before rendering: frozen models still allow unchecked model_copy."""
        try:
            return type(self).model_validate(self.model_dump())
        except (ValidationError, ValueError, TypeError) as exc:
            raise CollectionError(
                "invalid_prisma_flow",
                "The PRISMA flow fields are invalid or inconsistent; nothing was rendered.",
                409,
            ) from exc

    def to_json(self) -> str:
        data = self.validated().model_dump(mode="json")
        return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def flow_digest(data: Mapping[str, object]) -> str:
    """SHA-256 of the canonical JSON of every field except the digest itself."""
    return hashlib.sha256(
        _canonical({key: value for key, value in data.items() if key != "flow_sha256"})
    ).hexdigest()


def _invalid_import() -> CollectionError:
    return CollectionError(
        "invalid_reference_import_record",
        "A saved import record is invalid or inconsistent; nothing was drawn or repaired.",
        409,
    )


def _invalid_overrides(message: str) -> CollectionError:
    return CollectionError("invalid_prisma_overrides", message + " Nothing was drawn.", 422)


_FILE_COUNTS = (
    "byte_count",
    "records_read",
    "records_skipped",
    "duplicates_in_import",
    "duplicates_in_collection",
    "papers_to_add",
)


def _negative(record: ReferenceImportRecord) -> bool:
    totals = record.totals.model_dump()
    return (
        any(value < 0 for value in totals.values() if isinstance(value, int))
        or any(value < 0 for value in totals["labels"].values())
        or any(getattr(file, name) < 0 for file in record.files for name in _FILE_COUNTS)
        or any(value < 0 for file in record.files for value in file.skipped_reasons.values())
    )


_IDENTITY = TypeAdapter(Identity)


def _readable(record: ReferenceImportRecord) -> bool:
    """Saved fields that the import schema allows but the flow's models cannot represent."""
    if record.created_at.utcoffset() is None:
        return False
    try:
        for paper in record.papers:
            _IDENTITY.validate_python(paper.document_id)
    except ValidationError:
        return False
    return True


def _checked_imports(
    records: Sequence[ReferenceImportRecord], collection_revision: int
) -> tuple[ReferenceImportRecord, ...]:
    """In commit order (each import increments the collection revision); counts partition."""
    if not all(_readable(record) for record in records):
        raise _invalid_import()
    ordered = tuple(
        sorted(
            records,
            key=lambda record: (record.collection_revision, record.created_at, record.import_id),
        )
    )
    revisions = [record.collection_revision for record in ordered]
    if (
        len({record.import_id for record in ordered}) != len(ordered)
        or len(set(revisions)) != len(revisions)
        or any(revision > collection_revision for revision in revisions)
    ):
        raise _invalid_import()
    for record in ordered:
        totals = record.totals
        files = record.files
        indexes = [file.file_index for file in files]
        if _negative(record) or (
            indexes != list(range(1, len(files) + 1))
            or totals.files != len(files)
            or totals.papers_to_add != len(record.papers)
            or len({paper.document_id for paper in record.papers}) != len(record.papers)
            or any(paper.file_index not in indexes for paper in record.papers)
        ):
            raise _invalid_import()
        for file in files:
            added = sum(paper.file_index == file.file_index for paper in record.papers)
            if (
                file.records_read
                != file.records_skipped
                + file.duplicates_in_import
                + file.duplicates_in_collection
                + file.papers_to_add
                or file.papers_to_add != added
                or sum(file.skipped_reasons.values()) != file.records_skipped
            ):
                raise _invalid_import()
        for name in ("records_read", "records_skipped", "duplicates_in_import"):
            if getattr(totals, name) != sum(getattr(file, name) for file in files):
                raise _invalid_import()
        if totals.duplicates_in_collection != sum(file.duplicates_in_collection for file in files):
            raise _invalid_import()
    return ordered


_BASE_NOTES = (
    "Counts come from saved reference-import records, current membership and saved human "
    "screening decisions at this exact collection revision. No model, network or retrieval "
    "is used, and nothing is saved or changed.",
    "This repository records one screening stage, mapped to 'Records screened' and 'Records "
    "excluded'. Reports sought for retrieval are the records included at screening; the "
    "full-text boxes pass through (derived) unless you supply counts, which every output "
    "labels as user-supplied.",
    "Identified: records read from each uploaded file, plus current members added without "
    "an import record (listed as their own sources). Duplicates removed: duplicates within "
    "an import and of existing members. Removed for other reasons: records the import "
    "skipped and imported papers no longer in the collection. This repository never marks "
    "records ineligible automatically.",
    "Imported include/exclude labels and screening priority order never count as decisions.",
    "Review before sharing: file names, collection names and reasons may be sensitive. "
    "Check the diagram against the PRISMA 2020 statement before publishing it.",
)
_SINGLE_NOTE = (
    "Resolved decisions only (single reviewer): a current include or exclude decision counts "
    "as screened; unsure, stale and unscreened members await a decision."
)
_TEAM_NOTE = (
    "Resolved decisions only (team screening): a current resolution first, then agreement of "
    "two or more current independent decisions. Single reviews, unsure agreements, "
    "unresolved conflicts, stale and unscreened members await a decision; individual "
    "reviewer decisions are never counted on their own."
)
_REMOVED_NOTE = (
    "Imported papers no longer in the collection count as removed before screening at this "
    "revision: a membership edit makes earlier decisions stale, and when each paper was "
    "removed is not recorded."
)
_BLIND_NOTE = (
    "Blind mode is on: screening outcomes are withheld so that no reviewer decision, conflict "
    "or resolution is revealed. Identification and removal counts are shown. Turn blind mode "
    "off through the screening protocol to complete the diagram."
)
_AWAITING_ORDER: tuple[AwaitingStatus, ...] = (
    "unscreened",
    "unsure",
    "stale",
    "single_review",
    "agreed_unsure",
    "conflict",
)
_WITHHELD = PrismaCount(count=None, basis="withheld")


def _count(
    recorded: int,
    override: int | None,
    provenance: Provenance,
    basis: Basis = "recorded",
) -> PrismaCount:
    if override is None:
        return PrismaCount(count=recorded, basis=basis, provenance=provenance)
    return PrismaCount(
        count=override, basis="user_supplied", replaced_count=recorded, provenance=provenance
    )


def _source_token(value: str) -> str:
    if _SOURCE_TYPE.fullmatch(value):
        return value
    return "unknown" if not value.strip() else "other"


def _sources(
    imports: Sequence[ReferenceImportRecord],
    direct: Sequence[str],
    source_types: Mapping[str, str],
    overrides: PrismaOverrides,
) -> tuple[PrismaSource, ...]:
    recorded: list[dict[str, object]] = []
    for record in imports:
        for file in record.files:
            recorded.append(
                {
                    "key": f"{record.import_id}:{file.file_index}",
                    "recorded_label": f"{file.file_name} ({_FORMATS[file.format]})",
                    "recorded_records": file.records_read,
                    "import_id": record.import_id,
                    "imported_at": record.created_at,
                    "file_index": file.file_index,
                    "file_name": file.file_name,
                    "format": file.format,
                    "file_sha256": file.sha256,
                    "document_ids": tuple(
                        paper.document_id
                        for paper in record.papers
                        if paper.file_index == file.file_index
                    ),
                }
            )
    groups: dict[str, list[str]] = {}
    for document_id in direct:
        groups.setdefault(_source_token(source_types[document_id]), []).append(document_id)
    for token in sorted(groups):
        recorded.append(
            {
                "key": f"direct:{token}",
                "recorded_label": (
                    f"Collection members added without an import record (source: {token})"
                ),
                "recorded_records": len(groups[token]),
                "document_ids": tuple(groups[token]),
            }
        )
    if set(overrides.sources) - {item["key"] for item in recorded}:
        raise _invalid_overrides(
            "Every key under overrides.sources must be one of this diagram's sources[].key "
            "values (imp_<id>:<file> or direct:<source>)."
        )
    sources = []
    for item in recorded:
        override = overrides.sources.get(str(item["key"]))
        label = override.label if override else None
        kind = override.kind if override else None
        records = override.records if override else None
        sources.append(
            PrismaSource.model_validate(
                {
                    **item,
                    "label": item["recorded_label"] if label is None else label,
                    "label_basis": "recorded" if label is None else "user_supplied",
                    "kind": kind or "database",
                    "kind_basis": "default" if kind is None else "user_supplied",
                    "records": item["recorded_records"] if records is None else records,
                    "records_basis": "recorded" if records is None else "user_supplied",
                }
            )
        )
    return tuple(sources)


def _reason_groups(
    outcomes: Sequence[MemberOutcome],
) -> tuple[ReasonGroup, ...]:
    """Exact reason strings in first-occurrence membership order; None: reasons differ."""
    groups: dict[str | None, list[str]] = {}
    for outcome in outcomes:
        groups.setdefault(outcome.exclusion_reason, []).append(outcome.document_id)
    return tuple(
        ReasonGroup(reason=reason, count=len(ids), basis="recorded", document_ids=tuple(ids))
        for reason, ids in groups.items()
    )


def _other_reasons(
    imports: Sequence[ReferenceImportRecord],
    removed: Sequence[ImportedOccurrence],
    screened: set[str],
) -> tuple[ReasonGroup, ...]:
    counts: dict[str, int] = {}
    sources: dict[str, list[str]] = {}
    for record in imports:
        for file in record.files:
            for reason, count in file.skipped_reasons.items():
                counts[reason] = counts.get(reason, 0) + count
                if record.import_id not in sources.setdefault(reason, []):
                    sources[reason].append(record.import_id)
    groups = [
        ReasonGroup(
            reason=f"skipped by import: {reason}",
            count=counts[reason],
            basis="recorded",
            import_ids=tuple(sources[reason]),
        )
        for reason in sorted(counts)
        if counts[reason]
    ]
    for reason, items in (
        (REMOVED, [item for item in removed if item.document_id not in screened]),
        (SCREENED_THEN_REMOVED, [item for item in removed if item.document_id in screened]),
    ):
        if items:
            groups.append(
                ReasonGroup(
                    reason=reason,
                    count=len(items),
                    basis="recorded",
                    document_ids=tuple(dict.fromkeys(item.document_id for item in items)),
                    import_ids=tuple(dict.fromkeys(item.import_id for item in items)),
                )
            )
    return tuple(groups)


@dataclass(frozen=True)
class _FullText:
    sought: int
    not_retrieved: int
    assessed: int
    excluded: int
    included: int
    studies: int


def _checks(
    identified: int, removed: int, members: int, full_text: _FullText | None
) -> tuple[tuple[ConsistencyCheck, ...], list[str]]:
    checks = [
        ConsistencyCheck(
            name="identification",
            equation="records identified - records removed before screening = current "
            "members (records screened + records awaiting a decision)",
            left=identified - removed,
            right=members,
            holds=identified - removed == members,
        )
    ]
    failures = []
    if not checks[0].holds:
        failures.append(
            f"records identified ({identified}) minus records removed before screening "
            f"({removed}) is {identified - removed}, but the collection has {members} current "
            "members (if records were removed before import, also supply each source's records)"
        )
    if full_text is None:
        return tuple(checks), failures
    counts = full_text
    studies_hold = counts.studies <= counts.included and (
        counts.studies >= 1 or counts.included == 0
    )
    checks += [
        ConsistencyCheck(
            name="retrieval",
            equation="reports sought for retrieval - reports not retrieved = reports assessed "
            "for eligibility (>= 0)",
            left=counts.sought - counts.not_retrieved,
            right=counts.assessed,
            holds=counts.assessed >= 0,
        ),
        ConsistencyCheck(
            name="eligibility",
            equation="reports assessed for eligibility - reports excluded = reports of "
            "included studies (>= 0)",
            left=counts.assessed - counts.excluded,
            right=counts.included,
            holds=counts.included >= 0,
        ),
        ConsistencyCheck(
            name="studies",
            equation="1 <= studies included <= reports of included studies (0 when none)",
            left=counts.studies,
            relation="<=",
            right=counts.included,
            holds=studies_hold,
        ),
    ]
    if counts.assessed < 0:
        failures.append(
            f"reports not retrieved ({counts.not_retrieved}) exceeds reports sought for "
            f"retrieval ({counts.sought})"
        )
    elif counts.included < 0:
        failures.append(
            f"reports excluded ({counts.excluded}) exceeds reports assessed for eligibility "
            f"({counts.assessed})"
        )
    elif not studies_hold:
        failures.append(
            f"studies included ({counts.studies}) must be between 1 and the reports of "
            f"included studies ({counts.included}), or 0 when no report is included"
        )
    return tuple(checks), failures


def _ids(outcomes: Sequence[MemberOutcome]) -> tuple[str, ...]:
    return tuple(outcome.document_id for outcome in outcomes)


def _decisions(outcomes: Sequence[MemberOutcome]) -> tuple[DecisionRef, ...]:
    return tuple(outcome.decision for outcome in outcomes if outcome.decision is not None)


def build_prisma_flow(inputs: PrismaInputs, overrides: PrismaOverrides | None = None) -> PrismaFlow:
    """Pure and deterministic: the same inputs and overrides give the same flow and digest."""
    try:
        options = PrismaOverrides.model_validate((overrides or PrismaOverrides()).model_dump())
    except ValidationError as exc:
        raise _invalid_overrides("The overrides are invalid.") from exc
    try:
        data = PrismaInputs.model_validate(inputs.model_dump())
        return _build(data, options)
    except ValidationError as exc:
        # Saved values the input schemas allow but a flow model cannot represent fail closed.
        raise CollectionError(
            "invalid_prisma_inputs", "The PRISMA inputs are inconsistent; nothing was drawn.", 409
        ) from exc


def _build(data: PrismaInputs, options: PrismaOverrides) -> PrismaFlow:
    collection = data.collection
    members = collection.document_ids
    imports = _checked_imports(data.imports, collection.revision)
    latest: dict[str, str] = {}
    for record in imports:
        for paper in record.papers:
            latest[paper.document_id] = record.import_id
    current = set(members)
    removed = tuple(
        ImportedOccurrence(import_id=record.import_id, document_id=paper.document_id)
        for record in imports
        for paper in record.papers
        if paper.document_id not in current or latest[paper.document_id] != record.import_id
    )
    direct = tuple(document_id for document_id in members if document_id not in latest)
    sources = _sources(imports, direct, data.member_source_types, options)
    import_ids = tuple(record.import_id for record in imports)
    recorded_identified = sum(source.recorded_records for source in sources)
    identified_n = sum(source.records for source in sources)
    user_records = any(source.records_basis == "user_supplied" for source in sources)
    within = sum(file.duplicates_in_import for record in imports for file in record.files)
    existing = sum(file.duplicates_in_collection for record in imports for file in record.files)
    screened_before = set(data.screened_before_removal)
    other_reasons = _other_reasons(imports, removed, screened_before)
    recorded_other = sum(group.count for group in other_reasons)

    def chosen(recorded: int, override: int | None) -> int:
        return recorded if override is None else override

    removed_n = (
        chosen(within + existing, options.duplicates_removed)
        + chosen(0, options.automation_excluded)
        + chosen(recorded_other, options.other_removed)
    )
    screening = data.screening
    full_text: _FullText | None = None
    if screening.withheld and options.full_text():
        raise CollectionError(
            "screening_blind_mode_on",
            "Blind mode is on, so screening outcomes are withheld and full-text counts cannot "
            "be checked against them. Turn blind mode off through the screening protocol, or "
            "omit reports_not_retrieved, reports_excluded and studies_included. Nothing was "
            "drawn.",
            409,
        )
    included = [item for item in screening.outcomes if item.status == "include"]
    excluded = [item for item in screening.outcomes if item.status == "exclude"]
    waiting = [item for item in screening.outcomes if item.status == "awaiting"]
    resolved = [item for item in screening.outcomes if item.status != "awaiting"]
    if not screening.withheld:
        not_retrieved = chosen(0, options.reports_not_retrieved)
        reports_excluded = sum(item.count for item in options.reports_excluded or ())
        assessed = len(included) - not_retrieved
        reports_included = assessed - reports_excluded
        full_text = _FullText(
            sought=len(included),
            not_retrieved=not_retrieved,
            assessed=assessed,
            excluded=reports_excluded,
            included=reports_included,
            studies=chosen(reports_included, options.studies_included),
        )
    checks, failures = _checks(identified_n, removed_n, len(members), full_text)
    if failures:
        raise CollectionError(
            "prisma_overrides_inconsistent",
            "These PRISMA counts are inconsistent, so nothing was drawn: "
            + "; ".join(failures)
            + ". Recorded counts cannot be overridden; change your overrides so that every "
            "equation holds.",
            422,
        )
    counts: dict[str, object] = {
        "identified": PrismaCount(
            count=identified_n,
            basis="user_supplied" if user_records else "recorded",
            replaced_count=recorded_identified if user_records else None,
            provenance=Provenance(import_ids=import_ids, document_ids=direct),
        ),
        "duplicates_removed": _count(
            within + existing,
            options.duplicates_removed,
            Provenance(
                import_ids=tuple(
                    record.import_id
                    for record in imports
                    if record.totals.duplicates_in_import or record.totals.duplicates_in_collection
                )
            ),
        ),
        "automation_excluded": _count(0, options.automation_excluded, Provenance()),
        "other_removed": _count(
            recorded_other,
            options.other_removed,
            Provenance(
                import_ids=tuple(
                    dict.fromkeys(item for group in other_reasons for item in group.import_ids)
                ),
                document_ids=tuple(dict.fromkeys(item.document_id for item in removed)),
            ),
        ),
    }
    if full_text is None:
        counts |= dict.fromkeys(
            (
                "records_screened",
                "records_excluded",
                "records_awaiting",
                "reports_sought",
                "reports_not_retrieved",
                "reports_assessed",
                "reports_excluded",
                "studies_included",
                "reports_included",
            ),
            _WITHHELD,
        )
    else:
        retrieved = full_text.not_retrieved == 0
        assessed_ids = Provenance(document_ids=_ids(included) if retrieved else ())
        passed = Provenance(
            document_ids=_ids(included) if retrieved and full_text.excluded == 0 else ()
        )
        counts |= {
            "records_screened": PrismaCount(
                count=len(resolved),
                basis="recorded",
                provenance=Provenance(document_ids=_ids(resolved), decisions=_decisions(resolved)),
            ),
            "records_excluded": PrismaCount(
                count=len(excluded),
                basis="recorded",
                provenance=Provenance(document_ids=_ids(excluded), decisions=_decisions(excluded)),
            ),
            "records_awaiting": PrismaCount(
                count=len(waiting),
                basis="recorded",
                provenance=Provenance(document_ids=_ids(waiting)),
            ),
            "reports_sought": PrismaCount(
                count=full_text.sought,
                basis="derived",
                provenance=Provenance(document_ids=_ids(included)),
            ),
            "reports_not_retrieved": _count(
                0, options.reports_not_retrieved, Provenance(), "derived"
            ),
            "reports_assessed": PrismaCount(
                count=full_text.assessed, basis="derived", provenance=assessed_ids
            ),
            "reports_excluded": _count(
                0,
                None if options.reports_excluded is None else full_text.excluded,
                Provenance(),
                "derived",
            ),
            "reports_included": PrismaCount(
                count=full_text.included, basis="derived", provenance=passed
            ),
            "studies_included": _count(
                full_text.included, options.studies_included, passed, "derived"
            ),
        }
    notes = [*_BASE_NOTES, _SINGLE_NOTE if screening.mode == "single_reviewer" else _TEAM_NOTE]
    if screening.withheld:
        notes.append(_BLIND_NOTE)
    elif waiting:
        notes.append(
            f"Screening is incomplete: {len(waiting)} of {len(members)} current members await "
            "a decision. PRISMA diagrams are normally reported once screening is complete."
        )
    if removed:
        notes.append(_REMOVED_NOTE)
        later = sum(item.document_id in screened_before for item in removed)
        if later:
            notes.append(
                f"{later} imported record{' was' if later == 1 else 's were'} screened at an "
                "earlier revision and then removed from the collection; "
                f"{'its' if later == 1 else 'their'} decisions stay in screening history and are "
                "not counted as screened."
            )
    values: dict[str, object] = {
        "collection_id": collection.collection_id,
        "collection_name": collection.name,
        "collection_revision": collection.revision,
        "screening_mode": screening.mode,
        "blind_mode": screening.blind,
        "screening_withheld": screening.withheld,
        "complete": full_text is not None and not waiting,
        "current_members": len(members),
        "import_ids": import_ids,
        "sources": sources,
        "databases": sum(item.records for item in sources if item.kind == "database"),
        "registers": sum(item.records for item in sources if item.kind == "register"),
        "duplicates_within_import": within,
        "duplicates_of_existing_members": existing,
        "other_removed_reasons": other_reasons,
        "removed_after_import": removed,
        "records_excluded_reasons": _reason_groups(excluded),
        "awaiting_breakdown": {
            status: count
            for status in _AWAITING_ORDER
            if (count := sum(item.awaiting == status for item in waiting))
        },
        "reports_excluded_reasons": tuple(
            ReasonGroup(reason=item.reason, count=item.count, basis="user_supplied")
            for item in options.reports_excluded or ()
        ),
        "checks": checks,
        "overrides": options,
        "notes": tuple(notes),
        **counts,
    }
    draft = PrismaFlow.model_construct(None, **values, flow_sha256="0" * 64)
    return PrismaFlow.model_validate(
        {**values, "flow_sha256": flow_digest(draft.model_dump(mode="json"))}
    )


_DECIDED = (
    "SELECT DISTINCT document_id FROM paper_screening_decisions",
    "SELECT DISTINCT document_id FROM paper_screening_reviewer_decisions",
    "SELECT DISTINCT document_id FROM paper_screening_resolutions",
)
_DECIDED_WHERE = (
    " WHERE collection_id = :collection_id"
    " AND document_id IN (SELECT value FROM json_each(:document_ids))"
)


def _decided(
    connection: sqlite3.Connection, collection_id: str, document_ids: Sequence[str], *, team: bool
) -> tuple[str, ...]:
    """Former members with any saved decision; reviewer tables only once unblinded."""
    if not document_ids:
        return ()
    parameters = {"collection_id": collection_id, "document_ids": json.dumps(list(document_ids))}
    found: set[str] = set()
    for select in _DECIDED if team else _DECIDED[:1]:
        found.update(row[0] for row in connection.execute(select + _DECIDED_WHERE, parameters))
    return tuple(document_id for document_id in document_ids if document_id in found)


_DUAL_TABLES = frozenset(
    {
        "paper_screening_reviewer_decisions",
        "paper_screening_resolutions",
        "paper_screening_protocols",
    }
)
# length() and substr() stop at an embedded NUL and BLOBs are not text, so both are refused
# before any body is fetched; otherwise the measured sizes would not bound what is read.
_IMPORTS_SIZE = """
SELECT COUNT(*) AS records,
       COALESCE(SUM(typeof(record) != 'text' OR instr(record, char(0)) > 0), 0) AS unreadable,
       COALESCE(SUM(CASE WHEN typeof(record) = 'text' THEN length(record) ELSE 0 END), 0)
           AS characters,
       COALESCE(MAX(CASE WHEN typeof(record) = 'text' THEN length(record) ELSE 0 END), 0)
           AS largest
FROM reference_imports WHERE collection_id = :collection_id
"""
_IMPORTS_SELECT = """
SELECT import_id,
       CASE WHEN typeof(record) = 'text' THEN substr(record, 1, :record_limit + 1) END AS record,
       typeof(record) != 'text' OR length(record) > :record_limit
           OR instr(record, char(0)) > 0 AS invalid
FROM reference_imports WHERE collection_id = :collection_id
ORDER BY collection_revision, created_at, import_id LIMIT :row_limit
"""
# The source_type value only: no member's metadata is decoded or truncated in Python.
_SOURCE_TYPE_SELECT = """
SELECT document_id,
       CASE WHEN typeof(metadata) = 'text' AND json_valid(metadata)
                 AND json_type(metadata, '$.source_type') = 'text'
            THEN substr(json_extract(metadata, '$.source_type'), 1, 200) ELSE '' END
           AS source_type
FROM documents WHERE document_id IN (SELECT value FROM json_each(:document_ids))
"""
# A real import record is a few KiB: 100 papers and 5 files at most.
_MAX_IMPORT_RECORD_CHARACTERS = 1_048_576
_MAX_IMPORT_HISTORY_CHARACTERS = 16_777_216


def _imports(
    connection: sqlite3.Connection, collection_id: str
) -> tuple[ReferenceImportRecord, ...]:
    size = connection.execute(_IMPORTS_SIZE, {"collection_id": collection_id}).fetchone()
    if size["unreadable"] and size["records"] <= MAX_IMPORT_RECORDS:
        raise _invalid_import()
    if (
        size["records"] > MAX_IMPORT_RECORDS
        or size["largest"] > _MAX_IMPORT_RECORD_CHARACTERS
        or size["characters"] > _MAX_IMPORT_HISTORY_CHARACTERS
    ):
        raise CollectionError(
            "prisma_import_history_too_large",
            f"Saved import records exceed the bounds for one diagram ({MAX_IMPORT_RECORDS} "
            f"records, {_MAX_IMPORT_RECORD_CHARACTERS} characters each, "
            f"{_MAX_IMPORT_HISTORY_CHARACTERS} in total); no partial diagram was drawn.",
            413,
        )
    rows = connection.execute(
        _IMPORTS_SELECT,
        {
            "collection_id": collection_id,
            "record_limit": _MAX_IMPORT_RECORD_CHARACTERS,
            "row_limit": MAX_IMPORT_RECORDS,
        },
    ).fetchall()
    records = []
    for row in rows:
        try:
            if row["invalid"]:
                raise ValueError("Unreadable import record.")
            record = ReferenceImportRecord.model_validate_json(row["record"])
        except (ValidationError, ValueError, TypeError) as exc:
            raise _invalid_import() from exc
        if record.import_id != row["import_id"] or record.collection_id != collection_id:
            raise _invalid_import()
        records.append(record)
    return tuple(records)


def _source_types(connection: sqlite3.Connection, collection: PaperCollection) -> dict[str, str]:
    """Each member's corpus ``source_type`` string; invalid or missing metadata is no label."""
    types = dict.fromkeys(collection.document_ids, "")
    for row in connection.execute(
        _SOURCE_TYPE_SELECT, {"document_ids": json.dumps(collection.document_ids)}
    ):
        if row["document_id"] in types and isinstance(row["source_type"], str):
            types[row["document_id"]] = row["source_type"]
    return types


def _single_reviewer(
    screening: SQLitePaperScreening, connection: sqlite3.Connection, collection: PaperCollection
) -> ScreeningOutcomes:
    reviews = screening._reviews(connection, collection)
    outcomes = []
    for document_id in collection.document_ids:
        review = reviews.get(document_id)
        awaiting: AwaitingStatus | None = None
        if review is None:
            awaiting = "unscreened"
        elif review.collection_revision != collection.revision:
            awaiting = "stale"
        elif review.decision == "unsure":
            awaiting = "unsure"
        if review is None or awaiting is not None:
            outcomes.append(
                MemberOutcome(document_id=document_id, status="awaiting", awaiting=awaiting)
            )
            continue
        decision: OutcomeStatus = "include" if review.decision == "include" else "exclude"
        outcomes.append(
            MemberOutcome(
                document_id=document_id,
                status=decision,
                exclusion_reason=review.reason if decision == "exclude" else None,
                decision=DecisionRef(
                    document_id=document_id,
                    basis="single_reviewer_decision",
                    reviewers=(DEFAULT_REVIEWER,),
                    revisions=(review.revision,),
                ),
            )
        )
    return ScreeningOutcomes(
        mode="single_reviewer", blind=False, withheld=False, outcomes=tuple(outcomes)
    )


def _team(
    screening: SQLitePaperScreening, connection: sqlite3.Connection, collection: PaperCollection
) -> ScreeningOutcomes:
    """Final team outcomes only; nothing is read into the flow while blind mode is on."""
    snapshot = _read(screening, connection, collection)
    if snapshot.protocol.blind:
        return ScreeningOutcomes(mode="team", blind=True, withheld=True, outcomes=())
    outcomes = []
    for document_id in collection.document_ids:
        final = snapshot.final(document_id)
        if final.decision in ("include", "exclude") and final.status in ("agreed", "resolved"):
            if final.resolution is not None and final.status == "resolved":
                reference = DecisionRef(
                    document_id=document_id,
                    basis="team_resolution",
                    reviewers=(final.resolution.resolver,),
                    revisions=(final.resolution.revision,),
                )
            else:
                current = [entry for entry in snapshot.decisions(document_id) if entry.current]
                reference = DecisionRef(
                    document_id=document_id,
                    basis="team_agreement",
                    reviewers=tuple(entry.reviewer for entry in current),
                    revisions=tuple(entry.revision for entry in current),
                )
            outcomes.append(
                MemberOutcome(
                    document_id=document_id,
                    status="include" if final.decision == "include" else "exclude",
                    exclusion_reason=final.exclusion_reason,
                    decision=reference,
                )
            )
            continue
        awaiting: AwaitingStatus = (
            "agreed_unsure"
            if final.status == "agreed"
            else "conflict"
            if final.status == "conflict"
            else "single_review"
            if final.status == "single_review"
            else "stale"
            if final.status == "stale"
            else "unscreened"
        )
        outcomes.append(
            MemberOutcome(document_id=document_id, status="awaiting", awaiting=awaiting)
        )
    return ScreeningOutcomes(mode="team", blind=False, withheld=False, outcomes=tuple(outcomes))


def _has_team(connection: sqlite3.Connection, collection_id: str) -> bool:
    """Whether named reviewers exist, so that team outcomes replace the single reviewer's."""
    tables = {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    return tables >= _DUAL_TABLES and bool(
        connection.execute(
            """SELECT EXISTS (SELECT 1 FROM paper_screening_reviewer_decisions
                              WHERE collection_id = ?)
                   OR EXISTS (SELECT 1 FROM paper_screening_resolutions
                              WHERE collection_id = ?)""",
            (collection_id, collection_id),
        ).fetchone()[0]
    )


def read_prisma_inputs(
    screening: SQLitePaperScreening, collection_id: str, *, collection_revision: int
) -> PrismaInputs:
    """Membership, imports, metadata and decisions from one read transaction."""
    with screening.collections.resolved_collection(
        collection_id, expected_revision=collection_revision
    ) as (connection, collection):
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        imports = (
            _imports(connection, collection.collection_id) if "reference_imports" in tables else ()
        )
        team = _has_team(connection, collection.collection_id)
        try:
            outcomes = (
                _team(screening, connection, collection)
                if team
                else _single_reviewer(screening, connection, collection)
            )
            imported = {paper.document_id for record in imports for paper in record.papers}
            return PrismaInputs(
                collection=collection,
                imports=imports,
                member_source_types=_source_types(connection, collection),
                screening=outcomes,
                screened_before_removal=_decided(
                    connection,
                    collection.collection_id,
                    sorted(imported - set(collection.document_ids)),
                    team=team and not outcomes.blind,
                ),
            )
        except ValidationError as exc:
            raise CollectionError(
                "invalid_prisma_inputs",
                "Saved screening data could not be read consistently; nothing was drawn.",
                409,
            ) from exc


OVERRIDES_HELP = (
    "overrides must be one JSON object using only: sources (keyed by sources[].key, each "
    "with label, kind database|register and/or records), duplicates_removed, "
    "automation_excluded, other_removed, reports_not_retrieved, reports_excluded (a list of "
    "{reason, count}) and studies_included. Counts are whole numbers from 0 to 100000000; "
    "labels and reasons are one line of 1-200 characters; duplicate keys or reasons fail."
)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate JSON object keys.")
    return dict(pairs)


def _no_constant(value: str) -> object:
    raise ValueError("NaN and Infinity are not counts.")


def parse_overrides(text: str) -> PrismaOverrides:
    """Strict JSON: duplicate keys, non-finite numbers and unknown fields fail with 422."""
    try:
        value = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_no_constant)
        return PrismaOverrides.model_validate(value)
    except (ValueError, TypeError, RecursionError) as exc:
        raise _invalid_overrides(OVERRIDES_HELP) from exc

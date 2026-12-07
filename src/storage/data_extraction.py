"""Structured data extraction for screened papers: versioned forms and quote-verified values.

Every reported value cites at least one verbatim quote that must equal the paper's stored
text at the given Unicode code-point offsets, checked on every write against the exact
SHA-256 the record pins. Nothing is normalized, trimmed, fuzzy-matched or relocated.
Model suggestions are kept apart from human values until a named extractor accepts them,
and double extraction stays blind until every started record for a paper is complete.
Four additive tables are created at startup; existing screening or corpus data is never
moved, copied or rewritten.
"""

import csv
import io
import json
import math
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from agent.evidence import SHA256, text_digest
from storage.csv_export import csv_cell
from storage.document_catalog import MAX_TITLE_CHARACTERS, Identity
from storage.dual_screening import (
    DEFAULT_REVIEWER,
    MAX_NAMED_REVIEWERS,
    FinalStatus,
    NamedReviewer,
    _labels,
    _read,
    _Snapshot,
)
from storage.paper_collections import (
    MAX_REVISION,
    CollectionError,
    CollectionId,
    CollectionName,
    PaperCollection,
    Revision,
)
from storage.paper_screening import Reason, ScreeningDownload, SQLitePaperScreening
from storage.source_context import ContextDocumentIdentity

MAX_FORM_FIELDS = 40
MAX_FIELD_KEY_CHARACTERS = 40
MAX_LABEL_CHARACTERS = 120
MAX_INSTRUCTIONS_CHARACTERS = 1000
MAX_UNIT_CHARACTERS = 32
MAX_ENUM_OPTIONS = 30
MAX_OPTION_CHARACTERS = 80
MAX_TEXT_VALUE_CHARACTERS = 2000
MAX_QUOTES_PER_VALUE = 5
MAX_QUOTE_CHARACTERS = 1000
MAX_PAPER_TEXT_CHARACTERS = 1_000_000
MAX_INTEGER_MAGNITUDE = 2**53
MAX_EXTRACTORS_PER_PAPER = MAX_NAMED_REVIEWERS
MAX_RECORD_CHARACTERS = 262_144
MAX_LOADED_RECORD_CHARACTERS = 16_777_216
MAX_EXPORT_BYTES = 4_194_304
DEFAULT_EVENT_PAGE_SIZE = 50
MAX_EVENT_PAGE_SIZE = 200
FieldType = Literal["text", "number", "integer", "boolean", "enum", "date"]
RecordStatus = Literal["draft", "complete"]
ValueStatus = Literal["reported", "not_reported"]
ValueOrigin = Literal["human", "llm_suggestion"]
ExtractionScope = Literal["included", "all"]
ExtractionExportFormat = Literal["json", "csv"]
PaperExtractionStatus = Literal[
    "not_started",
    "draft",
    "awaiting_extractors",
    "single_complete",
    "agreed",
    "conflict",
    "resolved",
    "form_version_mismatch",
    "source_mismatch",
]
ConsensusStatus = Literal["none", "current", "outdated"]
ExtractionEventType = Literal[
    "form_version_created",
    "record_created",
    "record_updated",
    "suggestions_generated",
    "suggestions_reviewed",
    "consensus_resolved",
]
DropReason = Literal[
    "unknown_field",
    "invalid_value",
    "quote_not_found",
    "quote_ambiguous",
    "no_verified_quote",
    "already_confirmed",
    "context_truncated",
]
_STATUSES: tuple[PaperExtractionStatus, ...] = (
    "not_started",
    "draft",
    "awaiting_extractors",
    "single_complete",
    "agreed",
    "conflict",
    "resolved",
    "form_version_mismatch",
    "source_mismatch",
)
_VALUE_SOURCES: dict[str, Literal["consensus", "agreement", "single_extraction"]] = {
    "resolved": "consensus",
    "agreed": "agreement",
    "single_complete": "single_extraction",
}
_HIDDEN_COMPARISONS = frozenset(
    {
        "extraction_comparison_hidden",
        "extraction_form_versions_differ",
        "extraction_sources_differ",
    }
)
_DATE = re.compile(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?")
_IDENTITY = TypeAdapter(ContextDocumentIdentity)
_NAMED = TypeAdapter(NamedReviewer)


def _unicode(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Text must contain valid Unicode.") from exc
    if "\x00" in value:
        raise ValueError("Text cannot contain NUL.")
    return value


def _single_line(value: str) -> str:
    _unicode(value)
    if not value.strip() or value != value.strip():
        raise ValueError("Use nonblank text without surrounding whitespace.")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError("Use a single line without control characters.")
    return value


FieldKey = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        max_length=MAX_FIELD_KEY_CHARACTERS,
        pattern=r"^[a-z](?:_?[a-z0-9])*$",
    ),
]
Label = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_LABEL_CHARACTERS),
    AfterValidator(_single_line),
]
Instructions = Annotated[
    str,
    StringConstraints(strict=True, max_length=MAX_INSTRUCTIONS_CHARACTERS),
    AfterValidator(_unicode),
]
Unit = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_UNIT_CHARACTERS),
    AfterValidator(_single_line),
]
Option = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_OPTION_CHARACTERS),
    AfterValidator(_single_line),
]
QuoteText = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_QUOTE_CHARACTERS),
    AfterValidator(_unicode),
]
FormVersion = Annotated[int, Field(strict=True, ge=1, le=MAX_REVISION)]
ExpectedRevision = Annotated[int, Field(strict=True, ge=0, le=MAX_REVISION)]
Offset = Annotated[int, Field(strict=True, ge=0, le=MAX_PAPER_TEXT_CHARACTERS)]
ScalarValue = StrictBool | StrictInt | StrictFloat | StrictStr | None


class ExtractionField(BaseModel):
    """One question every extractor answers per paper; keys become export columns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: FieldKey
    label: Label
    type: FieldType
    required: bool = Field(default=False, strict=True)
    instructions: Instructions = ""
    unit: Unit | None = None
    options: tuple[Option, ...] = Field(default=(), max_length=MAX_ENUM_OPTIONS)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.type == "enum":
            if len(self.options) < 2 or len(set(self.options)) != len(self.options):
                raise ValueError("Enum fields need 2-30 distinct options.")
        elif self.options:
            raise ValueError("Only enum fields have options.")
        if self.unit is not None and self.type not in ("number", "integer"):
            raise ValueError("Only number and integer fields have a unit.")
        return self


class ExtractionFormSubmission(BaseModel):
    """A complete form definition; zero is the first version, never an overwrite."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Label
    fields: tuple[ExtractionField, ...] = Field(min_length=1, max_length=MAX_FORM_FIELDS)
    required_extractors: int = Field(default=1, strict=True, ge=1, le=MAX_NAMED_REVIEWERS)
    expected_version: ExpectedRevision
    changed_by: NamedReviewer

    @model_validator(mode="after")
    def unique_keys(self) -> Self:
        keys = [field.key for field in self.fields]
        if len(set(keys)) != len(keys):
            raise ValueError("Field keys must be unique.")
        return self


class ExtractionForm(BaseModel):
    """One immutable form version; editing appends the next version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    version: FormVersion
    name: Label
    fields: tuple[ExtractionField, ...] = Field(min_length=1, max_length=MAX_FORM_FIELDS)
    required_extractors: int = Field(default=1, strict=True, ge=1, le=MAX_NAMED_REVIEWERS)
    created_by: NamedReviewer
    created_at: AwareDatetime

    def field(self, key: str) -> ExtractionField | None:
        return next((field for field in self.fields if field.key == key), None)


class SourceQuote(BaseModel):
    """A half-open span of Unicode code points and the exact text it selects."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: Offset
    end: Offset
    quote: QuoteText

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError("A half-open span must have start < end.")
        return self


class ValueSubmission(BaseModel):
    """A reported value cites quotes; 'not reported' is explicit and has no value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ValueStatus
    value: ScalarValue = None
    quotes: tuple[SourceQuote, ...] = Field(default=(), max_length=MAX_QUOTES_PER_VALUE)

    @model_validator(mode="after")
    def evidence(self) -> Self:
        if self.status == "reported" and (self.value is None or not self.quotes):
            raise ValueError("A reported value needs a value and at least one quote.")
        if self.status == "not_reported" and self.value is not None:
            raise ValueError("A 'not reported' answer has no value.")
        if len({(quote.start, quote.end) for quote in self.quotes}) != len(self.quotes):
            raise ValueError("Quotes must not repeat a span.")
        return self


class ExtractedValue(ValueSubmission):
    """A confirmed value: typed by a human, or a model suggestion a human accepted."""

    origin: ValueOrigin = "human"
    accepted_by: NamedReviewer | None = None

    @model_validator(mode="after")
    def provenance(self) -> Self:
        if (self.origin == "llm_suggestion") != (self.accepted_by is not None):
            raise ValueError("Only accepted model suggestions name who accepted them.")
        return self


class SuggestedValue(ValueSubmission):
    """A pending model suggestion with verified quotes; never counted as extracted data."""

    provider: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=64)]
    model_name: Annotated[str, StringConstraints(strict=True, max_length=128)] | None = None


class RecordSubmission(BaseModel):
    """Replace one extractor's confirmed values; pending suggestions you set are discarded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractor: NamedReviewer
    form_version: FormVersion
    expected_revision: ExpectedRevision
    source_text_sha256: Annotated[SHA256, Field(strict=True)]
    status: RecordStatus
    values: dict[FieldKey, ValueSubmission] = Field(
        default_factory=dict, max_length=MAX_FORM_FIELDS
    )


class ExtractionRecord(BaseModel):
    """One extractor's current answers for one paper, pinned to the exact text quoted."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    document_id: Identity
    extractor: NamedReviewer
    revision: Revision
    form_version: FormVersion
    source_text_sha256: SHA256
    status: RecordStatus
    values: dict[FieldKey, ExtractedValue] = Field(max_length=MAX_FORM_FIELDS)
    suggestions: dict[FieldKey, SuggestedValue] = Field(max_length=MAX_FORM_FIELDS)
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def never_complete_with_pending(self) -> Self:
        if self.status == "complete" and self.suggestions:
            raise ValueError("A record with pending suggestions stays a draft.")
        if set(self.values) & set(self.suggestions):
            raise ValueError("A field is either confirmed or pending, never both.")
        return self


class ExtractionRecordView(BaseModel):
    """A saved record and whether the paper's current stored text still has its digest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record: ExtractionRecord
    source_current: bool


class ExtractionSource(BaseModel):
    """The exact stored text quotes are checked against, with its SHA-256 and length."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_id: CollectionId
    document_id: Identity
    title: str = Field(max_length=MAX_TITLE_CHARACTERS)
    title_truncated: bool
    text_sha256: SHA256
    characters: int = Field(ge=0, le=MAX_PAPER_TEXT_CHARACTERS)
    text: str = Field(max_length=MAX_PAPER_TEXT_CHARACTERS)


class SuggestionReview(BaseModel):
    """Accept or reject named pending suggestions; accepted values keep their quotes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractor: NamedReviewer
    expected_revision: Revision
    accept: tuple[FieldKey, ...] = Field(default=(), max_length=MAX_FORM_FIELDS)
    reject: tuple[FieldKey, ...] = Field(default=(), max_length=MAX_FORM_FIELDS)

    @model_validator(mode="after")
    def distinct(self) -> Self:
        chosen = [*self.accept, *self.reject]
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError("Name each pending field once, in accept or reject.")
        return self


class DroppedSuggestion(BaseModel):
    """A model answer or quote that failed verification and was not stored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_key: str = Field(max_length=MAX_FIELD_KEY_CHARACTERS + 1)
    reason: DropReason
    quote: str | None = Field(default=None, max_length=201)


class SuggestionReport(BaseModel):
    """What was stored as pending suggestions and everything that was dropped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record: ExtractionRecordView
    provider: str = Field(max_length=64)
    model_name: str | None = Field(default=None, max_length=128)
    suggested_fields: tuple[FieldKey, ...] = Field(max_length=MAX_FORM_FIELDS)
    dropped: tuple[DroppedSuggestion, ...] = Field(
        max_length=MAX_FORM_FIELDS * (MAX_QUOTES_PER_VALUE + 1)
    )
    context_characters: int = Field(ge=0, le=MAX_PAPER_TEXT_CHARACTERS)
    context_truncated: bool


class BasisEntry(BaseModel):
    """The exact complete record revision a comparison or consensus is about."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractor: NamedReviewer
    revision: Revision


class ConsensusChoice(BaseModel):
    """Adopt one extractor's value for a disagreeing field, or give a new quoted value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    adopt: NamedReviewer | None = None
    value: ValueSubmission | None = None

    @model_validator(mode="after")
    def exactly_one(self) -> Self:
        if (self.adopt is None) == (self.value is None):
            raise ValueError("Choose exactly one of adopt or value.")
        return self


class ConsensusSubmission(BaseModel):
    """Echo the compared basis; every disagreeing field needs exactly one choice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resolver: NamedReviewer
    expected_revision: ExpectedRevision
    basis: tuple[BasisEntry, ...] = Field(min_length=2, max_length=MAX_EXTRACTORS_PER_PAPER)
    choices: dict[FieldKey, ConsensusChoice] = Field(min_length=1, max_length=MAX_FORM_FIELDS)
    rationale: Reason


class ConsensusResolution(BaseModel):
    """Final values for one paper: agreed answers plus the resolver's choices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    document_id: Identity
    revision: Revision
    resolver: NamedReviewer
    form_version: FormVersion
    source_text_sha256: SHA256
    basis: tuple[BasisEntry, ...] = Field(min_length=2, max_length=MAX_EXTRACTORS_PER_PAPER)
    values: dict[FieldKey, ExtractedValue] = Field(max_length=MAX_FORM_FIELDS)
    resolved_fields: tuple[FieldKey, ...] = Field(min_length=1, max_length=MAX_FORM_FIELDS)
    rationale: Reason
    resolved_at: AwareDatetime


class FieldComparison(BaseModel):
    """Every complete extractor's answer for one field; quotes never decide agreement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_key: FieldKey
    label: Label
    agreement: Literal["agree", "disagree"]
    values: dict[NamedReviewer, ExtractedValue | None]


class ExtractionComparison(BaseModel):
    """Field-by-field agreement once every started record for the paper is complete."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    document_id: Identity
    form_version: FormVersion
    source_text_sha256: SHA256
    source_current: bool
    basis: tuple[BasisEntry, ...] = Field(min_length=2, max_length=MAX_EXTRACTORS_PER_PAPER)
    fields: tuple[FieldComparison, ...] = Field(max_length=MAX_FORM_FIELDS)
    agreements: int = Field(ge=0, le=MAX_FORM_FIELDS)
    disagreements: int = Field(ge=0, le=MAX_FORM_FIELDS)
    consensus_status: ConsensusStatus
    consensus: ConsensusResolution | None


class ExtractorProgress(BaseModel):
    """Progress without values, so a blind overview reveals nobody's answers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractor: NamedReviewer
    status: RecordStatus
    revision: Revision
    form_version: FormVersion
    confirmed_values: int = Field(ge=0, le=MAX_FORM_FIELDS)
    pending_suggestions: int = Field(ge=0, le=MAX_FORM_FIELDS)
    source_current: bool


class PaperExtraction(BaseModel):
    """One member's screening inclusion and double-extraction status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: Identity
    title: str = Field(max_length=MAX_TITLE_CHARACTERS)
    title_truncated: bool
    included: bool | None
    screening_status: FinalStatus | None
    extraction_status: PaperExtractionStatus
    consensus_status: ConsensusStatus
    extractors: tuple[ExtractorProgress, ...] = Field(max_length=MAX_EXTRACTORS_PER_PAPER)


class ExtractionPaperView(BaseModel):
    """What the paper page shows, read in one snapshot; comparisons only once unblinded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    paper: PaperExtraction
    extractor: NamedReviewer | None
    record: ExtractionRecordView | None
    comparison: ExtractionComparison | None
    comparison_notice: str | None


class ExtractionOverview(BaseModel):
    """Every current member in one read snapshot; values stay behind comparisons."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    collection_name: CollectionName
    collection_revision: Revision
    form: ExtractionForm | None
    inclusion_visible: bool
    counts: dict[PaperExtractionStatus, int]
    papers: tuple[PaperExtraction, ...]


class EvidenceRow(BaseModel):
    """One paper's final values: a current consensus, an agreement or a single extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: Identity
    title: str = Field(max_length=MAX_TITLE_CHARACTERS)
    title_truncated: bool
    included: bool
    screening_status: FinalStatus
    extraction_status: PaperExtractionStatus | Literal["other_form_version"]
    value_source: Literal["consensus", "agreement", "single_extraction"] | None
    extractors: tuple[NamedReviewer, ...] = Field(max_length=MAX_EXTRACTORS_PER_PAPER)
    consensus_by: NamedReviewer | None
    source_current: bool | None
    source_text_sha256: SHA256 | None
    values: dict[FieldKey, ExtractedValue] = Field(max_length=MAX_FORM_FIELDS)


class EvidenceTable(BaseModel):
    """A revision-bound evidence table: one row per included paper, or every member."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    collection_name: CollectionName
    collection_revision: Revision
    scope: ExtractionScope
    form: ExtractionForm
    rows: tuple[EvidenceRow, ...]


class ExtractionEvent(BaseModel):
    """An append-only audit entry: who changed what, never values or quotes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sequence: int = Field(ge=1)
    collection_id: CollectionId
    event_type: ExtractionEventType
    document_id: Identity | None
    actor: NamedReviewer
    detail: dict[str, int | str | bool | list[str] | None]
    created_at: AwareDatetime


class ExtractionEventPage(BaseModel):
    """Newest-first events with an exclusive sequence cursor for older ones."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_id: CollectionId
    events: tuple[ExtractionEvent, ...] = Field(max_length=MAX_EVENT_PAGE_SIZE)
    next_cursor: int | None


def _error(code: str, message: str, status: int = 409) -> CollectionError:
    return CollectionError(code, message, status)


def _invalid_record() -> CollectionError:
    return _error(
        "invalid_extraction_record",
        "Saved extraction data is invalid, inconsistent or no longer matches its pinned "
        "source text; nothing was repaired.",
    )


def _not_member() -> CollectionError:
    return _error(
        "extraction_document_not_member", "The document is not a current collection member.", 422
    )


def _no_form() -> CollectionError:
    return _error(
        "extraction_form_not_found",
        "This collection has no extraction form (version) yet; save one first.",
        404,
    )


def _invalid_value(key: str, message: str) -> CollectionError:
    return _error("invalid_extraction_value", f"Field '{key}': {message}", 422)


def _typed_value(field: ExtractionField, value: ScalarValue) -> None:
    """Reject values that do not fit the field type; bools are never numbers."""
    if field.type == "text":
        if not isinstance(value, str) or len(value) > MAX_TEXT_VALUE_CHARACTERS:
            raise _invalid_value(field.key, "expected text of 1-2000 characters.")
        try:
            if not _unicode(value).strip():
                raise ValueError
        except ValueError as exc:
            raise _invalid_value(field.key, "expected nonblank Unicode text.") from exc
    elif field.type == "number":
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or abs(value) > 1e300
            or not math.isfinite(value)
        ):
            raise _invalid_value(field.key, "expected a finite JSON number.")
    elif field.type == "integer":
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or abs(value) > MAX_INTEGER_MAGNITUDE
        ):
            raise _invalid_value(field.key, "expected a JSON integer within +/-2^53.")
    elif field.type == "boolean":
        if not isinstance(value, bool):
            raise _invalid_value(field.key, "expected true or false.")
    elif field.type == "enum":
        if not isinstance(value, str) or value not in field.options:
            raise _invalid_value(field.key, "expected exactly one of the form's options.")
    elif not isinstance(value, str) or not _valid_date(value):
        raise _invalid_value(field.key, "expected a calendar date YYYY, YYYY-MM or YYYY-MM-DD.")


def _valid_date(value: str) -> bool:
    if not _DATE.fullmatch(value):
        return False
    parts = [int(part) for part in value.split("-")]
    try:
        date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1)
    except ValueError:
        return False
    return parts[0] >= 1


def quote_matches(text: str, quote: SourceQuote) -> bool:
    """Exact code-point equality at the given offsets: no normalization or search."""
    return quote.end <= len(text) and text[quote.start : quote.end] == quote.quote


def _verify_quotes(key: str, text: str, quotes: tuple[SourceQuote, ...]) -> None:
    for quote in quotes:
        if not quote_matches(text, quote):
            raise _error(
                "invalid_extraction_quote",
                f"Field '{key}': every quote must equal the stored text at its half-open "
                "Unicode code-point offsets. No normalization, trimming or search is applied.",
                422,
            )


def _same_answer(first: ValueSubmission | None, second: ValueSubmission | None) -> bool:
    if first is None or second is None:
        return first is second
    if first.status != second.status:
        return False
    left, right = first.value, second.value
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    # Exact int/float equality: 120 == 120.0, but 2**53 and 2**53 + 1 differ.
    return left == right


@dataclass(frozen=True)
class _Paper:
    title: str
    title_truncated: bool
    text: str
    digest: str


_PAPER_SELECT = """
SELECT typeof(text) != 'text' OR typeof(title) != 'text' AS invalid,
       length(CAST(text AS BLOB)) AS text_bytes,
       coalesce(substr(CAST(text AS BLOB), 1, :text_bytes), X'') AS text,
       coalesce(substr(CAST(title AS BLOB), 1, :title_bytes), X'') AS title
FROM documents WHERE document_id = :document_id
"""


def _paper(connection: sqlite3.Connection, document_id: str) -> _Paper:
    """Read the complete stored text (bounded) that every quote is checked against."""
    encoding: str = connection.execute("PRAGMA encoding").fetchone()[0]
    limit = 4 * MAX_PAPER_TEXT_CHARACTERS
    row = connection.execute(
        _PAPER_SELECT,
        {
            "document_id": document_id,
            "text_bytes": limit,
            "title_bytes": 4 * (MAX_TITLE_CHARACTERS + 1),
        },
    ).fetchone()
    if row is None:
        raise _not_member()
    if row["invalid"]:
        raise _error("invalid_extraction_source", "The stored paper text or title is invalid.")
    if row["text_bytes"] > limit:
        raise _error(
            "extraction_source_too_large",
            "Data extraction supports stored paper texts of at most 1,000,000 characters.",
        )
    try:
        text = row["text"].decode(encoding)
        title_bytes: bytes = row["title"]
        title = title_bytes.decode(encoding, errors="ignore")
    except UnicodeDecodeError as exc:
        raise _error("invalid_extraction_source", "The stored paper text is invalid.") from exc
    if len(text) > MAX_PAPER_TEXT_CHARACTERS:
        raise _error(
            "extraction_source_too_large",
            "Data extraction supports stored paper texts of at most 1,000,000 characters.",
        )
    return _Paper(
        title=title[:MAX_TITLE_CHARACTERS],
        title_truncated=len(title) > MAX_TITLE_CHARACTERS,
        text=text,
        digest=text_digest(text),
    )


_FORM_SELECT = """
SELECT version, substr(record, 1, :record_limit + 1) AS record,
       typeof(record) != 'text' OR length(record) > :record_limit
           OR typeof(version) != 'integer' AS invalid
FROM data_extraction_forms WHERE collection_id = :collection_id
"""


def _form(
    connection: sqlite3.Connection, collection_id: str, version: int | None = None
) -> ExtractionForm | None:
    selector = " AND version = :version" if version is not None else ""
    row = connection.execute(
        _FORM_SELECT + selector + " ORDER BY version DESC LIMIT 1",
        {"collection_id": collection_id, "record_limit": MAX_RECORD_CHARACTERS, "version": version},
    ).fetchone()
    if row is None:
        return None
    if row["invalid"]:
        raise _invalid_record()
    try:
        form = ExtractionForm.model_validate_json(row["record"])
    except ValidationError as exc:
        raise _invalid_record() from exc
    if form.collection_id != collection_id or form.version != row["version"]:
        raise _invalid_record()
    return form


_RECORD_SELECT = """
SELECT document_id, extractor, substr(record, 1, :record_limit + 1) AS record,
       typeof(record) != 'text' OR length(record) > :record_limit
           OR typeof(document_id) != 'text' OR typeof(extractor) != 'text' AS invalid
FROM data_extraction_records
WHERE collection_id = :collection_id
  AND document_id IN (SELECT value FROM json_each(:document_ids))
ORDER BY document_id, extractor
LIMIT :row_limit
"""


_BUDGET_SQL = {
    "data_extraction_records": (
        "SELECT coalesce(sum(length(record)), 0) FROM data_extraction_records "
        "WHERE collection_id = ? AND document_id IN (SELECT value FROM json_each(?))"
    ),
    "data_extraction_consensus": (
        "SELECT coalesce(sum(length(record)), 0) FROM data_extraction_consensus "
        "WHERE collection_id = ? AND document_id IN (SELECT value FROM json_each(?))"
    ),
}


def _within_budget(
    connection: sqlite3.Connection, table: str, collection_id: str, document_ids: tuple[str, ...]
) -> None:
    """Refuse before materializing payloads whose total size exceeds the shared budget."""
    total = connection.execute(
        _BUDGET_SQL[table], (collection_id, json.dumps(document_ids))
    ).fetchone()[0]
    if not isinstance(total, int) or total > MAX_LOADED_RECORD_CHARACTERS:
        raise _error(
            "extraction_records_too_large",
            "The saved extraction data to read exceeds 16777216 characters; nothing was read.",
            413,
        )


def _records(
    connection: sqlite3.Connection, collection_id: str, document_ids: tuple[str, ...]
) -> dict[str, dict[str, ExtractionRecord]]:
    _within_budget(connection, "data_extraction_records", collection_id, document_ids)
    rows = connection.execute(
        _RECORD_SELECT,
        {
            "collection_id": collection_id,
            "document_ids": json.dumps(document_ids),
            "record_limit": MAX_RECORD_CHARACTERS,
            "row_limit": len(document_ids) * MAX_EXTRACTORS_PER_PAPER + 1,
        },
    ).fetchall()
    if len(rows) > len(document_ids) * MAX_EXTRACTORS_PER_PAPER:
        raise _invalid_record()
    result: dict[str, dict[str, ExtractionRecord]] = {}
    for row in rows:
        if row["invalid"]:
            raise _invalid_record()
        try:
            record = ExtractionRecord.model_validate_json(row["record"])
        except ValidationError as exc:
            raise _invalid_record() from exc
        if (
            record.collection_id != collection_id
            or record.document_id != row["document_id"]
            or record.extractor != row["extractor"]
        ):
            raise _invalid_record()
        result.setdefault(record.document_id, {})[record.extractor] = record
    return result


_CONSENSUS_SELECT = """
SELECT document_id, substr(record, 1, :record_limit + 1) AS record,
       typeof(record) != 'text' OR length(record) > :record_limit
           OR typeof(document_id) != 'text' AS invalid
FROM data_extraction_consensus
WHERE collection_id = :collection_id
  AND document_id IN (SELECT value FROM json_each(:document_ids))
LIMIT :row_limit
"""


def _consensus(
    connection: sqlite3.Connection, collection_id: str, document_ids: tuple[str, ...]
) -> dict[str, ConsensusResolution]:
    _within_budget(connection, "data_extraction_consensus", collection_id, document_ids)
    rows = connection.execute(
        _CONSENSUS_SELECT,
        {
            "collection_id": collection_id,
            "document_ids": json.dumps(document_ids),
            "record_limit": MAX_RECORD_CHARACTERS,
            "row_limit": len(document_ids) + 1,
        },
    ).fetchall()
    result: dict[str, ConsensusResolution] = {}
    for row in rows:
        if row["invalid"]:
            raise _invalid_record()
        try:
            resolution = ConsensusResolution.model_validate_json(row["record"])
        except ValidationError as exc:
            raise _invalid_record() from exc
        if (
            resolution.collection_id != collection_id
            or resolution.document_id != row["document_id"]
            or resolution.document_id in result
        ):
            raise _invalid_record()
        result[resolution.document_id] = resolution
    return result


def _checked(record: ExtractionRecord, paper: _Paper) -> ExtractionRecordView:
    """Re-verify saved quotes whenever the pinned digest still names the stored text."""
    current = record.source_text_sha256 == paper.digest
    values = (*record.values.values(), *record.suggestions.values())
    if current and not all(
        quote_matches(paper.text, quote) for value in values for quote in value.quotes
    ):
        raise _invalid_record()
    return ExtractionRecordView(record=record, source_current=current)


def _checked_consensus(resolution: ConsensusResolution, paper: _Paper) -> None:
    """A consensus pinned to the current text must still quote it exactly."""
    if resolution.source_text_sha256 == paper.digest and not all(
        quote_matches(paper.text, quote)
        for value in resolution.values.values()
        for quote in value.quotes
    ):
        raise _invalid_record()


def _event(
    connection: sqlite3.Connection,
    collection_id: str,
    event_type: ExtractionEventType,
    actor: str,
    document_id: str | None,
    detail: Mapping[str, int | str | bool | list[str] | None],
) -> None:
    connection.execute(
        """INSERT INTO data_extraction_events
           (collection_id, event_type, document_id, actor, detail, created_at)
           VALUES (?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))""",
        (
            collection_id,
            event_type,
            document_id,
            actor,
            json.dumps(dict(detail), sort_keys=True, ensure_ascii=False),
        ),
    )


def _serialized(model: BaseModel) -> str:
    record = model.model_dump_json()
    if len(record) > MAX_RECORD_CHARACTERS:
        raise _error(
            "extraction_record_too_large",
            "The saved extraction would exceed 262144 characters; shorten text or quotes.",
            413,
        )
    return record


def _conforms(values: Mapping[str, ValueSubmission], form: ExtractionForm) -> bool:
    for key, value in values.items():
        field = form.field(key)
        if field is None:
            return False
        if value.status == "reported":
            try:
                _typed_value(field, value.value)
            except CollectionError:
                return False
    return True


def _record_conforms(record: ExtractionRecord, form: ExtractionForm | None) -> bool:
    """Saved answers must still fit the exact form version they were saved with."""
    return (
        form is not None
        and _conforms(record.values, form)
        and _conforms(record.suggestions, form)
        and (
            record.status == "draft"
            or all(field.key in record.values for field in form.fields if field.required)
        )
    )


@dataclass(frozen=True)
class _State:
    """One paper's derived double-extraction state, computed inside a read snapshot."""

    status: PaperExtractionStatus
    complete: tuple[ExtractionRecord, ...]
    basis: tuple[BasisEntry, ...]
    form: ExtractionForm | None
    fields: tuple[FieldComparison, ...]
    consensus: ConsensusResolution | None
    consensus_status: ConsensusStatus

    @property
    def disagreeing(self) -> tuple[str, ...]:
        return tuple(item.field_key for item in self.fields if item.agreement == "disagree")


def _state(
    connection: sqlite3.Connection,
    collection_id: str,
    records: Mapping[str, ExtractionRecord],
    consensus: ConsensusResolution | None,
    forms: dict[int, ExtractionForm | None],
) -> _State:
    def cached(version: int) -> ExtractionForm | None:
        if version not in forms:
            forms[version] = _form(connection, collection_id, version)
        return forms[version]

    if not all(
        _record_conforms(record, cached(record.form_version)) for record in records.values()
    ):
        raise _invalid_record()
    if consensus is not None:
        consensus_form = cached(consensus.form_version)
        if consensus_form is None or not _conforms(consensus.values, consensus_form):
            raise _invalid_record()
    complete = tuple(record for _, record in sorted(records.items()))
    basis = tuple(
        BasisEntry(extractor=record.extractor, revision=record.revision) for record in complete
    )
    consensus_status: ConsensusStatus = "none" if consensus is None else "outdated"
    empty = _State("not_started", (), (), None, (), consensus, consensus_status)
    if not records:
        return empty
    if any(record.status == "draft" for record in complete):
        return _State("draft", (), (), None, (), consensus, consensus_status)
    versions = {record.form_version for record in complete}
    if len(versions) != 1:
        return _State(
            "form_version_mismatch", complete, basis, None, (), consensus, consensus_status
        )
    if len({record.source_text_sha256 for record in complete}) != 1:
        return _State("source_mismatch", complete, basis, None, (), consensus, consensus_status)
    version = versions.pop()
    form = cached(version)
    if form is None:
        raise _invalid_record()
    if len(complete) < form.required_extractors:
        return _State("awaiting_extractors", complete, basis, form, (), consensus, consensus_status)
    if len(complete) == 1:
        return _State("single_complete", complete, basis, form, (), consensus, consensus_status)
    fields = []
    for field in form.fields:
        answers = {record.extractor: record.values.get(field.key) for record in complete}
        first = next(iter(answers.values()))
        agree = all(_same_answer(first, answer) for answer in answers.values())
        fields.append(
            FieldComparison(
                field_key=field.key,
                label=field.label,
                agreement="agree" if agree else "disagree",
                values=answers,
            )
        )
    disagreements = any(item.agreement == "disagree" for item in fields)
    if (
        consensus is not None
        and disagreements
        and consensus.basis == basis
        and consensus.form_version == version
    ):
        if consensus.source_text_sha256 != complete[0].source_text_sha256:
            raise _invalid_record()
        consensus_status = "current"
    status: PaperExtractionStatus = "agreed"
    if disagreements:
        status = "resolved" if consensus_status == "current" else "conflict"
    return _State(status, complete, basis, form, tuple(fields), consensus, consensus_status)


def _final_values(state: _State) -> dict[str, ExtractedValue]:
    if state.status == "resolved" and state.consensus is not None:
        return dict(state.consensus.values)
    if state.status in ("agreed", "single_complete"):
        return dict(state.complete[0].values)
    return {}


def _inclusion(snapshot: _Snapshot, document_id: str) -> tuple[bool, FinalStatus]:
    """Team outcome first; a lone legacy unlabeled include counts as single screening."""
    final = snapshot.final(document_id)
    if final.decision is not None:
        return final.decision == "include", final.status
    current = [entry for entry in snapshot.decisions(document_id) if entry.current]
    if final.status == "single_review" and current[0].reviewer == DEFAULT_REVIEWER:
        return current[0].decision == "include", final.status
    return False, final.status


def _csv_value(value: ExtractedValue | None) -> tuple[str | int | float | bool | None, str, str]:
    if value is None:
        return None, "missing", ""
    quotes = " | ".join(f"[{quote.start}:{quote.end}] {quote.quote}" for quote in value.quotes)
    return value.value, value.status, quotes


def _csv_table(table: EvidenceTable) -> bytes:
    output = io.StringIO(newline="")
    fixed = (
        "schema_version",
        "csv_text_encoding",
        "collection_id",
        "collection_name",
        "collection_revision",
        "form_version",
        "scope",
        "document_id",
        "title",
        "title_truncated",
        "included",
        "screening_status",
        "extraction_status",
        "value_source",
        "extractors",
        "consensus_by",
        "source_current",
        "source_text_sha256",
    )
    per_field = [
        name
        for field in table.form.fields
        for name in (f"value__{field.key}", f"status__{field.key}", f"quotes__{field.key}")
    ]
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    writer.writerow([*fixed, *per_field])
    for row in table.rows:
        cells: list[str | int | float | bool | None] = [
            table.schema_version,
            "apostrophe-prefix-v1",
            table.collection_id,
            table.collection_name,
            table.collection_revision,
            table.form.version,
            table.scope,
            row.document_id,
            row.title,
            row.title_truncated,
            row.included,
            row.screening_status,
            row.extraction_status,
            row.value_source,
            " ".join(row.extractors),
            row.consensus_by,
            row.source_current,
            row.source_text_sha256,
        ]
        for field in table.form.fields:
            cells.extend(_csv_value(row.values.get(field.key)))
        writer.writerow([csv_cell(cell) for cell in cells])
    return output.getvalue().encode("utf-8")


@dataclass(frozen=True)
class SuggestionContext:
    """A read snapshot handed to the model call; the write re-checks every part of it."""

    form: ExtractionForm
    title: str
    text: str
    digest: str
    base_revision: int
    confirmed: frozenset[str]


class _EventOptions(BaseModel):
    limit: int = Field(default=DEFAULT_EVENT_PAGE_SIZE, strict=True, ge=1, le=MAX_EVENT_PAGE_SIZE)
    cursor: int | None = Field(default=None, strict=True, ge=1, le=MAX_REVISION)


class _TableOptions(BaseModel):
    collection_revision: Revision
    scope: ExtractionScope = "included"
    form_version: FormVersion | None = None
    format: ExtractionExportFormat = "json"


class SQLiteDataExtraction:
    """Own each transaction; every write re-reads membership, form, text and revisions."""

    def __init__(self, screening: SQLitePaperScreening, database_path: Path | str) -> None:
        self.screening = screening
        self.collections = screening.collections
        try:
            with closing(sqlite3.connect(database_path)) as connection, connection:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS data_extraction_forms (
                        collection_id TEXT NOT NULL,
                        version INTEGER NOT NULL CHECK(version >= 1),
                        record TEXT NOT NULL,
                        PRIMARY KEY (collection_id, version)
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS data_extraction_records (
                        collection_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        extractor TEXT NOT NULL,
                        record TEXT NOT NULL,
                        PRIMARY KEY (collection_id, document_id, extractor)
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS data_extraction_consensus (
                        collection_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        record TEXT NOT NULL,
                        PRIMARY KEY (collection_id, document_id)
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS data_extraction_events (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        collection_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        document_id TEXT,
                        actor TEXT NOT NULL,
                        detail TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_data_extraction_events_collection "
                    "ON data_extraction_events(collection_id, sequence)"
                )
        except sqlite3.Error as exc:
            raise _error(
                "extraction_storage_unavailable", "Extraction storage is unavailable.", 503
            ) from exc

    @staticmethod
    def _member(collection: PaperCollection, document_id: str) -> str:
        try:
            identifier = _IDENTITY.validate_python(document_id)
        except ValidationError as exc:
            raise _not_member() from exc
        if identifier not in collection.document_ids:
            raise _not_member()
        return identifier

    def save_form(self, collection_id: str, submission: ExtractionFormSubmission) -> ExtractionForm:
        """Append the next form version; records keep the version they were saved with."""
        payload = ExtractionFormSubmission.model_validate(submission.model_dump())
        with self.collections.resolved_collection(collection_id, write=True) as (
            connection,
            collection,
        ):
            current = _form(connection, collection.collection_id)
            version = 0 if current is None else current.version
            if payload.expected_version != version:
                raise _error(
                    "extraction_form_version_conflict",
                    "The form changed; read its current version before editing.",
                )
            if current is not None and (
                current.name,
                current.fields,
                current.required_extractors,
            ) == (payload.name, payload.fields, payload.required_extractors):
                raise _error(
                    "extraction_form_unchanged", "The submitted form equals the current version."
                )
            form = ExtractionForm(
                collection_id=collection.collection_id,
                version=version + 1,
                name=payload.name,
                fields=payload.fields,
                required_extractors=payload.required_extractors,
                created_by=payload.changed_by,
                created_at=datetime.now(UTC),
            )
            connection.execute(
                "INSERT INTO data_extraction_forms (collection_id, version, record) "
                "VALUES (?, ?, ?)",
                (collection.collection_id, form.version, _serialized(form)),
            )
            _event(
                connection,
                collection.collection_id,
                "form_version_created",
                payload.changed_by,
                None,
                {"form_version": form.version, "fields": [field.key for field in form.fields]},
            )
            return form

    def form(self, collection_id: str, *, version: int | None = None) -> ExtractionForm:
        """Read the latest form, or one exact earlier version."""
        if version is not None:
            version = TypeAdapter(FormVersion).validate_python(version)
        with self.collections.resolved_collection(collection_id) as (connection, collection):
            form = _form(connection, collection.collection_id, version)
        if form is None:
            raise _no_form()
        return form

    def source(self, collection_id: str, document_id: str) -> ExtractionSource:
        """The exact stored text and digest to quote from, in one read snapshot."""
        with self.collections.resolved_collection(collection_id) as (connection, collection):
            identifier = self._member(collection, document_id)
            paper = _paper(connection, identifier)
        return ExtractionSource(
            collection_id=collection.collection_id,
            document_id=identifier,
            title=paper.title,
            title_truncated=paper.title_truncated,
            text_sha256=paper.digest,
            characters=len(paper.text),
            text=paper.text,
        )

    def record(
        self, collection_id: str, document_id: str, *, extractor: str
    ) -> ExtractionRecordView:
        """Your own record only; other extractors stay hidden until comparison."""
        label = _NAMED.validate_python(extractor)
        with self.collections.resolved_collection(collection_id) as (connection, collection):
            identifier = self._member(collection, document_id)
            saved = _records(connection, collection.collection_id, (identifier,))
            record = saved.get(identifier, {}).get(label)
            if record is None:
                raise _error(
                    "extraction_record_not_found",
                    "This extractor has no record for this paper yet.",
                    404,
                )
            return _checked(record, _paper(connection, identifier))

    def _values(
        self,
        form: ExtractionForm,
        paper: _Paper,
        values: Mapping[str, ValueSubmission],
        previous: Mapping[str, ExtractedValue],
    ) -> dict[str, ExtractedValue]:
        result = {}
        for key, submitted in values.items():
            field = form.field(key)
            if field is None:
                raise _invalid_value(key, "this key is not in the current form.")
            if submitted.status == "reported":
                _typed_value(field, submitted.value)
            _verify_quotes(key, paper.text, submitted.quotes)
            earlier = previous.get(key)
            if (
                earlier is not None
                and earlier.origin == "llm_suggestion"
                and type(earlier.value) is type(submitted.value)
                and ValueSubmission.model_validate(
                    earlier.model_dump(include={"status", "value", "quotes"})
                )
                == submitted
            ):
                result[key] = earlier
            else:
                result[key] = ExtractedValue(**submitted.model_dump())
        return result

    def save_record(
        self, collection_id: str, document_id: str, submission: RecordSubmission
    ) -> ExtractionRecordView:
        """Create or replace one extractor's confirmed values with verified quotes."""
        payload = RecordSubmission.model_validate(submission.model_dump())
        with self.collections.resolved_collection(collection_id, write=True) as (
            connection,
            collection,
        ):
            identifier = self._member(collection, document_id)
            form = _form(connection, collection.collection_id)
            if form is None:
                raise _no_form()
            if payload.form_version != form.version:
                raise _error(
                    "extraction_form_version_stale",
                    f"Extract with the current form version {form.version}; saved records keep "
                    "their own version.",
                )
            paper = _paper(connection, identifier)
            if payload.source_text_sha256 != paper.digest:
                raise _error(
                    "extraction_source_changed",
                    "The paper's stored text no longer has this SHA-256; read it again and "
                    "re-check your quotes.",
                )
            saved = _records(connection, collection.collection_id, (identifier,)).get(
                identifier, {}
            )
            existing = saved.get(payload.extractor)
            if payload.expected_revision != (0 if existing is None else existing.revision):
                raise _error(
                    "extraction_revision_conflict",
                    "The record changed; read it again before saving.",
                )
            if existing is None and len(saved) >= MAX_EXTRACTORS_PER_PAPER:
                raise _error(
                    "extraction_extractor_limit",
                    f"At most {MAX_EXTRACTORS_PER_PAPER} extractors can record one paper.",
                )
            if existing is not None and existing.revision == MAX_REVISION:
                raise _error("extraction_revision_exhausted", "Record revision cannot increase.")
            values = self._values(
                form, paper, payload.values, {} if existing is None else existing.values
            )
            # Suggestions were verified against one form version and text; never carry them over.
            unchanged = (
                existing is not None
                and existing.form_version == form.version
                and existing.source_text_sha256 == paper.digest
            )
            pending = {
                key: value
                for key, value in ({} if existing is None else existing.suggestions).items()
                if unchanged and key not in values
            }
            if payload.status == "complete":
                missing = [
                    field.key for field in form.fields if field.required and field.key not in values
                ]
                if missing:
                    raise _error(
                        "extraction_required_missing",
                        "A complete record answers every required field (a value or "
                        "'not_reported'); missing: " + ", ".join(missing) + ".",
                        422,
                    )
                if pending:
                    raise _error(
                        "extraction_suggestions_pending",
                        "Accept, reject or replace every pending model suggestion before "
                        "completing the record.",
                    )
            now = datetime.now(UTC)
            record = ExtractionRecord(
                collection_id=collection.collection_id,
                document_id=identifier,
                extractor=payload.extractor,
                revision=1 if existing is None else existing.revision + 1,
                form_version=form.version,
                source_text_sha256=paper.digest,
                status=payload.status,
                values=values,
                suggestions=pending,
                created_at=now if existing is None else existing.created_at,
                updated_at=now,
            )
            self._write(connection, record, paper)
            discarded = 0 if existing is None else len(existing.suggestions) - len(pending)
            _event(
                connection,
                collection.collection_id,
                "record_created" if existing is None else "record_updated",
                payload.extractor,
                identifier,
                {
                    "form_version": form.version,
                    "revision": record.revision,
                    "status": record.status,
                    "confirmed_values": len(values),
                    "discarded_suggestions": discarded,
                },
            )
            return ExtractionRecordView(record=record, source_current=True)

    @staticmethod
    def _write(connection: sqlite3.Connection, record: ExtractionRecord, paper: _Paper) -> None:
        """Every outgoing record is verified in full, including copied and pending answers."""
        if record.source_text_sha256 != paper.digest:
            raise _invalid_record()
        _checked(record, paper)
        connection.execute(
            """INSERT INTO data_extraction_records
               (collection_id, document_id, extractor, record) VALUES (?, ?, ?, ?)
               ON CONFLICT (collection_id, document_id, extractor)
               DO UPDATE SET record = excluded.record""",
            (record.collection_id, record.document_id, record.extractor, _serialized(record)),
        )

    def _suggestion_base(
        self,
        connection: sqlite3.Connection,
        collection: PaperCollection,
        identifier: str,
        extractor: str,
        form_version: int,
        expected_revision: int,
    ) -> tuple[ExtractionForm, _Paper, ExtractionRecord | None]:
        form = _form(connection, collection.collection_id)
        if form is None:
            raise _no_form()
        if form_version != form.version:
            raise _error(
                "extraction_form_version_stale",
                f"Request suggestions for the current form version {form.version}.",
            )
        paper = _paper(connection, identifier)
        saved = _records(connection, collection.collection_id, (identifier,)).get(identifier, {})
        existing = saved.get(extractor)
        if expected_revision != (0 if existing is None else existing.revision):
            raise _error(
                "extraction_revision_conflict", "The record changed; read it again before saving."
            )
        if existing is None and len(saved) >= MAX_EXTRACTORS_PER_PAPER:
            raise _error(
                "extraction_extractor_limit",
                f"At most {MAX_EXTRACTORS_PER_PAPER} extractors can record one paper.",
            )
        if existing is not None and existing.form_version != form.version:
            raise _error(
                "extraction_form_version_stale",
                f"Re-save this draft with the current form version {form.version} before "
                "requesting suggestions.",
            )
        if existing is not None and existing.status == "complete":
            raise _error(
                "extraction_record_complete",
                "Save the record as a draft before requesting model suggestions.",
            )
        if existing is not None and existing.source_text_sha256 != paper.digest:
            raise _error(
                "extraction_source_changed",
                "The paper's stored text changed since this record was saved; re-save the "
                "record against the current text first.",
            )
        if existing is not None:
            _checked(existing, paper)
        return form, paper, existing

    def suggestion_context(
        self,
        collection_id: str,
        document_id: str,
        *,
        extractor: str,
        form_version: int,
        expected_revision: int,
    ) -> SuggestionContext:
        """Read what a model may see, before any await; nothing is written."""
        label = _NAMED.validate_python(extractor)
        with self.collections.resolved_collection(collection_id) as (connection, collection):
            identifier = self._member(collection, document_id)
            form, paper, existing = self._suggestion_base(
                connection, collection, identifier, label, form_version, expected_revision
            )
        return SuggestionContext(
            form=form,
            title=paper.title,
            text=paper.text,
            digest=paper.digest,
            base_revision=expected_revision,
            confirmed=frozenset(() if existing is None else existing.values),
        )

    def store_suggestions(
        self,
        collection_id: str,
        document_id: str,
        *,
        extractor: str,
        context: SuggestionContext,
        suggestions: Mapping[str, SuggestedValue],
        dropped: tuple[DroppedSuggestion, ...],
        provider: str,
        model_name: str | None,
        context_characters: int,
    ) -> SuggestionReport:
        """Store verified suggestions as pending; refuse if anything moved meanwhile."""
        label = _NAMED.validate_python(extractor)
        with self.collections.resolved_collection(collection_id, write=True) as (
            connection,
            collection,
        ):
            identifier = self._member(collection, document_id)
            form, paper, existing = self._suggestion_base(
                connection,
                collection,
                identifier,
                label,
                context.form.version,
                context.base_revision,
            )
            if paper.digest != context.digest:
                raise _error(
                    "extraction_source_changed",
                    "The paper's stored text changed while the model was answering; nothing "
                    "was stored.",
                )
            pending = {}
            for key, value in suggestions.items():
                field = form.field(key)
                if field is None or key in context.confirmed:
                    raise _invalid_record()
                if value.status == "reported":
                    _typed_value(field, value.value)
                _verify_quotes(key, paper.text, value.quotes)
                pending[key] = SuggestedValue.model_validate(value.model_dump())
            now = datetime.now(UTC)
            record = ExtractionRecord(
                collection_id=collection.collection_id,
                document_id=identifier,
                extractor=label,
                revision=1 if existing is None else existing.revision + 1,
                form_version=form.version,
                source_text_sha256=paper.digest,
                status="draft",
                values={} if existing is None else existing.values,
                suggestions=pending,
                created_at=now if existing is None else existing.created_at,
                updated_at=now,
            )
            self._write(connection, record, paper)
            _event(
                connection,
                collection.collection_id,
                "suggestions_generated",
                label,
                identifier,
                {
                    "form_version": form.version,
                    "revision": record.revision,
                    "provider": provider,
                    "model_name": model_name,
                    "suggested_fields": sorted(pending),
                    "dropped": len(dropped),
                },
            )
            return SuggestionReport(
                record=ExtractionRecordView(record=record, source_current=True),
                provider=provider,
                model_name=model_name,
                suggested_fields=tuple(sorted(pending)),
                dropped=dropped,
                context_characters=context_characters,
                context_truncated=context_characters < len(paper.text),
            )

    def review_suggestions(
        self, collection_id: str, document_id: str, review: SuggestionReview
    ) -> ExtractionRecordView:
        """Accept (confirm with provenance) or reject pending suggestions by field key."""
        payload = SuggestionReview.model_validate(review.model_dump())
        with self.collections.resolved_collection(collection_id, write=True) as (
            connection,
            collection,
        ):
            identifier = self._member(collection, document_id)
            saved = _records(connection, collection.collection_id, (identifier,))
            existing = saved.get(identifier, {}).get(payload.extractor)
            if existing is None or existing.revision != payload.expected_revision:
                raise _error(
                    "extraction_revision_conflict",
                    "The record changed or does not exist; read it again before reviewing.",
                )
            form = _form(connection, collection.collection_id)
            if form is None or existing.form_version != form.version:
                raise _error(
                    "extraction_form_version_stale",
                    "The form has a newer version; re-save this record with it before "
                    "reviewing suggestions.",
                )
            unknown = [
                key for key in (*payload.accept, *payload.reject) if key not in existing.suggestions
            ]
            if unknown:
                raise _error(
                    "extraction_suggestion_not_pending",
                    "Only pending suggestions can be reviewed; not pending: "
                    + ", ".join(unknown)
                    + ".",
                    422,
                )
            paper = _paper(connection, identifier)
            if existing.source_text_sha256 != paper.digest:
                raise _error(
                    "extraction_source_changed",
                    "The paper's stored text changed; its suggestions can no longer be verified.",
                )
            values = dict(existing.values)
            for key in payload.accept:
                suggestion = existing.suggestions[key]
                _verify_quotes(key, paper.text, suggestion.quotes)
                values[key] = ExtractedValue(
                    status=suggestion.status,
                    value=suggestion.value,
                    quotes=suggestion.quotes,
                    origin="llm_suggestion",
                    accepted_by=payload.extractor,
                )
            chosen = {*payload.accept, *payload.reject}
            record = existing.model_copy(
                update={
                    "revision": existing.revision + 1,
                    "values": values,
                    "suggestions": {
                        key: value
                        for key, value in existing.suggestions.items()
                        if key not in chosen
                    },
                    "updated_at": datetime.now(UTC),
                }
            )
            record = ExtractionRecord.model_validate(record.model_dump())
            self._write(connection, record, paper)
            _event(
                connection,
                collection.collection_id,
                "suggestions_reviewed",
                payload.extractor,
                identifier,
                {
                    "revision": record.revision,
                    "accepted": sorted(payload.accept),
                    "rejected": sorted(payload.reject),
                },
            )
            return ExtractionRecordView(record=record, source_current=True)

    @staticmethod
    def _comparable(state: _State) -> None:
        if state.status in ("not_started", "draft", "awaiting_extractors", "single_complete"):
            raise _error(
                "extraction_comparison_hidden",
                "Comparison stays blind until at least two extractors have records for this "
                "paper and every started record is complete.",
            )
        if state.status == "source_mismatch":
            raise _error(
                "extraction_sources_differ",
                "Complete records quote different versions of the paper's stored text; ask "
                "extractors to re-save against the current text before comparing.",
            )
        if state.status == "form_version_mismatch":
            raise _error(
                "extraction_form_versions_differ",
                "Complete records use different form versions; ask extractors to re-save with "
                "the current version before comparing.",
            )

    def comparison(self, collection_id: str, document_id: str) -> ExtractionComparison:
        """Field-by-field agreement, available only once every started record is complete."""
        with self.collections.resolved_collection(collection_id) as (connection, collection):
            identifier = self._member(collection, document_id)
            return self._comparison_in(connection, collection, identifier)

    def _comparison_in(
        self, connection: sqlite3.Connection, collection: PaperCollection, identifier: str
    ) -> ExtractionComparison:
        records = _records(connection, collection.collection_id, (identifier,))
        consensus = _consensus(connection, collection.collection_id, (identifier,))
        state = _state(
            connection,
            collection.collection_id,
            records.get(identifier, {}),
            consensus.get(identifier),
            {},
        )
        self._comparable(state)
        paper = _paper(connection, identifier)
        for record in state.complete:
            _checked(record, paper)
        if state.consensus is not None:
            _checked_consensus(state.consensus, paper)
        if state.form is None:
            raise _invalid_record()
        return ExtractionComparison(
            collection_id=collection.collection_id,
            document_id=identifier,
            form_version=state.form.version,
            source_text_sha256=state.complete[0].source_text_sha256,
            source_current=all(
                record.source_text_sha256 == paper.digest for record in state.complete
            ),
            basis=state.basis,
            fields=state.fields,
            agreements=len(state.fields) - len(state.disagreeing),
            disagreements=len(state.disagreeing),
            consensus_status=state.consensus_status,
            consensus=state.consensus,
        )

    def resolve(
        self, collection_id: str, document_id: str, submission: ConsensusSubmission
    ) -> ConsensusResolution:
        """Record a named reviewer's consensus for every disagreeing field of one paper."""
        payload = ConsensusSubmission.model_validate(submission.model_dump())
        with self.collections.resolved_collection(collection_id, write=True) as (
            connection,
            collection,
        ):
            identifier = self._member(collection, document_id)
            records = _records(connection, collection.collection_id, (identifier,))
            previous = _consensus(connection, collection.collection_id, (identifier,)).get(
                identifier
            )
            state = _state(
                connection, collection.collection_id, records.get(identifier, {}), previous, {}
            )
            self._comparable(state)
            if not state.disagreeing:
                raise _error(
                    "extraction_no_disagreement",
                    "Every field agrees; the agreed values are already final.",
                )
            if payload.basis != state.basis:
                raise _error(
                    "extraction_basis_changed",
                    "The complete records changed; compare again and echo the current basis.",
                )
            if payload.expected_revision != (0 if previous is None else previous.revision):
                raise _error(
                    "extraction_consensus_revision_conflict",
                    "The consensus changed; read the comparison again before resolving.",
                )
            if set(payload.choices) != set(state.disagreeing):
                raise _error(
                    "invalid_extraction_consensus",
                    "Give exactly one choice for each disagreeing field and none for agreed "
                    "fields; disagreeing: " + ", ".join(state.disagreeing) + ".",
                    422,
                )
            paper = _paper(connection, identifier)
            if any(record.source_text_sha256 != paper.digest for record in state.complete):
                raise _error(
                    "extraction_source_changed",
                    "The paper's stored text changed after extraction; extractors must re-save "
                    "their records first.",
                )
            for record in state.complete:
                _checked(record, paper)
            form = state.form
            current = _form(connection, collection.collection_id)
            if form is None or current is None:
                raise _invalid_record()
            if form.version != current.version:
                raise _error(
                    "extraction_form_version_stale",
                    f"The form has version {current.version}; extractors must re-save their "
                    "records with it before a consensus.",
                )
            by_extractor = {record.extractor: record for record in state.complete}
            values: dict[str, ExtractedValue] = {}
            for comparison in state.fields:
                key = comparison.field_key
                choice = payload.choices.get(key)
                chosen: ExtractedValue | None
                if choice is None:
                    chosen = next(iter(comparison.values.values()))
                elif choice.adopt is not None:
                    if choice.adopt not in by_extractor:
                        raise _error(
                            "invalid_extraction_consensus",
                            f"Field '{key}': adopt names an extractor outside the basis.",
                            422,
                        )
                    chosen = by_extractor[choice.adopt].values.get(key)
                else:
                    field = form.field(key)
                    if choice.value is None or field is None:
                        raise _invalid_record()
                    if choice.value.status == "reported":
                        _typed_value(field, choice.value.value)
                    _verify_quotes(key, paper.text, choice.value.quotes)
                    chosen = ExtractedValue(**choice.value.model_dump())
                if chosen is not None:
                    values[key] = chosen
            resolution = ConsensusResolution(
                collection_id=collection.collection_id,
                document_id=identifier,
                revision=1 if previous is None else previous.revision + 1,
                resolver=payload.resolver,
                form_version=form.version,
                source_text_sha256=paper.digest,
                basis=state.basis,
                values=values,
                resolved_fields=state.disagreeing,
                rationale=payload.rationale,
                resolved_at=datetime.now(UTC),
            )
            connection.execute(
                """INSERT INTO data_extraction_consensus (collection_id, document_id, record)
                   VALUES (?, ?, ?)
                   ON CONFLICT (collection_id, document_id)
                   DO UPDATE SET record = excluded.record""",
                (collection.collection_id, identifier, _serialized(resolution)),
            )
            _event(
                connection,
                collection.collection_id,
                "consensus_resolved",
                payload.resolver,
                identifier,
                {
                    "revision": resolution.revision,
                    "form_version": resolution.form_version,
                    "resolved_fields": list(resolution.resolved_fields),
                    "basis": [entry.extractor for entry in resolution.basis],
                },
            )
            return resolution

    def _team(
        self, connection: sqlite3.Connection, collection: PaperCollection
    ) -> tuple[bool, dict[str, tuple[bool, FinalStatus]]]:
        snapshot = _read(self.screening, connection, collection)
        visible = not (snapshot.protocol.blind and any(snapshot.named.values()))
        return visible, {
            document_id: _inclusion(snapshot, document_id)
            for document_id in collection.document_ids
        }

    def overview(self, collection_id: str, *, collection_revision: int) -> ExtractionOverview:
        """Every member's inclusion and extraction progress, without anyone's values."""
        revision = TypeAdapter(Revision).validate_python(collection_revision)
        with self.collections.resolved_collection(collection_id, expected_revision=revision) as (
            connection,
            collection,
        ):
            return self._overview_in(connection, collection)

    @staticmethod
    def _progress(
        connection: sqlite3.Connection,
        collection_id: str,
        document_id: str,
        title: tuple[str, bool],
        saved: Mapping[str, ExtractionRecord],
        consensus: ConsensusResolution | None,
        forms: dict[int, ExtractionForm | None],
        inclusion: tuple[bool, FinalStatus] | None,
    ) -> PaperExtraction:
        state = _state(connection, collection_id, saved, consensus, forms)
        digest = _paper(connection, document_id).digest if saved else ""
        return PaperExtraction(
            document_id=document_id,
            title=title[0],
            title_truncated=title[1],
            included=None if inclusion is None else inclusion[0],
            screening_status=None if inclusion is None else inclusion[1],
            extraction_status=state.status,
            consensus_status=state.consensus_status,
            extractors=tuple(
                ExtractorProgress(
                    extractor=record.extractor,
                    status=record.status,
                    revision=record.revision,
                    form_version=record.form_version,
                    confirmed_values=len(record.values),
                    pending_suggestions=len(record.suggestions),
                    source_current=record.source_text_sha256 == digest,
                )
                for _, record in sorted(saved.items())
            ),
        )

    def _overview_in(
        self, connection: sqlite3.Connection, collection: PaperCollection
    ) -> ExtractionOverview:
        form = _form(connection, collection.collection_id)
        labels = _labels(connection, collection)
        visible, inclusion = self._team(connection, collection)
        records = _records(connection, collection.collection_id, collection.document_ids)
        consensus = _consensus(connection, collection.collection_id, collection.document_ids)
        forms: dict[int, ExtractionForm | None] = {}
        papers = [
            self._progress(
                connection,
                collection.collection_id,
                document_id,
                (labels[document_id].title, labels[document_id].title_truncated),
                records.get(document_id, {}),
                consensus.get(document_id),
                forms,
                inclusion[document_id] if visible else None,
            )
            for document_id in collection.document_ids
        ]
        counts: dict[PaperExtractionStatus, int] = dict.fromkeys(_STATUSES, 0)
        for item in papers:
            counts[item.extraction_status] += 1
        return ExtractionOverview(
            collection_id=collection.collection_id,
            collection_name=collection.name,
            collection_revision=collection.revision,
            form=form,
            inclusion_visible=visible,
            counts=counts,
            papers=tuple(papers),
        )

    def paper_view(
        self,
        collection_id: str,
        *,
        collection_revision: int,
        document_id: str,
        extractor: str | None = None,
    ) -> ExtractionPaperView:
        """One revision-checked snapshot: progress, an optional own record and the comparison."""
        revision = TypeAdapter(Revision).validate_python(collection_revision)
        label = None if extractor is None else _NAMED.validate_python(extractor)
        with self.collections.resolved_collection(collection_id, expected_revision=revision) as (
            connection,
            collection,
        ):
            identifier = self._member(collection, document_id)
            # Screening visibility is collection-wide; extraction data is read for one paper.
            visible, inclusion = self._team(connection, collection)
            source = _paper(connection, identifier)
            saved = _records(connection, collection.collection_id, (identifier,)).get(
                identifier, {}
            )
            consensus = _consensus(connection, collection.collection_id, (identifier,))
            paper = self._progress(
                connection,
                collection.collection_id,
                identifier,
                (source.title, source.title_truncated),
                saved,
                consensus.get(identifier),
                {},
                inclusion[identifier] if visible else None,
            )
            record = None
            own = None if label is None else saved.get(label)
            if own is not None:
                record = _checked(own, source)
            comparison, notice = None, None
            try:
                comparison = self._comparison_in(connection, collection, identifier)
            except CollectionError as exc:
                if exc.code not in _HIDDEN_COMPARISONS:
                    raise
                notice = str(exc)
        return ExtractionPaperView(
            paper=paper,
            extractor=label,
            record=record,
            comparison=comparison,
            comparison_notice=notice,
        )

    def evidence_table(
        self,
        collection_id: str,
        *,
        collection_revision: int,
        scope: ExtractionScope = "included",
        form_version: int | None = None,
    ) -> EvidenceTable:
        """Final values per paper for one form version; included papers unless scope=all."""
        options = _TableOptions(
            collection_revision=collection_revision, scope=scope, form_version=form_version
        )
        with self.collections.resolved_collection(
            collection_id, expected_revision=options.collection_revision
        ) as (connection, collection):
            form = _form(connection, collection.collection_id, options.form_version)
            if form is None:
                raise _no_form()
            visible, inclusion = self._team(connection, collection)
            if not visible:
                raise _error(
                    "screening_blind_mode_on",
                    "Blind screening is on and named reviewers have decided: team inclusion "
                    "stays hidden, so no evidence table is exported. Unblind screening first.",
                )
            labels = _labels(connection, collection)
            records = _records(connection, collection.collection_id, collection.document_ids)
            consensus = _consensus(connection, collection.collection_id, collection.document_ids)
            forms: dict[int, ExtractionForm | None] = {form.version: form}
            rows = []
            for document_id in collection.document_ids:
                included, screening_status = inclusion[document_id]
                if options.scope == "included" and not included:
                    continue
                state = _state(
                    connection,
                    collection.collection_id,
                    records.get(document_id, {}),
                    consensus.get(document_id),
                    forms,
                )
                other = state.form is not None and state.form.version != form.version
                values = {} if other else _final_values(state)
                digest = None
                if state.complete or state.consensus is not None:
                    paper = _paper(connection, document_id)
                    digest = paper.digest
                    for record in state.complete:
                        _checked(record, paper)
                    if state.consensus is not None:
                        _checked_consensus(state.consensus, paper)
                source = None if other else _VALUE_SOURCES.get(state.status)
                pinned = None
                if source == "consensus" and state.consensus is not None:
                    pinned = state.consensus.source_text_sha256
                elif source is not None:
                    pinned = state.complete[0].source_text_sha256
                rows.append(
                    EvidenceRow(
                        document_id=document_id,
                        title=labels[document_id].title,
                        title_truncated=labels[document_id].title_truncated,
                        included=included,
                        screening_status=screening_status,
                        extraction_status="other_form_version" if other else state.status,
                        value_source=source,
                        extractors=tuple(record.extractor for record in state.complete),
                        consensus_by=(
                            state.consensus.resolver
                            if state.consensus is not None and state.status == "resolved"
                            else None
                        ),
                        source_current=None
                        if digest is None or not state.complete
                        else all(record.source_text_sha256 == digest for record in state.complete),
                        source_text_sha256=pinned,
                        values=values,
                    )
                )
        return EvidenceTable(
            collection_id=collection.collection_id,
            collection_name=collection.name,
            collection_revision=collection.revision,
            scope=options.scope,
            form=form,
            rows=tuple(rows),
        )

    def export_evidence_table(
        self,
        collection_id: str,
        *,
        collection_revision: int,
        scope: ExtractionScope = "included",
        form_version: int | None = None,
        format: ExtractionExportFormat = "json",
    ) -> ScreeningDownload:
        """Serialize the evidence table once; API and Python callers save identical bytes."""
        options = _TableOptions(
            collection_revision=collection_revision,
            scope=scope,
            form_version=form_version,
            format=format,
        )
        table = self.evidence_table(
            collection_id,
            collection_revision=options.collection_revision,
            scope=options.scope,
            form_version=options.form_version,
        )
        content = (
            (
                json.dumps(
                    table.model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False
                )
                + "\n"
            ).encode("utf-8")
            if options.format == "json"
            else _csv_table(table)
        )
        if len(content) > MAX_EXPORT_BYTES:
            raise _error(
                "evidence_table_too_large",
                "The complete evidence table exceeds 4194304 bytes; nothing partial is returned.",
                413,
            )
        slug = re.sub(r"[^A-Za-z0-9]+", "-", table.collection_name).strip("-")[:40]
        return ScreeningDownload(
            content=content,
            media_type="application/json"
            if options.format == "json"
            else "text/csv; charset=utf-8",
            filename=(
                f"evidence-table-{slug or 'collection'}-{table.collection_id}"
                f"-r{table.collection_revision}-f{table.form.version}.{options.format}"
            ),
        )

    def events(
        self, collection_id: str, *, limit: int = DEFAULT_EVENT_PAGE_SIZE, cursor: int | None = None
    ) -> ExtractionEventPage:
        """Newest-first audit entries for this collection's extraction work."""
        options = _EventOptions(limit=limit, cursor=cursor)
        with self.collections.resolved_collection(collection_id) as (connection, collection):
            rows = connection.execute(
                """SELECT sequence, event_type, document_id, actor,
                          substr(detail, 1, :detail_limit + 1) AS detail,
                          created_at,
                          typeof(detail) != 'text' OR length(detail) > :detail_limit AS invalid
                   FROM data_extraction_events
                   WHERE collection_id = :collection_id
                     AND (:cursor IS NULL OR sequence < :cursor)
                   ORDER BY sequence DESC LIMIT :fetch_limit""",
                {
                    "collection_id": collection.collection_id,
                    "cursor": options.cursor,
                    "fetch_limit": options.limit + 1,
                    "detail_limit": 16_384,
                },
            ).fetchall()
        events = []
        for row in rows[: options.limit]:
            if row["invalid"]:
                raise _invalid_record()
            try:
                events.append(
                    ExtractionEvent(
                        sequence=row["sequence"],
                        collection_id=collection.collection_id,
                        event_type=row["event_type"],
                        document_id=row["document_id"],
                        actor=row["actor"],
                        detail=json.loads(row["detail"]),
                        created_at=row["created_at"],
                    )
                )
            except (ValidationError, ValueError) as exc:
                raise _invalid_record() from exc
        return ExtractionEventPage(
            collection_id=collection.collection_id,
            events=tuple(events),
            next_cursor=events[-1].sequence if len(rows) > options.limit else None,
        )

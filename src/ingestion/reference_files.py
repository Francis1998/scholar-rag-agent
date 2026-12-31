"""Dependency-free, defensive parsers for exported reference libraries.

Reads the files a systematic review starts from: RIS (PubMed, Embase, Scopus, Web of
Science, Zotero, Mendeley, EndNote), PubMed MEDLINE/NBIB, CSL-JSON (Zotero),
ASReview-style CSV/TSV and Web of Science tab-delimited exports. Parsing is pure and
offline: no network, models or storage.
Malformed or untitled records are reported with their record index and line number and
skipped; only a file that cannot be read at all fails as a whole.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from retrieval.duplicate_paper_cluster import _normalize_doi, _normalize_title

ReferenceFormat = Literal["ris", "medline", "csl_json", "csv", "tsv"]
FormatChoice = Literal["auto", "ris", "medline", "csl_json", "csv", "tsv"]
ImportedLabel = Literal["included", "excluded"]
NoticeKind = Literal["retraction", "expression_of_concern"]
REFERENCE_FORMATS: tuple[ReferenceFormat, ...] = ("ris", "medline", "csl_json", "csv", "tsv")

MAX_FILE_BYTES = 2_097_152
MAX_RECORDS_PER_FILE = 1_000
MAX_FILE_NAME_CHARACTERS = 255
MAX_TITLE_CHARACTERS = 512
MAX_ABSTRACT_CHARACTERS = 20_000
MAX_AUTHORS = 100
MAX_KEYWORDS = 50
MAX_NAME_CHARACTERS = 200
MAX_FIELD_CHARACTERS = 512
MAX_URL_CHARACTERS = 2_048
MAX_SHORT_CHARACTERS = 64

_LINES = re.compile(r"\r\n|\r|\n")
_SPACES = re.compile(r"[ \t\n\r\x0b\x0c]+")
_UNSAFE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f\ud800-\udfff]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_YEAR = re.compile(r"(?<![0-9])[0-9]{4}(?![0-9])")
_DOI_SHAPE = re.compile(r"10\.[0-9]{4,9}/\S+")
_DOI_PREFIXES = (
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "dx.doi.org/",
    "doi.org/",
    "doi ",
)
_PMID_PREFIX = re.compile(r"^(?:pmid|pubmed(?:\s*id)?)\s*[:\-]?\s*", re.IGNORECASE)
_PMID_IN_TEXT = re.compile(r"\bPMID\s*[:\-]\s*([0-9]{1,9})\b", re.IGNORECASE)
_PUBMED_URL = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/([0-9]{1,9})(?:[/?#]|$)", re.IGNORECASE)
_RIS_TAG = re.compile(r"^([A-Z][A-Z0-9])[ ]{1,2}-(?:[ ]+(.*?))?\s*$")
_MEDLINE_TAG = re.compile(r"^([A-Z][A-Z0-9]{0,3})[ ]*-(?: (.*?))?\s*$")
_WOS_TAG = re.compile(r"[A-Z][A-Z0-9]")
# Possessive quantifiers keep no backtracking state, so long cells scan in constant memory.
_QUOTED = r'"([^"]*+(?:""[^"]*+)*+)"'
_SPREADSHEET_QUOTED = re.compile(_QUOTED)
_QUOTED_FIELD = re.compile(rf"{_QUOTED}(?![^\t\r\n])")
_CELL_QUOTE = re.compile(r'(?<![^\t\r\n])"')


# Whom a signal is about. "unclear": PubMed gives the type "Expression of Concern" to the
# notice, other databases also to the paper it warns about.
NoticeAbout = Literal["this_record", "other_record", "unclear"]
_NOTICE_MARKS: tuple[NoticeAbout, ...] = ("other_record", "unclear")
# Compared after casefolding and collapsing spaces. NLM renamed "Retraction of Publication".
_NOTICE_TYPES: dict[str, tuple[NoticeKind, NoticeAbout]] = {
    "retracted publication": ("retraction", "this_record"),
    "retracted article": ("retraction", "this_record"),
    "retracted": ("retraction", "this_record"),
    "retraction of publication": ("retraction", "other_record"),
    "retraction notice": ("retraction", "other_record"),
    "retraction": ("retraction", "other_record"),
    "publication with expression of concern": ("expression_of_concern", "this_record"),
    "expression of concern": ("expression_of_concern", "unclear"),
}
_RETRACTED_TITLE = re.compile(r"\W*retracted(?: (?:article|paper|publication))?\s*[:\])]")
_NOTICE_TITLES: tuple[tuple[re.Pattern[str], NoticeKind, NoticeAbout], ...] = (
    (_RETRACTED_TITLE, "retraction", "this_record"),
    (
        re.compile(
            r"\W*retraction(?: (?:notice|note)\b|(?: (?:of|to|for))?\s*[:\u2013\u2014]|\s*--)"
        ),
        "retraction",
        "other_record",
    ),
    (
        re.compile(r"\W*(?:editorial )?expression of concern\b"),
        "expression_of_concern",
        "unclear",
    ),
)
# "Comment in: ..." and similar phrases in a note introduce another publication.
_RELATION = re.compile(
    r"\b(?:(retraction|retracted|expression\s+of\s+concern)|comment|erratum|corrected|correction"
    r"|republished|update|updated|original\s+report|summary)\s+(in|of|for|on|from)\s*:",
    re.IGNORECASE,
)
# A DOI ends at a space or where a comma or semicolon introduces the next one.
_DOI_IN_TEXT = re.compile(
    r"\b10\.[0-9]{4,9}/\S+?(?=[,;]\s*(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.[0-9]{4,9}/|\s|$)",
    re.IGNORECASE,
)
_PMID_LIST = re.compile(
    r"\bPMIDs?\s*[:\-]?\s*([0-9]{1,9}\b(?:\s*(?:,|;|&|and)\s*[0-9]{1,9}\b)*)", re.IGNORECASE
)


class ReferenceFileError(ValueError):
    """A whole file cannot be read; carries a stable public code and HTTP status."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class RecordNotice:
    """One retraction or expression-of-concern signal, quoted from the file.

    ``of`` holds every DOI and PMID that a published notice gives for the papers it is about.
    """

    kind: NoticeKind
    field: str
    text: str
    about: NoticeAbout = "this_record"
    of: tuple[tuple[Literal["doi", "pmid"], str], ...] = ()


@dataclass(frozen=True)
class ReferenceRecord:
    """One importable reference with normalized identifiers and its original ones."""

    record_index: int
    line: int | None
    title: str
    abstract: str = ""
    authors: tuple[str, ...] = ()
    year: str = ""
    doi: str = ""
    pmid: str = ""
    journal: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    keywords: tuple[str, ...] = ()
    url: str = ""
    publication_type: str = ""
    original_ids: tuple[tuple[str, str], ...] = ()
    label: ImportedLabel | None = None
    notices: tuple[RecordNotice, ...] = ()

    @property
    def notice_mark(self) -> NoticeAbout | None:
        """What a type or comment field, not merely the title, says about being a notice."""
        marks = {notice.about for notice in self.notices if notice.field != "title"}
        return next((mark for mark in _NOTICE_MARKS if mark in marks), None)


@dataclass(frozen=True)
class SkippedRecord:
    """A reported, never imported record: 1-based index, first line and a stable reason.

    ``record`` keeps what could be read, so that a comparison still sees its identifiers and
    notices. It may exceed the import limits and is never imported.
    """

    record_index: int
    line: int | None
    reason: str
    message: str
    record: ReferenceRecord | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ParsedReferenceFile:
    """Complete parse of one uploaded file; records and skips keep file order."""

    file_name: str
    format: ReferenceFormat
    format_detected: bool
    sha256: str
    byte_count: int
    records: tuple[ReferenceRecord, ...]
    skipped: tuple[SkippedRecord, ...]


@dataclass
class _Raw:
    """Format-neutral fields of one source record before validation."""

    record_index: int
    line: int | None
    fields: dict[str, list[str]] = field(default_factory=dict)
    ids: list[tuple[str, str]] = field(default_factory=list)
    label: ImportedLabel | None = None
    problem: tuple[str, str] | None = None
    # (field, value) pairs that may carry a notice. They never decide whether a record imports.
    notice_values: list[tuple[str, str]] = field(default_factory=list)

    def add(self, name: str, value: object) -> None:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return
        text = str(value).strip()
        if text:
            self.fields.setdefault(name, []).append(text)

    def first(self, name: str) -> str:
        return next(iter(self.fields.get(name, ())), "")


def normalize_doi(value: str) -> str:
    """Return a lowercase bare DOI (``10.x/...``) or "" when the value is not DOI-shaped.

    Starts from the duplicate-candidate clusterer's normalization (lowercase; strips
    ``https://doi.org/``, ``http://doi.org/`` and ``doi:``) and also strips ``dx.doi.org``
    URLs, so imported, existing and connector DOIs compare equal. No DOI is resolved.
    """
    candidate = _normalize_doi(value)
    for prefix in _DOI_PREFIXES:
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix) :].strip().strip(".")
            break
    return candidate if _DOI_SHAPE.fullmatch(candidate) else ""


def normalize_pmid(value: str) -> str:
    """Return a PubMed ID as plain decimal digits without leading zeros, or ""."""
    candidate = _PMID_PREFIX.sub("", value.strip()).strip()
    if candidate.isascii() and candidate.isdecimal() and len(candidate) <= 9:
        number = int(candidate)
        return str(number) if number else ""
    return ""


def title_words(title: str) -> str:
    """Casefolded words without accents or punctuation, from the clusterer's normalization."""
    decomposed = unicodedata.normalize("NFKD", _normalize_title(title).casefold())
    return " ".join(
        re.findall(r"\w+", "".join(c for c in decomposed if not unicodedata.combining(c)))
    )


def title_key(title: str) -> str:
    """Conservative title identity: ``title_words``, or "" for fewer than four words.

    Generic titles such as "Editorial" therefore never match on title alone.
    """
    words = title_words(title)
    return words if words.count(" ") >= 3 else ""


def split_types(value: str) -> tuple[str, ...]:
    """The ``; ``-joined publication types of one record, as written."""
    return tuple(part.strip() for part in value.split(";") if part.strip())


def base_title(title: str) -> str:
    """``title_words`` without a leading ``RETRACTED:``, which publishers add later."""
    folded = title.casefold()
    match = _RETRACTED_TITLE.match(folded)
    return title_words(folded[match.end() :] if match else folded)


def notice_of_type(value: str) -> tuple[NoticeKind, NoticeAbout] | None:
    return _NOTICE_TYPES.get(_line(value).casefold())


def notice_of_title(title: str) -> tuple[NoticeKind, NoticeAbout] | None:
    """For example ``RETRACTED: ...`` on a paper or ``Retraction notice to ...`` on a notice."""
    folded = title.casefold()
    return next(
        ((kind, about) for shape, kind, about in _NOTICE_TITLES if shape.match(folded)), None
    )


def _relations(text: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Split a note into its own text and ``(phrase, preposition, text)`` relations."""
    matches = list(_RELATION.finditer(text))
    ends = [match.start() for match in matches[1:]] + [len(text)]
    relations = [
        ((match.group(1) or "").casefold(), match.group(2).casefold(), text[match.start() : end])
        for match, end in zip(matches, ends[: len(matches)], strict=True)
    ]
    return text[: matches[0].start()] if matches else text, relations


def _cited_doi(doi: str) -> str:
    """A DOI from running text without the citation's own closing brackets or commas."""
    if len(doi) > MAX_FIELD_CHARACTERS:
        return ""
    while doi:
        last = doi[-1]
        opening = {")": "(", "]": "[", "}": "{", ">": "<"}.get(last)
        if last not in ".,;:'\"" and (opening is None or doi.count(opening) >= doi.count(last)):
            break
        doi = doi[:-1]
    return normalize_doi(doi)


def _cited(text: str) -> tuple[tuple[Literal["doi", "pmid"], str], ...]:
    """Every DOI and PMID in a citation, which may name several papers."""
    found: list[tuple[Literal["doi", "pmid"], str]] = [
        ("doi", _cited_doi(match.group(0))) for match in _DOI_IN_TEXT.finditer(text)
    ]
    found += [
        ("pmid", normalize_pmid(number))
        for match in _PMID_LIST.finditer(text)
        for number in re.findall(r"[0-9]+", match.group(1))
    ]
    found += [("pmid", normalize_pmid(match.group(1))) for match in _PUBMED_URL.finditer(text)]
    return tuple(dict.fromkeys(item for item in found if item[1]))


def _related_notice(kind: NoticeKind, name: str, text: str, about: NoticeAbout) -> RecordNotice:
    cited = _cited(text) if about == "other_record" else ()
    return RecordNotice(kind, name, text[:MAX_FIELD_CHARACTERS], about, cited)


def _notices(raw: _Raw, title: str, types: Sequence[str]) -> tuple[RecordNotice, ...]:
    """Signals from the title, types and comment fields; quoted text is cut at 512 characters."""
    found: list[RecordNotice] = []
    signal = notice_of_title(title)
    if signal is not None:
        found.append(RecordNotice(signal[0], "title", title[:MAX_FIELD_CHARACTERS], signal[1]))
    values = [("publication type", value) for value in types]
    for name, value in (*values, *raw.notice_values):
        text = _line(_CONTROL.sub(" ", value))
        if name in _NOTICE_TAGS:
            kind, about = _NOTICE_TAGS[name]
            found.append(_related_notice(kind, name, text, about))
        elif name in _NOTE_FIELDS:
            for phrase, preposition, quoted in _relations(text)[1]:
                if phrase:
                    kind = "expression_of_concern" if phrase.startswith("expr") else "retraction"
                    about = "this_record" if preposition == "in" else "other_record"
                    found.append(_related_notice(kind, name, quoted.strip(), about))
        else:
            for part in split_types(text):
                signal = notice_of_type(part)
                if signal is not None:
                    found.append(RecordNotice(signal[0], name, part, signal[1]))
    return _consistent(found)


def _consistent(found: Sequence[RecordNotice]) -> tuple[RecordNotice, ...]:
    """Let an explicit relation decide what a type or title alone leaves open."""
    explicit = {(notice.kind, notice.about) for notice in found if notice.about != "unclear"}
    related = {
        notice.kind
        for notice in found
        if notice.about == "other_record" and notice.field in (*_NOTICE_TAGS, *_NOTE_FIELDS)
    }
    is_notice = any(about == "other_record" for _, about in explicit)
    result: list[RecordNotice] = []
    for notice in found:
        if notice.about == "unclear" and (notice.kind, "other_record") in explicit:
            continue
        if notice.about == "unclear" and (notice.kind, "this_record") in explicit:
            notice = replace(notice, about="this_record")
        if is_notice and notice.field == "title" and notice.about == "this_record":
            continue  # Some publishers title the notice itself "Retracted: ...".
        if (
            notice.about == "other_record"
            and notice.kind in related
            and notice.field not in (*_NOTICE_TAGS, *_NOTE_FIELDS)
        ):
            continue
        result.append(notice)
    return tuple(dict.fromkeys(result))


def _line(value: str) -> str:
    return _SPACES.sub(" ", value).strip()


def _paragraphs(value: str) -> str:
    """Collapse spaces within each line but keep the abstract's own line breaks."""
    return "\n".join(_line(part) for part in _LINES.split(value) if part.strip())


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def publication_year(value: str) -> str:
    """Return the first standalone four-digit year in a date-like value, or ""."""
    match = _YEAR.search(value)
    return match.group(0) if match else ""


def _year(raw: _Raw) -> str:
    return next((year for year in map(publication_year, raw.fields.get("year", ())) if year), "")


def _pages(raw: _Raw) -> str:
    pages = _line(raw.first("pages"))
    if pages:
        return pages
    start, end = _line(raw.first("start_page")), _line(raw.first("end_page"))
    return f"{start}-{end}" if start and end and start != end else start or end


def _url(raw: _Raw) -> str:
    for value in raw.fields.get("url", ()):
        candidate = _line(value)
        if candidate.lower().startswith(("https://", "http://")):
            return candidate
    return ""


def _limits(record: ReferenceRecord) -> tuple[str, str] | None:
    singles = {
        "title": (record.title, MAX_TITLE_CHARACTERS),
        "abstract": (record.abstract, MAX_ABSTRACT_CHARACTERS),
        "journal": (record.journal, MAX_FIELD_CHARACTERS),
        "publication_type": (record.publication_type, MAX_FIELD_CHARACTERS),
        "url": (record.url, MAX_URL_CHARACTERS),
        "doi": (record.doi, MAX_FIELD_CHARACTERS),
        "year": (record.year, MAX_SHORT_CHARACTERS),
        "volume": (record.volume, MAX_SHORT_CHARACTERS),
        "issue": (record.issue, MAX_SHORT_CHARACTERS),
        "pages": (record.pages, MAX_SHORT_CHARACTERS),
    }
    for name, (value, limit) in singles.items():
        if len(value) > limit:
            return "field_too_long", f"The {name} exceeds {limit} characters; nothing was clipped."
    for name, values, count in (
        ("authors", record.authors, MAX_AUTHORS),
        ("keywords", record.keywords, MAX_KEYWORDS),
    ):
        if len(values) > count:
            return "too_many_values", f"More than {count} {name}; nothing was clipped."
        if any(len(value) > MAX_NAME_CHARACTERS for value in values):
            return "field_too_long", f"One of the {name} exceeds {MAX_NAME_CHARACTERS} characters."
    if any(len(value) > MAX_FIELD_CHARACTERS for _, value in record.original_ids):
        return (
            "field_too_long",
            f"An original identifier exceeds {MAX_FIELD_CHARACTERS} characters.",
        )
    return None


def _build(raw: _Raw) -> ReferenceRecord | SkippedRecord:
    """Validate one raw record; every rejection is explicit and nothing is clipped."""
    texts = [value for values in raw.fields.values() for value in values]
    texts += [value for pair in raw.ids for value in pair]
    unsafe = any(_UNSAFE.search(value) for value in texts)
    if unsafe:
        for name, values in raw.fields.items():
            raw.fields[name] = [_UNSAFE.sub(" ", value) for value in values]
        raw.ids = [(name, _UNSAFE.sub(" ", value)) for name, value in raw.ids]
    record = _record(raw)
    problem = raw.problem
    if problem is None and unsafe:
        problem = (
            "control_characters",
            "The record contains control characters or invalid Unicode; it was not imported.",
        )
    if problem is None and not record.title:
        problem = "missing_title", "The record has no title, so it cannot be screened."
    problem = problem or _limits(record)
    if problem is None:
        return record
    return SkippedRecord(raw.record_index, raw.line, *problem, record)


def _record(raw: _Raw) -> ReferenceRecord:
    title = _line(raw.first("title"))
    dois = raw.fields.get("doi", [])
    pmids = raw.fields.get("pmid", [])
    types = _unique(_line(value) for value in raw.fields.get("type", ()))
    return ReferenceRecord(
        record_index=raw.record_index,
        line=raw.line,
        title=title,
        abstract="\n".join(_paragraphs(value) for value in raw.fields.get("abstract", ())),
        authors=_unique(_line(value) for value in raw.fields.get("authors", ())),
        year=_year(raw),
        doi=next((doi for doi in map(normalize_doi, dois) if doi), ""),
        pmid=next((pmid for pmid in map(normalize_pmid, pmids) if pmid), ""),
        journal=_line(raw.first("journal")),
        volume=_line(raw.first("volume")),
        issue=_line(raw.first("issue")),
        pages=_pages(raw),
        keywords=_unique(_line(value) for value in raw.fields.get("keywords", ())),
        url=_url(raw),
        publication_type="; ".join(types),
        original_ids=tuple(dict.fromkeys((name, _line(value)) for name, value in raw.ids)),
        label=raw.label,
        notices=_notices(raw, title, [part for value in types for part in split_types(value)]),
    )


def _decode(content: bytes) -> str:
    """Decode UTF-8 (an Excel/Windows BOM is removed) or BOM-marked UTF-16."""
    try:
        if content.startswith((b"\xff\xfe", b"\xfe\xff")):
            return content.decode("utf-16")
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ReferenceFileError(
            "reference_file_not_utf8",
            f"The file is not valid UTF-8 (first invalid byte at offset {exc.start}). "
            "Export or re-save it as UTF-8; nothing was imported.",
        ) from exc


def detect_format(text: str, file_name: str) -> ReferenceFormat:
    """Detect a format from content first, then from the file extension."""
    stripped = text.lstrip()
    if stripped[:1] in ("[", "{"):
        return "csl_json"
    lines = [line for line in _LINES.split(text[:65_536]) if line.strip()][:50]
    if any(line.startswith("TY") and _RIS_TAG.match(line) for line in lines):
        return "ris"
    if any(line.startswith("PMID") and _MEDLINE_TAG.match(line) for line in lines):
        return "medline"
    name = file_name.lower()
    if name.endswith((".tsv", ".tab")) or (lines and "\t" in lines[0]):
        return "tsv"
    if name.endswith(".csv") or (lines and ("," in lines[0] or ";" in lines[0])):
        return "csv"
    raise ReferenceFileError(
        "reference_format_unknown",
        "The format could not be detected. Choose ris, medline, csl_json, csv or tsv "
        "explicitly; nothing was imported.",
    )


_Mapping = tuple[tuple[str, tuple[str, ...], bool], ...]
# (field, source tags in priority order, use only the first tag with non-empty values)
_RIS_MAP: _Mapping = (
    ("title", ("TI", "T1", "CT", "BT"), True),
    ("abstract", ("AB", "N2"), True),
    ("authors", ("AU", "A1"), False),
    ("year", ("PY", "Y1", "DA"), False),
    ("doi", ("DO", "DI"), False),
    ("journal", ("JO", "JF", "T2", "JA", "J2"), False),
    ("volume", ("VL",), False),
    ("issue", ("IS",), False),
    ("start_page", ("SP",), False),
    ("end_page", ("EP",), False),
    ("keywords", ("KW",), False),
    ("url", ("UR",), False),
    ("type", ("TY",), True),
)
_MEDLINE_MAP: _Mapping = (
    ("pmid", ("PMID",), True),
    ("title", ("TI", "BTI"), True),
    ("abstract", ("AB",), True),
    ("authors", ("FAU", "AU", "CN"), True),
    ("year", ("DP", "DEP", "DA"), False),
    ("journal", ("JT", "TA"), False),
    ("volume", ("VI",), False),
    ("issue", ("IP",), False),
    ("pages", ("PG",), False),
    ("keywords", ("MH", "OT"), False),
    ("type", ("PT",), False),
)


# MEDLINE comment fields: "Retraction in", "Expression of concern in", "... of" and "... for".
_NOTICE_TAGS: dict[str, tuple[NoticeKind, NoticeAbout]] = {
    "RIN": ("retraction", "this_record"),
    "ECI": ("expression_of_concern", "this_record"),
    "ROF": ("retraction", "other_record"),
    "ECF": ("expression_of_concern", "other_record"),
}
_NOTE_FIELDS = frozenset({"N1", "note", "references", "annote"})


def _map_tags(raw: _Raw, tags: dict[str, list[str]], mapping: _Mapping) -> None:
    for name, sources, first_only in mapping:
        for tag in sources:
            values = tags.get(tag, [])
            for value in values:
                raw.add(name, value)
            if first_only and name in raw.fields:
                break


def _ris_record(index: int, line: int, tags: dict[str, list[str]]) -> _Raw:
    raw = _Raw(index, line)
    _map_tags(raw, tags, _RIS_MAP)
    for tag in ("ID", "AN", "DO", "DI"):
        raw.ids.extend((tag, value) for value in tags.get(tag, []) if value)
    database = " ".join(tags.get("DB", []) + tags.get("DP", [])).lower()
    # A note may cite other papers. Only its text before the first "Retraction in:", "Comment
    # in:" or similar phrase can hold the record's own PMID.
    candidates = [
        match.group(1)
        for tag in ("AN", "N1", "M1", "M2")
        for value in tags.get(tag, [])
        for match in _PMID_IN_TEXT.finditer(value if tag == "AN" else _relations(value)[0])
    ]
    candidates += [
        match.group(1)
        for value in tags.get("UR", [])
        for match in [_PUBMED_URL.search(value)]
        if match
    ]
    # An accession number may belong to another database, so an explicit PMID goes first.
    if any(name in database for name in ("pubmed", "medline", "nlm")):
        candidates += [value for value in tags.get("AN", []) if value.strip().isdecimal()]
    for candidate in candidates:
        raw.add("pmid", candidate)
    for tag in ("M3", "N1"):
        raw.notice_values.extend((tag, value) for value in tags.get(tag, []))
    notes = " ".join(tags.get("N1", []))
    if "ASReview_relevant" in notes:
        raw.label = "included"
    elif "ASReview_irrelevant" in notes:
        raw.label = "excluded"
    return raw


def _ris(text: str) -> Iterator[_Raw]:
    """TY starts and ER ends a record; untagged lines continue the previous tag's value."""
    index = 0
    start: int | None = None
    tags: dict[str, list[str]] = {}
    last: str | None = None
    for number, line in enumerate(_LINES.split(text), 1):
        if not line.strip():
            continue
        match = _RIS_TAG.match(line)
        if match is None:
            if start is not None and last is not None:
                tags[last][-1] = (tags[last][-1] + " " + line.strip()).strip()
            continue
        tag, value = match.group(1), (match.group(2) or "").strip()
        if tag == "TY":
            if start is not None:
                index += 1
                yield _unterminated(index, start, tags)
            start, tags, last = number, {"TY": [value]}, "TY"
        elif start is not None and tag == "ER":
            index += 1
            yield _ris_record(index, start, tags)
            start, tags, last = None, {}, None
        elif start is not None:
            tags.setdefault(tag, []).append(value)
            last = tag
    if start is not None:
        index += 1
        yield _unterminated(index, start, tags)


def _unterminated(index: int, line: int, tags: dict[str, list[str]]) -> _Raw:
    raw = _ris_record(index, line, tags)
    raw.problem = "unterminated_record", _UNTERMINATED
    return raw


_UNTERMINATED = "The RIS record has no ER line; it may be truncated and was not imported."


def _medline_record(index: int, line: int, tags: dict[str, list[str]]) -> _Raw:
    raw = _Raw(index, line)
    _map_tags(raw, tags, _MEDLINE_MAP)
    for tag in ("LID", "AID"):
        for value in tags.get(tag, []):
            raw.ids.append((tag, value))
            if value.lower().endswith("[doi]"):
                raw.add("doi", value[: -len("[doi]")])
    for tag in ("PMID", "PMC"):
        raw.ids.extend((tag, value) for value in tags.get(tag, []) if value)
    for tag in _NOTICE_TAGS:
        raw.notice_values.extend((tag, value) for value in tags.get(tag, []) if value)
    return raw


def _medline(text: str) -> Iterator[_Raw]:
    """Blank lines or a new PMID separate records; six-space lines continue a value."""
    index = 0
    start: int | None = None
    tags: dict[str, list[str]] = {}
    last: str | None = None
    problem: tuple[str, str] | None = None

    def finish() -> _Raw:
        nonlocal index
        index += 1
        raw = _medline_record(index, start or 0, tags)
        raw.problem = problem
        return raw

    for number, line in enumerate(_LINES.split(text), 1):
        if not line.strip():
            if start is not None:
                yield finish()
                start, tags, last, problem = None, {}, None, None
            continue
        if line[:1] in (" ", "\t"):
            if last is not None:
                tags[last][-1] = (tags[last][-1] + " " + line.strip()).strip()
            elif start is None:
                continue
            continue
        match = _MEDLINE_TAG.match(line)
        if match is None:
            if start is not None and problem is None:
                problem = ("malformed_line", f"Line {number} is not a MEDLINE tag or continuation.")
            continue
        tag, value = match.group(1), (match.group(2) or "").strip()
        if tag == "PMID" and start is not None and tags:
            yield finish()
            start, tags, last, problem = None, {}, None, None
        if start is None:
            start = number
        tags.setdefault(tag, []).append(value)
        last = tag
    if start is not None:
        yield finish()


def _csl_text(value: object) -> str:
    if isinstance(value, list):
        value = next((item for item in value if isinstance(item, str) and item.strip()), "")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    return str(value)


def _csl_people(value: object) -> Iterator[str]:
    for person in value if isinstance(value, list) else ():
        if isinstance(person, str):
            yield person
        elif isinstance(person, dict):
            literal = _csl_text(person.get("literal")).strip()
            family = _csl_text(person.get("family")).strip()
            given = _csl_text(person.get("given")).strip()
            yield literal or (f"{family}, {given}" if family and given else family or given)


def _csl_year(value: object) -> str:
    if isinstance(value, dict):
        parts = value.get("date-parts")
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            return _csl_text(parts[0][0])
        return _csl_text(value.get("raw")) or _csl_text(value.get("literal"))
    return _csl_text(value)


def _csl_record(index: int, item: object) -> _Raw:
    raw = _Raw(index, None)
    if not isinstance(item, dict):
        raw.problem = ("not_an_object", "The CSL-JSON entry is not an object.")
        return raw
    for name, key in (
        ("title", "title"),
        ("abstract", "abstract"),
        ("doi", "DOI"),
        ("pmid", "PMID"),
        ("journal", "container-title"),
        ("volume", "volume"),
        ("issue", "issue"),
        ("pages", "page"),
        ("url", "URL"),
        ("type", "type"),
    ):
        raw.add(name, _csl_text(item.get(key)))
    raw.add("year", _csl_year(item.get("issued")))
    raw.notice_values.extend(
        (key, _csl_text(item.get(key))) for key in ("status", "note", "references", "annote")
    )
    for person in _csl_people(item.get("author")):
        raw.add("authors", person)
    keywords = _csl_text(item.get("keyword"))
    for keyword in keywords.split(";" if ";" in keywords else ","):
        raw.add("keywords", keyword)
    for key in ("id", "DOI", "PMID", "PMCID"):
        value = _csl_text(item.get(key)).strip()
        if value:
            raw.ids.append((key, value))
    return raw


def _csl_json(text: str) -> Iterator[_Raw]:
    """Accept an array, ``{"items": [...]}``, an object keyed by item ID, or one item."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReferenceFileError(
            "invalid_reference_file",
            f"CSL-JSON is not valid JSON (line {exc.lineno}, column {exc.colno}); "
            "nothing was imported.",
        ) from exc
    except (ValueError, RecursionError) as exc:
        # Integer literals beyond Python's digit limit and extreme nesting are rejected too.
        raise ReferenceFileError(
            "invalid_reference_file",
            "CSL-JSON nesting or a number is too large; nothing was imported.",
        ) from exc
    items: list[object]
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("items"), list):
        items = data["items"]
    elif isinstance(data, dict) and data and all(isinstance(v, dict) for v in data.values()):
        items = list(data.values())
    elif isinstance(data, dict):
        items = [data]
    else:
        raise ReferenceFileError(
            "invalid_reference_file", "CSL-JSON must be an array or object of items."
        )
    for index, item in enumerate(items, 1):
        yield _csl_record(index, item)


_COLUMNS: dict[str, tuple[str, ...]] = {
    "title": ("title", "primary_title", "primary title", "article title", "document title", "ti"),
    "abstract": ("abstract", "abstract note", "abstract_note", "notes_abstract", "ab"),
    "authors": (
        "authors",
        "author",
        "author names",
        "first_authors",
        "first authors",
        "author full names",
        "af",
        "au",
    ),
    "year": ("year", "publication_year", "publication year", "py", "date"),
    "doi": ("doi", "di"),
    "pmid": ("pmid", "pubmed_id", "pubmed id", "pm"),
    "keywords": ("keywords", "keyword", "author keywords", "manual tags", "de"),
    "url": ("url", "link"),
    "journal": (
        "journal",
        "journal_name",
        "source title",
        "publication title",
        "secondary_title",
        "container-title",
        "so",
    ),
    "volume": ("volume", "vl"),
    "issue": ("issue", "is"),
    "pages": ("pages",),
    "start_page": ("bp",),
    "end_page": ("ep",),
    "type": ("type", "item type", "document type", "type_of_reference"),
}
# ASReview LAB's accepted label column names, in its documented order.
LABEL_COLUMNS = (
    "final_included",
    "label",
    "label_included",
    "included_label",
    "included_final",
    "included",
    "included_flag",
    "include",
)
_INCLUDED = frozenset({"1", "1.0", "true", "yes", "y", "included", "include", "relevant"})
_EXCLUDED = frozenset({"0", "0.0", "false", "no", "n", "excluded", "exclude", "irrelevant"})
_SPLIT = {"authors": ";", "keywords": ";"}
# Further columns searched for notices only, with the field name reported for them.
_NOTICE_COLUMNS = {
    **dict.fromkeys(_COLUMNS["type"], "publication type"),
    "publication type": "publication type",
    "publication types": "publication type",
    "dt": "DT",
    "status": "status",
    "publication status": "status",
    "note": "note",
    "notes": "note",
    "extra": "note",
}


def _table(delimiter: str | None) -> Callable[[str], Iterator[_Raw]]:
    def parse(text: str) -> Iterator[_Raw]:
        first = next((line for line in _LINES.split(text) if line.strip()), "")
        chosen = delimiter or (";" if first.count(";") > first.count(",") else ",")
        if chosen == "\t" and _web_of_science_header(first):
            yield from _rows(
                _web_of_science_rows(text),
                tab_delimited=True,
                split_spans=_split_quoted_spans(text),
            )
            return
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=chosen, strict=True)
        try:
            yield from _rows(
                ((reader.line_num, row) for row in reader),
                tab_delimited=chosen == "\t",
                split_spans=iter(()),
            )
        except csv.Error as exc:
            raise ReferenceFileError(
                "invalid_reference_file",
                f"The table is malformed near line {reader.line_num}: quoting or field size. "
                "Nothing was imported.",
            ) from exc

    return parse


def _web_of_science_header(line: str) -> bool:
    """A Web of Science tab-delimited header: two-character field tags, ``PT`` first."""
    tags = [tag.strip() for tag in line.strip().split("\t")]
    return tags[0] == "PT" and all(_WOS_TAG.fullmatch(tag) for tag in tags)


def _spreadsheet_cell(cell: str) -> str:
    """Unwrap a cell a spreadsheet re-saved in quotation marks; any other quote is text."""
    match = _SPREADSHEET_QUOTED.fullmatch(cell)
    return match.group(1).replace('""', '"') if match else cell


def _web_of_science_rows(text: str) -> Iterator[tuple[int, list[str]]]:
    """Number each line and split it on tabs: Web of Science never quotes a cell.

    Spreadsheet-quoted cells are unwrapped before the csv module's field size limit is
    applied, as it applies to the text of a quoted CSV field; the limit is only read.
    """
    limit = csv.field_size_limit()
    for number, line in enumerate(io.StringIO(text, newline=""), 1):
        row = [_spreadsheet_cell(cell) for cell in line.rstrip("\r\n").split("\t")]
        if any(len(cell) > limit for cell in row):
            raise ReferenceFileError(
                "invalid_reference_file",
                f"The table is malformed near line {number}: a cell exceeds {limit} "
                "characters. Nothing was imported.",
            )
        yield number, row


def _split_quoted_spans(text: str) -> Iterator[tuple[int, int]]:
    """Yield, in file order, line spans that quotation marks may enclose a tab or line break in.

    A quotation mark starting a cell and the first later one ending a cell (inner ones
    doubled) may be a spreadsheet-quoted cell holding a tab or line break, or stray
    quotation marks; Web of Science writes neither, and the fields of the lines spanned
    cannot be aligned, even when empty final columns make the field count fit. Every
    quotation mark starting a cell is tried, and overlapping spans are merged.
    """
    line, position = 1, 0
    current: tuple[int, int] | None = None
    for opening in _CELL_QUOTE.finditer(text):
        start = opening.start()
        line += sum(1 for _ in _LINES.finditer(text, position, start))
        position = start
        match = _QUOTED_FIELD.match(text, start)
        if match is None:
            continue
        inner = sum(1 for _ in _LINES.finditer(text, start, match.end()))
        if not inner and text.find("\t", start, match.end()) < 0:
            continue
        if current is not None and line <= current[1]:
            current = (current[0], max(current[1], line + inner))
            continue
        if current is not None:
            yield current
        current = (line, line + inner)
    if current is not None:
        yield current


def _rows(
    rows: Iterator[tuple[int, list[str]]],
    *,
    tab_delimited: bool,
    split_spans: Iterator[tuple[int, int]],
) -> Iterator[_Raw]:
    """Validate table rows given with the number of the last line each one ends on."""
    header: list[str] | None = None
    previous = 0
    index = 0
    span = next(split_spans, None)
    for line_num, row in rows:
        start, previous = previous + 1, line_num
        if not any(cell.strip() for cell in row):
            continue
        if header is None:
            header = [cell.strip().lower() for cell in row]
            if len(set(header)) != len(header):
                raise ReferenceFileError(
                    "reference_columns_invalid", "The header repeats a column name."
                )
            if not any(alias in header for alias in _COLUMNS["title"]):
                raise ReferenceFileError(
                    "reference_columns_invalid",
                    "No title column was found (title or primary_title, case-insensitive).",
                )
            columns = {
                name: header.index(next(alias for alias in aliases if alias in header))
                for name, aliases in _COLUMNS.items()
                if any(alias in header for alias in aliases)
            }
            label = next((header.index(name) for name in LABEL_COLUMNS if name in header), None)
            notice_columns = [
                (_NOTICE_COLUMNS[name], index)
                for index, name in enumerate(header)
                if name in _NOTICE_COLUMNS and index != columns.get("type")
            ]
            continue
        index += 1
        raw = _Raw(index, start)
        while span is not None and span[1] < start:
            span = next(split_spans, None)
        if span is not None and span[0] <= start:
            first, last = span
            lines = f"line {first}" if first == last else f"lines {first}-{last}"
            raw.problem = (
                "column_count_mismatch",
                f"Quotation marks on {lines}, one starting a cell and one ending a later cell, "
                "enclose a tab or line break, which no Web of Science cell holds, so the "
                "fields cannot be aligned; fix those quotation marks or re-export the file.",
            )
            yield raw
            continue
        extra = row[len(header) :]
        if tab_delimited and extra and not any(cell.strip() for cell in extra):
            # Web of Science ends every data row, but not its header, with a tab.
            row = row[: len(header)]
        if len(row) != len(header):
            raw.problem = (
                "column_count_mismatch",
                f"The row has {len(row)} fields; the header has {len(header)}.",
            )
            yield raw
            continue
        for name, column in columns.items():
            separator = _SPLIT.get(name)
            for value in row[column].split(separator) if separator else [row[column]]:
                raw.add(name, value)
        raw.notice_values.extend((name, row[column]) for name, column in notice_columns)
        if label is not None:
            value = row[label].strip().lower()
            raw.label = (
                "included" if value in _INCLUDED else "excluded" if value in _EXCLUDED else None
            )
        yield raw
    if header is None:
        raise ReferenceFileError("reference_file_empty", "The table has no header row.")


_PARSERS: dict[ReferenceFormat, Callable[[str], Iterator[_Raw]]] = {
    "ris": _ris,
    "medline": _medline,
    "csl_json": _csl_json,
    "csv": _table(None),
    "tsv": _table("\t"),
}


def _file_name(value: str) -> str:
    if not 1 <= len(value) <= MAX_FILE_NAME_CHARACTERS or _CONTROL.search(value):
        raise ReferenceFileError(
            "invalid_reference_file_name",
            f"File names need 1-{MAX_FILE_NAME_CHARACTERS} characters without control characters.",
        )
    return value


def parse_reference_file(
    content: bytes, *, file_name: str, format: FormatChoice = "auto"
) -> ParsedReferenceFile:
    """Parse one complete file within fixed bounds; never clips or guesses silently."""
    name = _file_name(file_name)
    if len(content) > MAX_FILE_BYTES:
        raise ReferenceFileError(
            "reference_file_too_large",
            f"Each file may have at most {MAX_FILE_BYTES} bytes; nothing was imported.",
            413,
        )
    text = _decode(content)
    chosen = detect_format(text, name) if format == "auto" else format
    records: list[ReferenceRecord] = []
    skipped: list[SkippedRecord] = []
    for raw in _PARSERS[chosen](text):
        if raw.record_index > MAX_RECORDS_PER_FILE:
            raise ReferenceFileError(
                "reference_file_too_many_records",
                f"Each file may have at most {MAX_RECORDS_PER_FILE} records; split the export.",
                413,
            )
        built = _build(raw)
        if isinstance(built, ReferenceRecord):
            records.append(built)
        else:
            skipped.append(built)
    if not records and not skipped:
        raise ReferenceFileError(
            "reference_file_empty",
            f"No {chosen} records were found. Check the export format; nothing was imported.",
        )
    return ParsedReferenceFile(
        file_name=name,
        format=chosen,
        format_detected=format == "auto",
        sha256=hashlib.sha256(content).hexdigest(),
        byte_count=len(content),
        records=tuple(records),
        skipped=tuple(skipped),
    )

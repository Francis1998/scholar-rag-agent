"""Check a PubMed search strategy and translate it to Web of Science and Scopus, offline.

PubMed runs Boolean operators from left to right. Web of Science and Scopus use operator
precedence instead, so every query produced here has explicit parentheses. A term without an
equivalent in the target database becomes a manual decision; it is never dropped.
"""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict

MAX_QUERY_CHARACTERS = 20_000
MAX_DEPTH = 50
MAX_FINDINGS = 200
MIN_TRUNCATION_STEM = 4
MIN_TARGET_STEM = 3
OPEN_END_YEAR = 2100

Operator = Literal["AND", "OR", "NOT"]
Severity = Literal["error", "warning"]
Database = Literal["web_of_science", "scopus"]
NoteKind = Literal["manual", "approximate", "check"]
FindingCode = Literal[
    "DUPLICATE_TERM",
    "CURLY_QUOTES",
    "EMPTY_GROUP",
    "FIELD_PLACEMENT",
    "INVALID_CHARACTER",
    "LINE_REFERENCE",
    "LOWERCASE_OPERATOR",
    "MISSING_OPERATOR",
    "MISSING_TERM",
    "MIXED_OPERATORS",
    "NESTING_TOO_DEEP",
    "QUERY_EMPTY",
    "QUERY_TOO_LONG",
    "SPECIAL_CHARACTER",
    "TRUNCATION_TOO_SHORT",
    "UNBALANCED_BRACKETS",
    "UNBALANCED_PARENTHESES",
    "UNBALANCED_QUOTES",
    "UNKNOWN_FIELD",
    "UNQUOTED_PHRASE",
    "UNSUPPORTED_DATE",
    "UNSUPPORTED_SYNTAX",
    "UNTAGGED_TERM",
]
NoteCode = Literal[
    "AUTHOR_FORM",
    "AUTHOR_VARIANTS",
    "FIELD_DIFFERS",
    "FIELD_NO_EQUIVALENT",
    "MESH_NO_EQUIVALENT",
    "OPEN_END_YEAR",
    "TRUNCATION_NOT_ACCEPTED",
    "UNFIELDED_TERM",
    "YEAR_MEANING",
    "YEAR_NOT_COMBINED",
]

# Every alias was accepted by PubMed's own query translation on 2026-12-29.
FIELD_TAGS = {
    "ti": "ti",
    "title": "ti",
    "tiab": "tiab",
    "title/abstract": "tiab",
    "au": "au",
    "author": "au",
    "tw": "tw",
    "text word": "tw",
    "all": "all",
    "all fields": "all",
    "dp": "dp",
    "pdat": "dp",
    "publication date": "dp",
    "date - publication": "dp",
    "mh": "mh",
    "mesh": "mh",
    "mesh terms": "mh",
    "mh:noexp": "mh:noexp",
    "mesh:noexp": "mh:noexp",
    "mesh terms:noexp": "mh:noexp",
    "majr": "majr",
    "mesh major topic": "majr",
    "majr:noexp": "majr:noexp",
    "sh": "sh",
    "mesh subheading": "sh",
    "nm": "nm",
    "supplementary concept": "nm",
    "pt": "pt",
    "publication type": "pt",
    "la": "la",
    "language": "la",
    "sb": "sb",
    "filter": "filter",
    "ta": "ta",
    "journal": "ta",
    "ad": "ad",
    "affiliation": "ad",
    "ot": "ot",
    "other term": "ot",
}
_MESH_FIELDS = frozenset({"mh", "mh:noexp", "majr", "majr:noexp", "sh", "nm"})
_WORD_FIELDS = frozenset({"ti", "tiab", "tw"})
_OPERATORS: dict[str, Operator] = {"AND": "AND", "OR": "OR", "NOT": "NOT"}
_CURLY_DOUBLE = "\u201c\u201d\u201e\u201f"
_CURLY_SINGLE = "\u2018\u2019\u201a\u201b"
_DELIMITERS = frozenset('()[]"&|' + _CURLY_DOUBLE)
_LINE_REFERENCE = re.compile(r"#[0-9]+")
_YEARS = re.compile(r"([12][0-9]{3}|3000)(?: ?: ?([12][0-9]{3}|3000))?")
# PubMed replaces these characters with a space (User Guide, "PubMed character conversions").
# Its own query translation does the same to parentheses and & inside quotation marks.
_SPACED = re.compile(r"[!#$%+;<>=?\\^_{}~&|()]")
_EDGE_PUNCTUATION = re.compile(r"(?<!\w)['.,/-]|['.,/-](?!\w)")
_NOT_WORD = re.compile(r"[^\w*]|_")
_SURNAME = re.compile(r"[^\W\d_]+(?:[ '-][^\W\d_]+)*")
_INITIALS = re.compile(r"[A-Za-z]{1,2}")
_AUTHOR_SUFFIXES = frozenset({"jr", "sr", "ii", "iv"})
_WOS_OPERATORS = frozenset({"and", "or", "not", "near", "same"})
_SCOPUS_OPERATORS = frozenset({"and", "or", "not"})


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Finding(_Frozen):
    """One lint result; ``start`` and ``end`` are zero-based offsets into the input."""

    code: FindingCode
    severity: Severity
    start: int
    end: int
    message: str


class TranslationNote(_Frozen):
    """Why a translated term needs a decision, a warning or a check by a person."""

    code: NoteCode
    kind: NoteKind
    number: int | None = None
    start: int
    end: int
    source: str
    message: str


class Translation(_Frozen):
    """One target query; ``query`` stays empty until no manual decision is left."""

    database: Database
    ready: bool
    query: str | None
    draft: str
    notes: list[TranslationNote]


class StrategyReport(_Frozen):
    """Lint findings, the explicit PubMed query, and both translations."""

    schema_version: Literal[1] = 1
    ok: bool
    findings: list[Finding]
    findings_omitted: int = 0
    pubmed: str | None = None
    translations: list[Translation] = []


@dataclass(frozen=True, slots=True)
class Term:
    """A search term; positions do not take part in equality."""

    text: str
    quoted: bool = False
    tag: str | None = None
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Group:
    """AND and OR hold two or more items; NOT holds exactly two."""

    operator: Operator
    items: tuple["Node", ...]
    depth: int = field(default=1, compare=False)


Node = Term | Group


@dataclass(slots=True)
class _Token:
    kind: Literal["(", ")", "word", "quoted", "tag"]
    text: str
    start: int
    end: int


@dataclass(slots=True)
class _Frame:
    start: int
    items: list[Node] = field(default_factory=list)
    operator: Operator | None = None
    pending: _Token | None = None
    seen: set[Operator] = field(default_factory=set)
    mixed: bool = False


class _StoppedError(ValueError):
    """Reading stopped early; the reason is already a finding."""


class _Parser:
    def __init__(self, query: str) -> None:
        self.query = query
        self.findings: list[Finding] = []
        self.stack = [_Frame(0)]
        self.run: list[_Token] = []

    def report(
        self, code: FindingCode, severity: Severity, start: int, end: int, message: str
    ) -> None:
        self.findings.append(
            Finding(code=code, severity=severity, start=start, end=end, message=message)
        )

    def parse(self) -> Node | None:
        """Return the tree, or None when nothing could be read; errors are in ``findings``."""
        try:
            for token in self.tokens():
                self.accept(token)
            self.flush()
            while len(self.stack) > 1:
                frame = self.stack[-1]
                self.report(
                    "UNBALANCED_PARENTHESES",
                    "error",
                    frame.start,
                    frame.start + 1,
                    "This parenthesis is never closed. PubMed ignores it, which can change "
                    "what the search means.",
                )
                self.close()
            return self.finish(self.stack[0])
        except _StoppedError:
            return None

    def tokens(self) -> Iterator[_Token]:
        query, position, length = self.query, 0, len(self.query)
        while position < length:
            character = query[position]
            if character.isspace():
                position += 1
            elif character in "()":
                yield _Token("(" if character == "(" else ")", character, position, position + 1)
                position += 1
            elif character == '"' or character in _CURLY_DOUBLE:
                end = position + 1
                while end < length and query[end] != '"' and query[end] not in _CURLY_DOUBLE:
                    end += 1
                if end == length:
                    self.report(
                        "UNBALANCED_QUOTES",
                        "error",
                        position,
                        position + 1,
                        "This quotation mark is never closed. The rest of the query was not read.",
                    )
                    raise _StoppedError
                if query[position] != '"' or query[end] != '"':
                    self.report(
                        "CURLY_QUOTES",
                        "warning",
                        position,
                        end + 1,
                        "Curly quotation marks were read as straight ones. Scopus can reject "
                        "curly ones, so the output uses straight marks.",
                    )
                yield _Token("quoted", query[position + 1 : end], position, end + 1)
                position = end + 1
            elif character == "[":
                end = query.find("]", position)
                if end == -1:
                    self.report(
                        "UNBALANCED_BRACKETS",
                        "error",
                        position,
                        position + 1,
                        "This field tag is never closed. The rest of the query was not read.",
                    )
                    raise _StoppedError
                yield _Token("tag", query[position + 1 : end], position, end + 1)
                position = end + 1
            elif character == "]":
                self.report(
                    "UNBALANCED_BRACKETS",
                    "error",
                    position,
                    position + 1,
                    "This bracket closes no field tag.",
                )
                position += 1
            elif character in "&|":
                end = position + 1
                while end < length and query[end] in "&|":
                    end += 1
                self.report(
                    "UNSUPPORTED_SYNTAX",
                    "error",
                    position,
                    end,
                    "PubMed reads & as AND and | as OR. Write the word instead.",
                )
                yield _Token("word", "AND" if character == "&" else "OR", position, end)
                position = end
            else:
                end = position + 1
                while end < length and not query[end].isspace() and query[end] not in _DELIMITERS:
                    end += 1
                yield _Token("word", query[position:end], position, end)
                position = end

    def accept(self, token: _Token) -> None:
        if token.kind == "(":
            self.flush()
            if len(self.stack) >= MAX_DEPTH:
                self.too_deep(token.start, token.end)
            self.stack.append(_Frame(token.start))
        elif token.kind == ")":
            self.flush()
            if len(self.stack) == 1:
                self.report(
                    "UNBALANCED_PARENTHESES",
                    "error",
                    token.start,
                    token.end,
                    "This parenthesis closes nothing.",
                )
            else:
                self.close(token.end)
        elif token.kind == "tag":
            self.tag(token)
        elif token.kind == "quoted":
            self.flush()
            self.run = [token]
        elif token.text.upper() in _OPERATORS:
            self.flush()
            self.operator(token)
        else:
            if self.run and self.run[-1].kind == "quoted":
                self.flush()
            self.run.append(token)

    def too_deep(self, start: int, end: int) -> None:
        self.report(
            "NESTING_TOO_DEEP",
            "error",
            start,
            end,
            f"The query nests more than {MAX_DEPTH} levels, counting each change of operator "
            "as a level. The rest was not read.",
        )
        raise _StoppedError

    def operator(self, token: _Token) -> None:
        name = token.text.upper()
        if token.text != name:
            self.report(
                "LOWERCASE_OPERATOR",
                "error",
                token.start,
                token.end,
                f"Write {name} in capitals, or put the phrase in quotation marks. PubMed runs "
                "a lowercase or/not as an operator but can read a lowercase and as a search word.",
            )
        frame = self.stack[-1]
        if not frame.items:
            self.report(
                "MISSING_TERM",
                "error",
                token.start,
                token.end,
                f"{name} has no term before it.",
            )
        elif frame.pending is not None:
            self.report(
                "MISSING_TERM",
                "error",
                token.start,
                token.end,
                f"{name} follows another operator. PubMed ignores it, so AND NOT finds records "
                "with both terms. In PubMed write NOT alone.",
            )
        else:
            frame.pending = token

    def flush(self) -> None:
        """An unfinished run of words ended without a field tag."""
        if self.run:
            self.term(None)

    def tag(self, token: _Token) -> None:
        if not self.run:
            self.report(
                "FIELD_PLACEMENT",
                "error",
                token.start,
                token.end,
                "A field tag must follow one term. PubMed ignores a tag after a parenthesis or "
                "another tag, so tag each term.",
            )
            return
        self.term(token)

    def term(self, tag: _Token | None) -> None:
        run, self.run = self.run, []
        start, end = run[0].start, tag.end if tag else run[-1].end
        text = " ".join(" ".join(token.text for token in run).split())
        quoted = run[0].kind == "quoted"
        if any(character in _CURLY_SINGLE for character in text):
            text = re.sub(f"[{_CURLY_SINGLE}]", "'", text)
            self.report(
                "CURLY_QUOTES",
                "warning",
                start,
                end,
                "Curly apostrophes were read as straight ones.",
            )
        name: str | None = None
        if tag is not None:
            # PubMed ignores outer spaces, except in tags with a colon. Any other extra space
            # makes it run a different search, so it is not repaired here.
            alias = tag.text.lower() if ":" in tag.text else tag.text.lower().strip()
            name = FIELD_TAGS.get(alias)
            if name is None:
                self.unknown_field(tag, alias)
                self.operand(Term(text, quoted, None, start, end), start, end)
                return
        if name == "dp":
            text = self.years(text, quoted, start, end)
            quoted = False
        else:
            self.check_text(text, quoted, name, run, start, end)
        self.operand(Term(text, quoted, name, start, end), start, end)

    def unknown_field(self, tag: _Token, alias: str) -> None:
        compact = re.sub(r" ?([/:]) ?", r"\1", " ".join(alias.split()))
        if compact in FIELD_TAGS:
            message = (
                f"Extra spaces in a field tag can change what PubMed searches. Write "
                f"[{FIELD_TAGS[compact]}]."
            )
        elif compact in {"ab", "abstract"}:
            message = (
                "PubMed has no abstract-only field and runs this term in All Fields. Use [tiab]."
            )
        else:
            message = (
                "This field tag is not supported here. PubMed runs a term with a tag it does "
                "not know in All Fields."
            )
        self.report("UNKNOWN_FIELD", "error", tag.start, tag.end, message)

    def years(self, text: str, quoted: bool, start: int, end: int) -> str:
        match = _YEARS.fullmatch(text)
        if match is None or (quoted and match[2]) or (match[2] and match[1] > match[2]):
            self.report(
                "UNSUPPORTED_DATE",
                "error",
                start,
                end,
                "Use one year or an ascending range of years, such as 2019[dp] or "
                "2019:2022[dp]. Web of Science and Scopus search publication dates by year.",
            )
            return text
        return f"{match[1]}:{match[2]}" if match[2] else match[1]

    def check_text(
        self,
        text: str,
        quoted: bool,
        name: str | None,
        run: list[_Token],
        start: int,
        end: int,
    ) -> None:
        if not quoted and any(_LINE_REFERENCE.fullmatch(token.text) for token in run):
            self.report(
                "LINE_REFERENCE",
                "error",
                start,
                end,
                "This refers to a line of a PubMed search history, which this tool cannot see. "
                "Paste the text of that line in parentheses.",
            )
            return
        if not any(character.isalnum() for character in text):
            self.report("MISSING_TERM", "error", start, end, "This term has no letters or numbers.")
            return
        if quoted and ("[" in text or "]" in text):
            self.report(
                "UNSUPPORTED_SYNTAX",
                "error",
                start,
                end,
                "PubMed finds nothing when a quoted term contains a square bracket. Remove it.",
            )
            return
        if not quoted and ":" in text and name in {*_WORD_FIELDS, "all", "au", None}:
            self.report(
                "UNSUPPORTED_SYNTAX",
                "error",
                start,
                end,
                "PubMed reads a colon outside quotation marks as a range. Only years with [dp] "
                "can be a range here.",
            )
            return
        # Leading punctuation does not count: PubMed turns it into a space before it checks.
        stem = " ".join(_NOT_WORD.sub(" ", text).split()).find("*")
        if 0 <= stem < MIN_TRUNCATION_STEM:
            self.report(
                "TRUNCATION_TOO_SHORT",
                "error",
                start,
                end,
                f"PubMed needs at least {MIN_TRUNCATION_STEM} characters before the first *. "
                "With fewer it drops the *.",
            )
        if name is None or (name == "all" and not quoted and stem == -1):
            self.report(
                "UNTAGGED_TERM",
                "warning",
                start,
                end,
                "PubMed searches this in All Fields. Add a field tag."
                if quoted or stem != -1
                else "PubMed expands this with automatic term mapping, which changes over time, "
                "so the search cannot be repeated exactly. Add a field tag such as [tiab].",
            )
        elif name in _WORD_FIELDS and not quoted and " " in text:
            self.report(
                "UNQUOTED_PHRASE",
                "warning",
                start,
                end,
                "PubMed tries this as a phrase and splits it when the phrase is not in its "
                "index. The translations search the phrase. Add quotation marks if you mean it.",
            )
        if name in {*_WORD_FIELDS, "all", None} and _SPACED.search(text):
            self.report(
                "SPECIAL_CHARACTER",
                "warning",
                start,
                end,
                "PubMed replaces a special character in this term with a space. The "
                "translations do the same, because ? and $ are wildcards in Web of Science.",
            )

    def operand(self, node: Node, start: int, end: int) -> None:
        frame = self.stack[-1]
        if not frame.items:
            frame.items.append(node)
            return
        if frame.pending is None:
            operator: Operator = "AND"
            position = (start, end)
            self.report(
                "MISSING_OPERATOR",
                "warning",
                *position,
                "There is no operator before this. PubMed uses AND, and the output says so.",
            )
        else:
            operator = _OPERATORS[frame.pending.text.upper()]
            position = (frame.pending.start, frame.pending.end)
        frame.pending = None
        frame.seen.add(operator)
        if not frame.mixed and "OR" in frame.seen and len(frame.seen) > 1:
            frame.mixed = True
            self.report(
                "MIXED_OPERATORS",
                "warning",
                *position,
                "OR is mixed with another operator without parentheses. PubMed reads from left "
                "to right; other databases do not. The output has parentheses that keep the "
                "PubMed meaning. Check that it is the meaning you want.",
            )
        if frame.operator is not None and (operator != frame.operator or operator == "NOT"):
            frame.items = [self.group(frame.operator, frame.items, *position)]
        frame.operator = operator
        frame.items.append(node)

    def group(self, operator: Operator, items: list[Node], start: int, end: int) -> Group:
        depth = 1 + max(item.depth if isinstance(item, Group) else 0 for item in items)
        if depth >= MAX_DEPTH:
            self.too_deep(start, end)
        if operator == "OR":
            self.duplicates(items)
        return Group(operator, tuple(items), depth)

    def duplicates(self, items: list[Node]) -> None:
        seen: set[tuple[str | None, str, bool]] = set()
        for item in items:
            if isinstance(item, Term):
                exact = item.quoted and item.tag not in _WORD_FIELDS
                key = (item.tag, item.text.casefold(), exact)
                if key in seen:
                    self.report(
                        "DUPLICATE_TERM",
                        "warning",
                        item.start,
                        item.end,
                        "This term is already in the same OR group.",
                    )
                seen.add(key)

    def finish(self, frame: _Frame) -> Node | None:
        if frame.pending is not None:
            self.report(
                "MISSING_TERM",
                "error",
                frame.pending.start,
                frame.pending.end,
                f"{frame.pending.text.upper()} has no term after it.",
            )
        if frame.operator is None:
            return frame.items[0] if frame.items else None
        return self.group(frame.operator, frame.items, frame.start, frame.start + 1)

    def close(self, end: int | None = None) -> None:
        frame = self.stack[-1]
        node = self.finish(frame)
        self.stack.pop()
        end = frame.start + 1 if end is None else end
        if node is None:
            self.report(
                "EMPTY_GROUP", "error", frame.start, end, "These parentheses contain no term."
            )
            self.stack[-1].pending = None
        else:
            self.operand(node, frame.start, end)


def _invalid_characters(query: str) -> list[Finding]:
    findings: list[Finding] = []
    for position, character in enumerate(query):
        if character.isspace() or unicodedata.category(character) not in {"Cc", "Cf", "Cs", "Co"}:
            continue
        if findings and findings[-1].end == position:
            findings[-1] = findings[-1].model_copy(update={"end": position + 1})
            continue
        findings.append(
            Finding(
                code="INVALID_CHARACTER",
                severity="error",
                start=position,
                end=position + 1,
                message=f"Remove the invisible or control character U+{ord(character):04X}.",
            )
        )
    return findings


def parse_pubmed(query: str) -> tuple[Node | None, list[Finding]]:
    """Read a PubMed query left to right; the tree is None if any finding is an error."""
    if len(query) > MAX_QUERY_CHARACTERS:
        message = f"The query is longer than {MAX_QUERY_CHARACTERS} characters."
        return None, [
            Finding(
                code="QUERY_TOO_LONG",
                severity="error",
                start=MAX_QUERY_CHARACTERS,
                end=len(query),
                message=message,
            )
        ]
    if not query.strip():
        return None, [
            Finding(
                code="QUERY_EMPTY", severity="error", start=0, end=0, message="The query is empty."
            )
        ]
    parser = _Parser(query)
    tree = parser.parse()
    findings = sorted(
        [*_invalid_characters(query), *parser.findings],
        key=lambda finding: (finding.start, finding.end, finding.code),
    )
    if any(finding.severity == "error" for finding in findings):
        tree = None
    return tree, findings


def to_pubmed(node: Node) -> str:
    """Write a tree as PubMed syntax with parentheses around every nested group."""
    if isinstance(node, Term):
        text = f'"{node.text}"' if node.quoted else node.text
        return f"{text}[{node.tag}]" if node.tag else text
    return f" {node.operator} ".join(
        f"({to_pubmed(item)})" if isinstance(item, Group) else to_pubmed(item)
        for item in node.items
    )


class _Translator:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.wos = database == "web_of_science"
        self.notes: list[TranslationNote] = []
        self.decisions = 0

    def note(self, term: Term, code: NoteCode, kind: NoteKind, message: str) -> None:
        self.notes.append(
            TranslationNote(
                code=code,
                kind=kind,
                number=self.decisions if kind == "manual" else None,
                start=term.start,
                end=term.end,
                source=to_pubmed(term),
                message=message,
            )
        )

    def manual(self, term: Term, code: NoteCode, message: str) -> str:
        self.decisions += 1
        self.note(term, code, "manual", message)
        return f"<<MANUAL {self.decisions}: {to_pubmed(term)}>>"

    def render(self, node: Node) -> str:
        if isinstance(node, Term):
            return self.term(node, combined=False)
        combined = node.operator != "OR" and not _only_years(node)
        operator = "AND NOT" if node.operator == "NOT" and not self.wos else node.operator
        return f" {operator} ".join(
            f"({self.render(item)})" if isinstance(item, Group) else self.term(item, combined)
            for item in node.items
        )

    def term(self, term: Term, combined: bool) -> str:
        if term.tag == "dp":
            return self.year(term, combined)
        if term.tag == "au":
            return self.author(term)
        if term.tag in _MESH_FIELDS:
            return self.manual(
                term,
                "MESH_NO_EQUIVALENT",
                "This searches headings that MEDLINE indexers assign. "
                + ("Web of Science" if self.wos else "Scopus")
                + " has no equivalent field. Replace it with free-text synonyms, or leave it "
                "out and report that.",
            )
        if term.tag in {None, "all"}:
            return self.manual(
                term,
                "UNFIELDED_TERM",
                "PubMed searches this in All Fields. The all-fields search of the target "
                "covers other fields. Choose a field in the PubMed query first.",
            )
        if term.tag not in _WORD_FIELDS:
            return self.manual(
                term,
                "FIELD_NO_EQUIVALENT",
                f"[{term.tag}] is a PubMed field that this tool does not translate. Use a "
                "filter of the target database, or leave it out and report that.",
            )
        text = _target_text(term.text)
        if text is None:
            return self.manual(
                term,
                "TRUNCATION_NOT_ACCEPTED",
                f"The target needs at least {MIN_TARGET_STEM} characters before * in each word. "
                "List the word forms you want instead.",
            )
        if self.wos and "*" in term.text and not _is_latin(term.text):
            return self.manual(
                term,
                "TRUNCATION_NOT_ACCEPTED",
                "Web of Science supports * only for languages that use the Latin alphabet. List "
                "the word forms you want instead.",
            )
        if term.tag == "ti":
            return f"TI=({text})" if self.wos else f"TITLE({text})"
        if term.tag == "tiab":
            if self.wos:
                return f"(TI=({text}) OR AB=({text}) OR AK=({text}))"
            return f"(TITLE-ABS({text}) OR AUTHKEY({text}))"
        self.note(
            term,
            "FIELD_DIFFERS",
            "approximate",
            "[tw] also searches MeSH terms, publication types and substance names. "
            + (
                "TS= has none of these and adds Keywords Plus."
                if self.wos
                else "TITLE-ABS-KEY has other index terms instead."
            ),
        )
        return f"TS=({text})" if self.wos else f"TITLE-ABS-KEY({text})"

    def year(self, term: Term, combined: bool) -> str:
        first, _, last = term.text.partition(":")
        open_end = bool(last) and int(last) >= OPEN_END_YEAR
        if self.wos and open_end:
            return self.manual(
                term,
                "OPEN_END_YEAR",
                "Web of Science documents only ranges between two real years. Replace the last "
                "year with the year of your search.",
            )
        if self.wos and not combined:
            return self.manual(
                term,
                "YEAR_NOT_COMBINED",
                "Web of Science requires PY= to be combined with another field by AND or NOT. "
                "Join the year to the rest of the query that way.",
            )
        self.note(
            term,
            "YEAR_MEANING",
            "check",
            "PubMed matches the print or the electronic date. "
            + (
                "PY= matches the final or the early-access year."
                if self.wos
                else "PUBYEAR is one year per record."
            )
            + " Records near the limits can differ.",
        )
        if self.wos:
            return f"PY=({first}-{last})" if last else f"PY=({first})"
        if not last:
            return f"PUBYEAR = {first}"
        after = f"PUBYEAR > {int(first) - 1}"
        return after if open_end else f"({after} AND PUBYEAR < {int(last) + 1})"

    def author(self, term: Term) -> str:
        name = _author_name(term.text)
        if name is None or (term.quoted and not name[1]):
            return self.manual(
                term,
                "AUTHOR_FORM",
                "Only a last name, or a last name with initials written together, is translated. "
                "Put a comma after a last name of several words, such as van der Berg, A[au].",
            )
        last, initials = name
        operators = _WOS_OPERATORS if self.wos else _SCOPUS_OPERATORS
        reserved = {word for word in last.split() if word.lower() in operators}
        if not self.wos and (term.quoted or len(initials) > 1 or reserved):
            return self.manual(
                term,
                "AUTHOR_FORM",
                "For Scopus only an unquoted last name with one initial or none is translated, "
                "and and/or/not cannot be part of the name. Use the Scopus author search.",
            )
        if self.wos and initials and not term.quoted and not _is_latin(last):
            return self.manual(
                term,
                "AUTHOR_FORM",
                "This needs * after the initials, which Web of Science supports only for the "
                "Latin alphabet. Use the author search.",
            )
        self.note(
            term,
            "AUTHOR_VARIANTS",
            "check",
            "Databases store author names differently. Compare the results by hand.",
        )
        if not self.wos:
            return f"AUTHOR-NAME({last}, {initials})" if initials else f"AUTHLASTNAME({last})"
        if term.quoted:
            return f'AU=("{last} {initials}")'
        last = " ".join(f'"{word}"' if word in reserved else word for word in last.split())
        return f"AU=({last} {initials}*)" if initials else f"AU=({last})"


def _only_years(node: Node) -> bool:
    if isinstance(node, Term):
        return node.tag == "dp"
    return all(_only_years(item) for item in node.items)


def _is_latin(text: str) -> bool:
    return all(
        unicodedata.name(character, "").startswith("LATIN ")
        for character in text
        if character.isalpha()
    )


def _author_name(text: str) -> tuple[str, str] | None:
    """Split ``last initials`` or ``last, initials``; return None if the split is a guess."""
    text = _SPACED.sub(" ", text)
    if "," in text:
        last, _, initials = (_clean(part) for part in text.partition(","))
        if not initials:
            return None
    else:
        words = _clean(text).split()
        if not words or len(words) > 2 or len(words[0]) < 2:
            return None
        last, initials = words[0], words[1] if len(words) == 2 else ""
    if not _SURNAME.fullmatch(last) or initials.lower() in _AUTHOR_SUFFIXES:
        return None
    if initials and not _INITIALS.fullmatch(initials):
        return None
    return last, initials


def _clean(text: str) -> str:
    """Apply PubMed's own character conversions, which the target would not apply."""
    return " ".join(_EDGE_PUNCTUATION.sub(" ", _SPACED.sub(" ", text)).split())


def _target_text(text: str) -> str | None:
    """Quote a term, or return None if a truncated word is too short for the target."""
    text = _clean(text)
    for word in re.findall(r"[\w*]+", text):
        if "*" in word and word.index("*") < MIN_TARGET_STEM:
            return None
    return text if "*" in text and re.fullmatch(r"[\w*]+", text) else f'"{text}"'


def translate(node: Node, database: Database) -> Translation:
    """Translate a parsed query; unresolved terms stay visible in ``draft``."""
    translator = _Translator(database)
    draft = translator.render(node)
    ready = translator.decisions == 0
    return Translation(
        database=database,
        ready=ready,
        query=draft if ready else None,
        draft=draft,
        notes=translator.notes,
    )


def check_search_strategy(query: str) -> StrategyReport:
    """Lint one PubMed query; translate it to both databases when it has no errors."""
    tree, findings = parse_pubmed(query)
    if len(findings) > MAX_FINDINGS:
        errors_first = sorted(findings, key=lambda finding: finding.severity != "error")
        kept = sorted(errors_first[:MAX_FINDINGS], key=lambda finding: finding.start)
    else:
        kept = findings
    omitted = len(findings) - len(kept)
    if tree is None:
        return StrategyReport(ok=False, findings=kept, findings_omitted=omitted)
    return StrategyReport(
        ok=True,
        findings=kept,
        findings_omitted=omitted,
        pubmed=to_pubmed(tree),
        translations=[translate(tree, "web_of_science"), translate(tree, "scopus")],
    )

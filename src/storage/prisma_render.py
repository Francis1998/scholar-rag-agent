"""Deterministic PRISMA 2020 flow renderings: standalone SVG, Mermaid, Markdown, JSON and CSV.

Every rendering is derived from one validated :class:`~storage.prisma_flow.PrismaFlow`. All
text is escaped for its target (XML, Mermaid entity codes, Markdown backslash escapes), the
SVG uses generic system fonts and no scripts, styles or external resources, and each output
names the exact collection revision and the flow digest. User-supplied counts carry a
double dagger and derived pass-through counts a dagger in every rendering. The CSV follows
the PRISMA2020 R package's template (MIT License; Haddaway et al., Campbell Systematic
Reviews 2022) so it opens in its Shiny app.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from xml.sax.saxutils import escape

from pydantic import BaseModel, ConfigDict

from storage.paper_collections import CollectionError, CollectionId, Revision
from storage.paper_screening import ScreeningDownload, SQLitePaperScreening
from storage.prisma_flow import (
    MAX_FLOW_BYTES,
    REASONS_DIFFER,
    PrismaCount,
    PrismaFlow,
    PrismaOverrides,
    PrismaSource,
    ReasonGroup,
    build_prisma_flow,
    read_prisma_inputs,
)

PrismaFormat = Literal["json", "markdown", "svg", "mermaid", "csv"]
MEDIA_TYPES: dict[str, str] = {
    "json": "application/json",
    "markdown": "text/markdown; charset=utf-8",
    "svg": "image/svg+xml",
    "mermaid": "text/plain; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
}
EXTENSIONS = {"json": "json", "markdown": "md", "svg": "svg", "mermaid": "mmd", "csv": "csv"}
DERIVED_MARK = "\u2020"
USER_MARK = "\u2021"
MAX_LISTED = 8
_DISPLAY_UNSAFE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069"
    "\ud800-\udfff\ufffe\uffff]"
)
_WHITESPACE = re.compile(r"\s+")
_LEGEND = (
    f"Solid border: recorded in this repository. {DERIVED_MARK} Derived from other boxes: "
    "one screening stage is recorded, so full-text counts pass through unless supplied. "
    f"{USER_MARK} Supplied by the user, not read from stored records."
)


def display_text(value: str, limit: int = 160) -> str:
    """One line of visible text: controls, bidi overrides and lone surrogates become U+FFFD."""
    text = _WHITESPACE.sub(" ", _DISPLAY_UNSAFE.sub("\ufffd", value)).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def _mark(count: PrismaCount) -> str:
    return {"derived": DERIVED_MARK, "user_supplied": USER_MARK}.get(count.basis, "")


def _n(count: PrismaCount) -> str:
    if count.count is None:
        return "(withheld: blind mode is on)"
    return f"(n = {count.count}){_mark(count)}"


def _source_mark(source: PrismaSource) -> str:
    user = "user_supplied" in (source.label_basis, source.kind_basis, source.records_basis)
    return USER_MARK if user else ""


def _reason_label(group: ReasonGroup) -> str:
    return REASONS_DIFFER if group.reason is None else group.reason


def _listed(groups: Sequence[ReasonGroup], mark: str = "") -> list[str]:
    lines = [
        f"{display_text(_reason_label(group), 90)} (n = {group.count}){mark}"
        for group in groups[:MAX_LISTED]
    ]
    rest = groups[MAX_LISTED:]
    if rest:
        lines.append(
            f"{len(rest)} more reasons (n = {sum(group.count for group in rest)}){mark}; "
            "see the JSON or Markdown download"
        )
    return lines


def _source_lines(flow: PrismaFlow, kind: str) -> list[str]:
    sources = [source for source in flow.sources if source.kind == kind]
    lines = [
        f"{display_text(source.label, 90)} (n = {source.records}){_source_mark(source)}"
        for source in sources[:MAX_LISTED]
    ]
    rest = sources[MAX_LISTED:]
    if rest:
        mark = USER_MARK if any(_source_mark(source) for source in rest) else ""
        lines.append(
            f"{len(rest)} more sources (n = {sum(source.records for source in rest)}){mark}; "
            "see the JSON or Markdown download"
        )
    return lines


def total_marks(flow: PrismaFlow) -> dict[str, str]:
    """A kind's total is user-supplied when any of its records or any reclassification is."""
    moved = any(source.kind_basis == "user_supplied" for source in flow.sources)
    return {
        kind: USER_MARK
        if moved
        or any(
            source.kind == kind and source.records_basis == "user_supplied"
            for source in flow.sources
        )
        else ""
        for kind in ("database", "register")
    }


@dataclass(frozen=True)
class _Content:
    """A box's text: (text, indent level) lines and how its border is drawn."""

    key: str
    lines: tuple[tuple[str, int], ...]
    style: Literal["recorded", "derived", "withheld", "awaiting"] = "recorded"


def _style(*counts: PrismaCount) -> Literal["recorded", "derived", "withheld"]:
    if any(count.basis == "withheld" for count in counts):
        return "withheld"
    return "derived" if all(count.basis == "derived" for count in counts) else "recorded"


def _boxes(flow: PrismaFlow) -> dict[str, _Content]:
    """The PRISMA 2020 boxes in template wording, shared by the SVG and Mermaid renderers."""
    identified_mark = _mark(flow.identified)
    totals = total_marks(flow)
    boxes = {
        "identified": _Content(
            "identified",
            (
                (f"Records identified from:{identified_mark}", 0),
                (f"Databases (n = {flow.databases}){totals['database']}", 1),
                *((line, 2) for line in _source_lines(flow, "database")),
                (f"Registers (n = {flow.registers}){totals['register']}", 1),
                *((line, 2) for line in _source_lines(flow, "register")),
            ),
        ),
        "removed": _Content(
            "removed",
            (
                ("Records removed before screening:", 0),
                (f"Duplicate records removed {_n(flow.duplicates_removed)}", 1),
                (
                    "Records marked as ineligible by automation tools "
                    f"{_n(flow.automation_excluded)}",
                    1,
                ),
                (f"Records removed for other reasons {_n(flow.other_removed)}", 1),
            ),
        ),
        "screened": _Content(
            "screened",
            ((f"Records screened {_n(flow.records_screened)}", 0),),
            _style(flow.records_screened),
        ),
        "excluded": _Content(
            "excluded",
            (
                (f"Records excluded {_n(flow.records_excluded)}", 0),
                *((line, 1) for line in _listed(flow.records_excluded_reasons)),
            ),
            _style(flow.records_excluded),
        ),
        "sought": _Content(
            "sought",
            ((f"Reports sought for retrieval {_n(flow.reports_sought)}", 0),),
            _style(flow.reports_sought),
        ),
        "not_retrieved": _Content(
            "not_retrieved",
            ((f"Reports not retrieved {_n(flow.reports_not_retrieved)}", 0),),
            _style(flow.reports_not_retrieved),
        ),
        "assessed": _Content(
            "assessed",
            ((f"Reports assessed for eligibility {_n(flow.reports_assessed)}", 0),),
            _style(flow.reports_assessed),
        ),
        "reports_excluded": _Content(
            "reports_excluded",
            (
                (f"Reports excluded {_n(flow.reports_excluded)}", 0),
                *((line, 1) for line in _listed(flow.reports_excluded_reasons, USER_MARK)),
            ),
            _style(flow.reports_excluded),
        ),
        "included": _Content(
            "included",
            (
                (f"Studies included in review {_n(flow.studies_included)}", 0),
                (f"Reports of included studies {_n(flow.reports_included)}", 0),
            ),
            _style(flow.studies_included, flow.reports_included),
        ),
    }
    if flow.records_awaiting.count:
        breakdown = ", ".join(
            f"{status.replace('_', ' ')} {count}"
            for status, count in flow.awaiting_breakdown.items()
        )
        boxes["awaiting"] = _Content(
            "awaiting",
            (
                (f"Records awaiting a screening decision {_n(flow.records_awaiting)}", 0),
                (f"Not part of the PRISMA template: {breakdown}", 1),
            ),
            "awaiting",
        )
    return boxes


_ORDER = (
    "identified",
    "removed",
    "screened",
    "excluded",
    "awaiting",
    "sought",
    "not_retrieved",
    "assessed",
    "reports_excluded",
    "included",
)
_WIDTH = 1000
_MAIN_X, _MAIN_W = 72, 400
_SIDE_X, _SIDE_W = 528, 452
_PAD, _INDENT, _ROW_GAP, _STACK_GAP = 10, 14, 40, 12
_SIZES = (13, 12, 12)
_LINE = 17
_WIDE_ASCII = frozenset("mwMW@%&")


def _glyph_em(character: str) -> float:
    """A width at or above Arial/Helvetica's for each class, so no font metrics are needed.

    Wide and full-width glyphs (CJK, most emoji) take a full em; anything unknown is wide.
    """
    if unicodedata.combining(character):
        return 0.0
    if unicodedata.east_asian_width(character) in ("W", "F"):
        return 1.0
    if character == " ":
        return 0.3
    if character in _WIDE_ASCII:
        return 0.95
    if character.isascii():
        return 0.78 if character.isupper() else 0.6
    return 0.85


def _em(text: str) -> float:
    return sum(_glyph_em(character) for character in text)


def _wrap(text: str, limit: float) -> list[str]:
    """Greedy word wrap within ``limit`` em; overlong words break between characters."""
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if _em(candidate) <= limit:
            current = candidate
            continue
        if current:
            lines.append(current)
        while _em(word) > limit:
            width, cut = 0.0, 0
            for character in word:
                width += _glyph_em(character)
                if width > limit:
                    break
                cut += 1
            lines.append(word[: max(cut, 1)])
            word = word[max(cut, 1) :]
        current = word
    if current or not lines:
        lines.append(current)
    return lines


_INK, _MUTED = "#111827", "#6b7280"
_DASHES = {"derived": ' stroke-dasharray="6 4"', "withheld": ' stroke-dasharray="2 3"'}
_DASHES["awaiting"] = _DASHES["withheld"]


def _xml(text: str) -> str:
    return escape(_DISPLAY_UNSAFE.sub("\ufffd", text), {'"': "&quot;", "'": "&apos;"})


@dataclass(frozen=True)
class _Placed:
    content: _Content
    x: int
    y: int
    width: int
    lines: tuple[tuple[str, int, int], ...]

    @property
    def height(self) -> int:
        return 2 * _PAD + _LINE * len(self.lines) - 3

    @property
    def middle(self) -> int:
        return self.y + self.height // 2


def _wrapped(content: _Content, width: int) -> tuple[tuple[str, int, int], ...]:
    """(text, x offset, font size) lines; continuation lines hang one extra indent."""
    lines = []
    for text, level in content.lines:
        size = _SIZES[min(level, len(_SIZES) - 1)]
        indent = level * _INDENT
        parts = _wrap(text, (width - 2 * _PAD - indent - _INDENT) / size)
        for index, part in enumerate(parts):
            lines.append((part, indent + (_INDENT if index else 0), size))
    return tuple(lines)


def _place(content: _Content, x: int, width: int) -> _Placed:
    return _Placed(content, x, 0, width, _wrapped(content, width))


def _box_svg(box: _Placed) -> list[str]:
    stroke = _MUTED if box.content.style in ("withheld", "awaiting") else _INK
    ink = _MUTED if box.content.style == "withheld" else _INK
    parts = [
        f'<g id="prisma-{box.content.key.replace("_", "-")}">',
        f'<rect x="{box.x}" y="{box.y}" width="{box.width}" height="{box.height}" rx="3" '
        f'fill="#ffffff" stroke="{stroke}" stroke-width="1.3"'
        f"{_DASHES.get(box.content.style, '')}/>",
    ]
    for index, (text, offset, size) in enumerate(box.lines):
        y = box.y + _PAD + 11 + index * _LINE
        parts.append(
            f'<text x="{box.x + _PAD + offset}" y="{y}" font-size="{size}" fill="{ink}">'
            f"{_xml(text)}</text>"
        )
    parts.append("</g>")
    return parts


def _arrow(path: str) -> str:
    return (
        f'<path d="{path}" fill="none" stroke="{_INK}" stroke-width="1.3" '
        'marker-end="url(#prisma-arrow)"/>'
    )


def _phase(label: str, top: int, bottom: int) -> list[str]:
    middle = (top + bottom) // 2
    return [
        f'<rect x="20" y="{top}" width="36" height="{bottom - top}" rx="6" fill="#c9daf8" '
        f'stroke="{_INK}" stroke-width="1"/>',
        f'<text x="38" y="{middle}" font-size="14" font-weight="bold" fill="{_INK}" '
        f'text-anchor="middle" dominant-baseline="middle" transform="rotate(-90 38 {middle})">'
        f"{label}</text>",
    ]


def render_svg(flow: PrismaFlow, *, standalone: bool = True) -> str:
    """A PRISMA 2020-shaped diagram: phases, main and side boxes, arrows, legend, digest."""
    flow = flow.validated()
    boxes = _boxes(flow)
    # A one-row phase must still fit its rotated 14px bold label.
    rows = (
        ("Identification", "identified", ("removed",), 154),
        ("Screening", "screened", ("excluded", "awaiting"), 0),
        ("Screening", "sought", ("not_retrieved",), 0),
        ("Screening", "assessed", ("reports_excluded",), 0),
        ("Included", "included", (), 96),
    )
    body: list[str] = []
    arrows: list[str] = []
    spans: dict[str, list[int]] = {}
    y = 74
    previous: _Placed | None = None
    for phase, main_key, side_keys, minimum in rows:
        main = _place(boxes[main_key], _MAIN_X, _MAIN_W)
        sides = [_place(boxes[key], _SIDE_X, _SIDE_W) for key in side_keys if key in boxes]
        stack = sum(side.height for side in sides) + _STACK_GAP * max(len(sides) - 1, 0)
        height = max(main.height, stack, minimum)
        main = _Placed(
            main.content, main.x, y + (height - main.height) // 2, main.width, main.lines
        )
        top = y + (height - stack) // 2
        for side in sides:
            placed = _Placed(side.content, side.x, top, side.width, side.lines)
            body += _box_svg(placed)
            top += placed.height + _STACK_GAP
            # Awaiting members never reached "Records screened": a status note, not a branch.
            if side.content.key == "awaiting":
                continue
            elbow = _MAIN_X + _MAIN_W + 28
            start = placed.middle if abs(placed.middle - main.middle) <= 2 else main.middle
            arrows.append(
                _arrow(f"M{_MAIN_X + _MAIN_W} {start} H{elbow} V{placed.middle} H{_SIDE_X - 2}")
            )
        body += _box_svg(main)
        if previous is not None:
            center = _MAIN_X + _MAIN_W // 2
            arrows.append(_arrow(f"M{center} {previous.y + previous.height} V{main.y - 2}"))
        span = spans.setdefault(phase, [y, y + height])
        span[1] = y + height
        previous = main
        y += height + _ROW_GAP
    phases = [part for name, (top, bottom) in spans.items() for part in _phase(name, top, bottom)]
    footer = [_LEGEND]
    if flow.screening_withheld:
        footer.append(
            "Withheld (dotted): blind mode is on, so no reviewer decision, conflict or "
            "resolution is shown."
        )
    if flow.records_awaiting.count:
        footer.append(
            "Dotted side box: records still awaiting a resolved screening decision "
            "(not part of the PRISMA template); screening is incomplete."
        )
    footer += [
        f"Collection: {display_text(flow.collection_name, 100)} | {flow.collection_id} | "
        f"revision {flow.collection_revision}",
        f"Flow data SHA-256: {flow.flow_sha256}",
        flow.citation,
    ]
    footer_lines = [line for text in footer for line in _wrap(text, (_WIDTH - 40) / 11)]
    y -= _ROW_GAP - 24
    footer_svg = [
        f'<text x="20" y="{y + index * 15}" font-size="11" fill="#374151">{_xml(line)}</text>'
        for index, line in enumerate(footer_lines)
    ]
    height = y + 15 * len(footer_lines) + 10
    title = f"PRISMA 2020 flow diagram: {display_text(flow.collection_name, 100)}"
    # role="img" hides the text elements from screen readers, so the description has them all.
    contents = " ".join(
        " ".join(text for text, _ in boxes[key].lines) + "." for key in _ORDER if key in boxes
    )
    description = (
        f"{flow.template}. Collection {flow.collection_id}, revision "
        f"{flow.collection_revision}; flow data SHA-256 {flow.flow_sha256}. {contents} {_LEGEND}"
    )
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>' if standalone else "",
        '<svg xmlns="http://www.w3.org/2000/svg" '
        + (f'width="{_WIDTH}" height="{height}" ' if standalone else 'width="100%" ')
        + f'viewBox="0 0 {_WIDTH} {height}" role="img" '
        'aria-labelledby="prisma-flow-title prisma-flow-desc" '
        'font-family="Arial, Helvetica, sans-serif">',
        f'<title id="prisma-flow-title">{_xml(title)}</title>',
        f'<desc id="prisma-flow-desc">{_xml(description)}</desc>',
        '<defs><marker id="prisma-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0 0L10 5L0 10z" fill="{_INK}"/></marker></defs>',
        f'<rect width="{_WIDTH}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{_MAIN_X}" y="20" width="{_SIDE_X + _SIDE_W - _MAIN_X}" height="34" rx="3" '
        f'fill="#ffe699" stroke="{_INK}" stroke-width="1.3"/>',
        f'<text x="{(_MAIN_X + _SIDE_X + _SIDE_W) // 2}" y="42" font-size="14" '
        f'font-weight="bold" fill="{_INK}" text-anchor="middle">'
        "Identification of new studies via databases and registers</text>",
        *phases,
        *body,
        *arrows,
        *footer_svg,
        "</svg>",
    ]
    return "\n".join(part for part in parts if part) + "\n"


_MERMAID_UNSAFE = re.compile(r"[^\w ,.:()=+/'-]")
_MERMAID_EDGES = (
    ("identified", "-->", "removed"),
    ("identified", "-->", "screened"),
    ("screened", "-->", "excluded"),
    ("screened", "-->", "sought"),
    ("sought", "-->", "not_retrieved"),
    ("sought", "-->", "assessed"),
    ("assessed", "-->", "reports_excluded"),
    ("assessed", "-->", "included"),
)
_MERMAID_PHASES = (
    ("identification_phase", "Identification", ("identified", "removed")),
    (
        "screening_phase",
        "Screening",
        (
            "screened",
            "excluded",
            "awaiting",
            "sought",
            "not_retrieved",
            "assessed",
            "reports_excluded",
        ),
    ),
    ("included_phase", "Included", ("included",)),
)


def _mermaid_text(text: str) -> str:
    """Mermaid entity codes for everything but word characters and plain punctuation."""
    clean = _DISPLAY_UNSAFE.sub("\ufffd", text)
    return _MERMAID_UNSAFE.sub(lambda match: f"#{ord(match.group())};", clean)


def render_mermaid(flow: PrismaFlow) -> str:
    """A Mermaid flowchart with the same boxes, wording and marks as the SVG."""
    flow = flow.validated()
    boxes = _boxes(flow)
    lines = [
        "%% PRISMA 2020 flow diagram generated offline by scholar-rag-agent",
        f"%% collection {flow.collection_id} revision {flow.collection_revision}",
        f"%% flow data SHA-256 {flow.flow_sha256}",
        "%% \u2020 derived from other boxes; \u2021 supplied by the user",
        "flowchart TD",
    ]
    for identifier, title, keys in _MERMAID_PHASES:
        lines.append(f'    subgraph {identifier}["{title}"]')
        for key in keys:
            if key in boxes:
                label = "<br/>".join(
                    ("\u00b7 " * min(level, 1)) + _mermaid_text(text)
                    for text, level in boxes[key].lines
                )
                lines.append(f'        {key}["{label}"]')
        lines.append("    end")
    lines += [
        f"    {start} {edge} {end}"
        for start, edge, end in _MERMAID_EDGES
        if start in boxes and end in boxes
    ]
    lines += [
        "    classDef derived stroke-dasharray: 6 4",
        "    classDef withheld stroke-dasharray: 2 3,color:#6b7280",
        "    classDef awaiting stroke-dasharray: 2 3",
    ]
    for style in ("derived", "withheld", "awaiting"):
        members = [key for key, box in boxes.items() if box.style == style]
        if members:
            lines.append(f"    class {','.join(members)} {style}")
    return "\n".join(lines) + "\n"


RELATIONS = {"=": "=", "<=": "\u2264"}
_MD_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")
_BASIS_TEXT = {
    "recorded": "recorded",
    "derived": f"derived {DERIVED_MARK}",
    "user_supplied": f"user-supplied {USER_MARK}",
    "withheld": "withheld (blind mode)",
}


def _md(text: str, limit: int = 300) -> str:
    """Inert one-line Markdown: every ASCII punctuation character is backslash-escaped."""
    return _MD_PUNCTUATION.sub(r"\\\1", display_text(text, limit))


def _md_count(count: PrismaCount) -> str:
    return "withheld" if count.count is None else str(count.count)


def _md_reasons(title: str, groups: Sequence[ReasonGroup], empty: str) -> list[str]:
    lines = [f"## {title}\n"]
    if not groups:
        return [*lines, empty + "\n"]
    lines.append("| Reason | n | Basis | Members |\n| --- | ---: | --- | ---: |")
    lines += [
        f"| {_md(_reason_label(group), 2000)} | {group.count} | {_BASIS_TEXT[group.basis]} | "
        f"{len(group.document_ids)} |"
        for group in groups
    ]
    return [*lines, ""]


def render_markdown(flow: PrismaFlow) -> str:
    """Tables of every box, source, reason and check, the notes and a Mermaid diagram."""
    flow = flow.validated()
    rows = (
        ("Identification", "Records identified", flow.identified),
        ("Identification", "Duplicate records removed", flow.duplicates_removed),
        (
            "Identification",
            "Records marked as ineligible by automation tools",
            flow.automation_excluded,
        ),
        ("Identification", "Records removed for other reasons", flow.other_removed),
        ("Screening", "Records screened", flow.records_screened),
        ("Screening", "Records excluded", flow.records_excluded),
        ("Screening", "Records awaiting a screening decision", flow.records_awaiting),
        ("Screening", "Reports sought for retrieval", flow.reports_sought),
        ("Screening", "Reports not retrieved", flow.reports_not_retrieved),
        ("Screening", "Reports assessed for eligibility", flow.reports_assessed),
        ("Screening", "Reports excluded", flow.reports_excluded),
        ("Included", "Studies included in review", flow.studies_included),
        ("Included", "Reports of included studies", flow.reports_included),
    )
    lines = [
        f"# PRISMA 2020 flow diagram: {_md(flow.collection_name, 120)}\n",
        f"{flow.template}. Generated offline from this repository's records; no model or "
        "network was used.\n",
        "| Field | Value |\n| --- | --- |",
        f"| Collection ID | `{flow.collection_id}` |",
        f"| Collection revision | {flow.collection_revision} |",
        f"| Current members | {flow.current_members} |",
        f"| Screening | {flow.screening_mode.replace('_', ' ')}"
        f"{' (blind mode on: outcomes withheld)' if flow.screening_withheld else ''} |",
        f"| Screening complete | {'yes' if flow.complete else 'no'} |",
        f"| Flow data SHA-256 | `{flow.flow_sha256}` |\n",
        "## Box counts\n",
        "| Phase | PRISMA box | n | Basis | Replaced recorded/derived n |",
        "| --- | --- | ---: | --- | ---: |",
        *(
            f"| {phase} | {label} | {_md_count(count)} | {_BASIS_TEXT[count.basis]} | "
            f"{'' if count.replaced_count is None else count.replaced_count} |"
            for phase, label, count in rows
        ),
        "",
        "## Records identified per source\n",
        f"Databases: {flow.databases}. Registers: {flow.registers}.\n",
    ]
    if flow.sources:
        lines += ["| Source key | Label | Kind | n | Basis |", "| --- | --- | --- | ---: | --- |"]
        for source in flow.sources:
            basis = (
                _BASIS_TEXT["user_supplied"]
                if "user_supplied" in (source.label_basis, source.kind_basis, source.records_basis)
                else "recorded"
            )
            lines.append(
                f"| `{source.key}` | {_md(source.label)} | {source.kind} | {source.records} | "
                f"{basis} |"
            )
        lines.append("")
    else:
        lines.append("No sources: the collection has no import records or members.\n")
    lines += _md_reasons(
        "Records removed for other reasons (recorded breakdown)",
        flow.other_removed_reasons,
        "None recorded.",
    )
    lines += _md_reasons(
        "Records excluded at screening: reasons (exact text and line breaks in JSON)",
        flow.records_excluded_reasons,
        "None" + (" shown: blind mode is on." if flow.screening_withheld else "."),
    )
    lines += _md_reasons(
        "Reports excluded: reasons",
        flow.reports_excluded_reasons,
        "None supplied. One screening stage is recorded; supply reports_excluded overrides "
        "for a separate full-text stage.",
    )
    lines += [
        "## Consistency checks\n",
        "| Check | Equation | Left | Relation | Right | Holds |",
        "| --- | --- | ---: | :---: | ---: | --- |",
        *(
            f"| {check.name} | {_md(check.equation)} | {check.left} | "
            f"{RELATIONS[check.relation]} | {check.right} | "
            f"{'yes' if check.holds else 'no'} |"
            for check in flow.checks
        ),
        "",
        "## Notes\n",
        *(f"- {_md(note, 1000)}" for note in flow.notes),
        f"- {_md(_LEGEND, 1000)}",
        "",
        "## Diagram (Mermaid)\n",
        "```mermaid",
        render_mermaid(flow).rstrip("\n"),
        "```",
        "",
        _md(flow.citation, 1000),
        "",
    ]
    return "\n".join(lines)


# Row metadata of PRISMA2020's inst/extdata/PRISMA.csv (R package 1.1.5, MIT License,
# https://github.com/prisma-flowdiagram/PRISMA2020); only the n column is ours.
_R = "Records identified from: "
_SOUGHT, _NOT, _ASSESSED = (
    "Reports sought for retrieval",
    "Reports not retrieved",
    "Reports assessed for eligibility",
)
_EXCLUDED_REASONS = (
    "[separate reasons and numbers using ; e.g. Reason1, xxx; Reason2, xxx; Reason3, xxx]"
)
_TEMPLATE_ROWS: tuple[tuple[str, ...], ...] = (
    (
        "NA",
        "node4",
        "prevstud",
        "Grey title box; Previous studies",
        "Previous studies",
        "Grey title box; Previous studies",
        "prevstud.html",
    ),
    (
        "previous_studies",
        "node5",
        "box1",
        "Studies included in previous version of review",
        "Studies included in previous version of review",
        "Studies included in previous version of review",
        "previous_studies.html",
    ),
    (
        "previous_reports",
        "NA",
        "box1",
        "Reports of studies included in previous version of review",
        "Reports of studies included in previous version of review",
        "NA",
        "previous_reports.html",
    ),
    (
        "NA",
        "node6",
        "newstud",
        "Yellow title box; Identification of new studies via databases and registers",
        "Identification of new studies via databases and registers",
        "Yellow title box; Identification of new studies via databases and registers",
        "newstud.html",
    ),
    (
        "database_results",
        "node7",
        "box2",
        _R + "Databases",
        "Databases",
        _R + "Databases and Registers",
        "database_results.html",
    ),
    (
        "database_specific_results",
        "NA",
        "box2",
        _R + "specific databases",
        "Specific Databases",
        "NA",
        "database_results.html",
    ),
    ("register_results", "NA", "box2", _R + "Registers", "Registers", "NA", "NA"),
    (
        "register_specific_results",
        "NA",
        "box2",
        _R + "specific registers",
        "Specific Registers",
        "NA",
        "database_results.html",
    ),
    (
        "NA",
        "node16",
        "othstud",
        "Grey title box; Identification of new studies via other methods",
        "Identification of new studies via other methods",
        "Grey title box; Identification of new studies via other methods",
        "othstud.html",
    ),
    (
        "website_results",
        "node17",
        "box11",
        _R + "Websites",
        "Websites",
        _R + "Websites, Organisations and Citation Searching",
        "website_results.html",
    ),
    ("organisation_results", "", "box11", _R + "Organisations", "Organisations", "NA", "NA"),
    (
        "citations_results",
        "NA",
        "box11",
        _R + "Citation searching",
        "Citation searching",
        "NA",
        "NA",
    ),
    (
        "duplicates",
        "node8",
        "box3",
        "Duplicate records",
        "Duplicate records",
        "Duplicate records",
        "duplicates.html",
    ),
    (
        "excluded_automatic",
        "NA",
        "box3",
        "Records marked as ineligible by automation tools",
        "Records marked as ineligible by automation tools",
        "NA",
        "NA",
    ),
    (
        "excluded_other",
        "NA",
        "box3",
        "Records removed for other reasons",
        "Records removed for other reasons",
        "NA",
        "NA",
    ),
    (
        "records_screened",
        "node9",
        "box4",
        "Records screened (databases and registers)",
        "Records screened",
        "Records screened (databases and registers)",
        "records_screened.html",
    ),
    (
        "records_excluded",
        "node10",
        "box5",
        "Records excluded (databases and registers)",
        "Records excluded",
        "Records excluded (databases and registers)",
        "records_excluded.html",
    ),
    (
        "dbr_sought_reports",
        "node11",
        "box6",
        _SOUGHT + " (databases and registers)",
        _SOUGHT,
        _SOUGHT + " (databases and registers)",
        "dbr_sought_reports.html",
    ),
    (
        "dbr_notretrieved_reports",
        "node12",
        "box7",
        _NOT + " (databases and registers)",
        _NOT,
        _NOT + " (databases and registers)",
        "dbr_notretrieved_reports.html",
    ),
    (
        "other_sought_reports",
        "node18",
        "box12",
        _SOUGHT + " (other)",
        _SOUGHT,
        _SOUGHT + " (other)",
        "other_sought_reports.html",
    ),
    (
        "other_notretrieved_reports",
        "node19",
        "box13",
        _NOT + " (other)",
        _NOT,
        _NOT + " (other)",
        "other_notretrieved_reports.html",
    ),
    (
        "dbr_assessed",
        "node13",
        "box8",
        _ASSESSED + " (databases and registers)",
        _ASSESSED,
        _ASSESSED + " (databases and registers)",
        "dbr_assessed.html",
    ),
    (
        "dbr_excluded",
        "node14",
        "box9",
        "Reports excluded (databases and registers): " + _EXCLUDED_REASONS,
        "Reports excluded",
        "Reports excluded (databases and registers)",
        "dbrexcludedrecords.html",
    ),
    (
        "other_assessed",
        "node20",
        "box14",
        _ASSESSED + " (other)",
        _ASSESSED,
        _ASSESSED + " (other)",
        "other_assessed.html",
    ),
    (
        "other_excluded",
        "node21",
        "box15",
        "Reports excluded (other): " + _EXCLUDED_REASONS,
        "Reports excluded",
        "Reports excluded (other)",
        "other_excluded.html",
    ),
    (
        "new_studies",
        "node15",
        "box10",
        "New studies included in review",
        "New studies included in review",
        "New studies included in review",
        "new_studies.html",
    ),
    (
        "new_reports",
        "NA",
        "box10",
        "Reports of new included studies",
        "Reports of new included studies",
        "NA",
        "NA",
    ),
    (
        "total_studies",
        "node22",
        "box16",
        "Total studies included in review",
        "Total studies included in review",
        "Total studies included in review",
        "total_studies.html",
    ),
    (
        "total_reports",
        "NA",
        "box16",
        "Reports of total included studies",
        "Reports of total included studies",
        "NA",
        "NA",
    ),
    (
        "identification",
        "node1",
        "identification",
        "Blue identification box",
        "Identification",
        "Blue identification box",
        "identification.html",
    ),
    (
        "screening",
        "node2",
        "screening",
        "Blue screening box",
        "Screening",
        "Blue screening box",
        "screening.html",
    ),
    (
        "included",
        "node3",
        "included",
        "Blue included box",
        "Included",
        "Blue included box",
        "included.html",
    ),
    (
        "total_studies_ma",
        "node23",
        "box17",
        "Total studies included in meta-analysis",
        "Total studies included in meta-analysis",
        "Total studies included in meta-analysis",
        "total_studies_meta_analysis.html",
    ),
    (
        "total_reports_ma",
        "NA",
        "box17",
        "Reports of total included studies in meta-analysis",
        "Reports of total included studies in meta-analysis",
        "NA",
        "NA",
    ),
)
_CSV_SEPARATORS = re.compile(r"[,;]+")


_CSV_QUOTES = str.maketrans({"'": "\u2019", "`": "\u2019", '"': "\u201d", "\\": "/"})
_FORMULA_LEADS = str.maketrans({"=": "\uff1d", "+": "\uff0b", "-": "\uff0d", "@": "\uff20"})


def _csv_label(text: str) -> str:
    """PRISMA2020 splits entries on ';' and ',' and draws them inside single-quoted labels.

    Separators become spaces, quotes and backslashes typographic quotes and '/', and a
    leading formula character its full-width form, so no quote or apostrophe is ever added.
    """
    label = display_text(_CSV_SEPARATORS.sub(" ", text).translate(_CSV_QUOTES), 120)
    label = label or "Unnamed"
    return label[0].translate(_FORMULA_LEADS) + label[1:]


def _specific(items: Sequence[tuple[str, int, str]], total: int) -> str:
    """'Label, n; Label, n' entries; a user-supplied label or count keeps its mark."""
    if not items:
        return str(total)
    return "; ".join(
        f"{_csv_label(label)}{' ' + mark if mark else ''}, {count}" for label, count, mark in items
    )


def render_csv(flow: PrismaFlow) -> str:
    """PRISMA2020's CSV template with this flow's counts, for its R package and Shiny app."""
    flow = flow.validated()
    if flow.screening_withheld:
        raise CollectionError(
            "screening_blind_mode_on",
            "Blind mode is on, so screening counts are withheld and the PRISMA2020 template "
            "cannot be filled. Use JSON, Markdown, SVG or Mermaid, or turn blind mode off "
            "through the screening protocol.",
            409,
        )
    if not flow.complete:
        raise CollectionError(
            "prisma_screening_incomplete",
            f"{flow.records_awaiting.count} current members await a resolved screening decision, "
            "which the PRISMA2020 template cannot show. Finish screening, or use JSON, Markdown, "
            "SVG or Mermaid, which show the awaiting box.",
            409,
        )

    def value(count: PrismaCount) -> int:
        if count.count is None:
            raise ValueError("Withheld counts cannot be written to the template.")
        return count.count

    def specific(kind: str) -> list[tuple[str, int, str]]:
        return [
            (item.label, item.records, _source_mark(item))
            for item in flow.sources
            if item.kind == kind
        ]

    values: dict[str, str | int] = {
        "database_results": flow.databases,
        "database_specific_results": _specific(specific("database"), flow.databases),
        "register_results": flow.registers,
        "register_specific_results": _specific(specific("register"), flow.registers),
        "duplicates": value(flow.duplicates_removed),
        "excluded_automatic": value(flow.automation_excluded),
        "excluded_other": value(flow.other_removed),
        "records_screened": value(flow.records_screened),
        "records_excluded": value(flow.records_excluded),
        "dbr_sought_reports": value(flow.reports_sought),
        "dbr_notretrieved_reports": value(flow.reports_not_retrieved),
        "dbr_assessed": value(flow.reports_assessed),
        "dbr_excluded": _specific(
            [
                (_reason_label(group), group.count, USER_MARK)
                for group in flow.reports_excluded_reasons
            ],
            value(flow.reports_excluded),
        ),
        "new_studies": value(flow.studies_included),
        "new_reports": value(flow.reports_included),
        "total_studies": value(flow.studies_included),
        "total_reports": value(flow.reports_included),
    }
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    totals = total_marks(flow)
    marks = {
        "database_results": totals["database"],
        "register_results": totals["register"],
        "duplicates": _mark(flow.duplicates_removed),
        "excluded_automatic": _mark(flow.automation_excluded),
        "excluded_other": _mark(flow.other_removed),
        "dbr_sought_reports": _mark(flow.reports_sought),
        "dbr_notretrieved_reports": _mark(flow.reports_not_retrieved),
        "dbr_assessed": _mark(flow.reports_assessed),
        "dbr_excluded": _mark(flow.reports_excluded),
        "new_studies": _mark(flow.studies_included),
        "new_reports": _mark(flow.reports_included),
        "total_studies": _mark(flow.studies_included),
        "total_reports": _mark(flow.reports_included),
    }
    writer.writerow(("data", "node", "box", "description", "boxtext", "tooltips", "url", "n"))
    for data, node, box, description, boxtext, tooltips, url in _TEMPLATE_ROWS:
        # The app draws boxtext, so derived and user-supplied counts stay labelled there.
        mark = marks.get(data, "")
        label = f"{boxtext} {mark}" if mark else boxtext
        writer.writerow((data, node, box, description, label, tooltips, url, values.get(data, 0)))
    return output.getvalue()


class _ExportOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_id: CollectionId
    collection_revision: Revision
    format: PrismaFormat = "json"


def render_prisma_flow(flow: PrismaFlow, format: PrismaFormat) -> str:
    renderers = {
        "json": PrismaFlow.to_json,
        "markdown": render_markdown,
        "svg": render_svg,
        "mermaid": render_mermaid,
        "csv": render_csv,
    }
    content = renderers[format](flow)
    if len(content.encode("utf-8")) > MAX_FLOW_BYTES:
        raise CollectionError(
            "prisma_flow_too_large",
            f"The complete {format} rendering exceeds {MAX_FLOW_BYTES} UTF-8 bytes; no partial "
            "diagram was produced.",
            413,
        )
    return content


def export_prisma_flow(
    screening: SQLitePaperScreening,
    collection_id: str,
    *,
    collection_revision: int,
    format: PrismaFormat = "json",
    overrides: PrismaOverrides | None = None,
) -> ScreeningDownload:
    """Read one snapshot, build the flow and render it; API and Python save identical bytes."""
    options = _ExportOptions(
        collection_id=collection_id, collection_revision=collection_revision, format=format
    )
    flow = build_prisma_flow(
        read_prisma_inputs(
            screening, options.collection_id, collection_revision=options.collection_revision
        ),
        overrides,
    )
    content = render_prisma_flow(flow, options.format)
    return ScreeningDownload(
        content=content.encode("utf-8"),
        media_type=MEDIA_TYPES[options.format],
        filename=f"prisma-flow-{options.collection_id}-r{options.collection_revision}."
        f"{EXTENSIONS[options.format]}",
    )

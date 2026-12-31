"""Render a Summary of Findings as JSON, Markdown, a standalone HTML table, or CSV."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import Literal

from storage.csv_export import csv_cell
from storage.grade_summary import (
    ABSOLUTE_MEASURES,
    CERTAINTY_LABELS,
    CERTAINTY_LEVELS,
    DESIGN_LABELS,
    DOWNGRADE_LABELS,
    AbsoluteEffect,
    Certainty,
    OutcomeResult,
    PerThousand,
    SummaryOfFindings,
    interval_text,
)
from storage.meta_analysis import RATIO_MEASURES

SummaryFormat = Literal["json", "markdown", "html", "csv"]
MEDIA_TYPES: dict[SummaryFormat, str] = {
    "json": "application/json",
    "markdown": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
}
EXTENSIONS: dict[SummaryFormat, str] = {
    "json": "json",
    "markdown": "md",
    "html": "html",
    "csv": "csv",
}
CHECK_HEADINGS = ("Outcome", "Domain", "Reviewer", "What the data show", "Compared")
CSV_COLUMNS = (
    "schema_version",
    "csv_text_encoding",
    "notice",
    "title",
    "population",
    "setting",
    "intervention",
    "comparison",
    "outcome",
    "details",
    "study_design",
    "starting_level",
    *(f"{domain}_levels" for domain in DOWNGRADE_LABELS),
    "large_effect_levels",
    "dose_response_levels",
    "plausible_confounding_levels",
    "certainty",
    "studies",
    "studies_basis",
    "participants",
    "participants_basis",
    "events",
    "events_basis",
    "counts_source",
    "measure",
    "estimate",
    "ci_low",
    "ci_high",
    "effect_basis",
    "effect_source",
    "baseline_label",
    "baseline_per_1000",
    "baseline_basis",
    "baseline_source",
    "intervention_per_1000",
    "intervention_ci_low",
    "intervention_ci_high",
    "difference_per_1000",
    "difference_ci_low",
    "difference_ci_high",
    "absolute_note",
    "reasons",
    "data_prompts",
    "cautions",
    "request_sha256",
)
# Characters that can start markup inside a line; the text never starts a line.
_MARKDOWN_ACTIVE = re.compile(r"([\\`*_{}\[\]<>|#~$&])")
# An interval such as "(0.34 to 0.70)" stays on one line in the HTML table.
_BRACKETS = re.compile(r"\([^()]{1,60}\)")
_STYLE = (
    "body{font-family:Arial,Helvetica,sans-serif;color:#111827;background:#fff;margin:24px;"
    "line-height:1.45}table{border-collapse:collapse;width:100%;margin:12px 0}"
    "caption{text-align:left;font-weight:bold;padding:6px 0}"
    "th,td{border:1px solid #6b7280;padding:8px;text-align:left;vertical-align:top}"
    "thead th{background:#e5e7eb}.notice{border-left:4px solid #1d4ed8;padding:4px 12px}"
    ".table{overflow-x:auto}.together{white-space:nowrap}h1{font-size:1.4em}h2{font-size:1.1em}"
    "dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px}"
    "dt{font-weight:bold}dd{margin:0}"
)


@dataclass(frozen=True)
class SummaryDownload:
    """A serialized Summary of Findings ready for HTTP download or a file."""

    content: str
    media_type: str
    filename: str


@dataclass(frozen=True)
class _Cell:
    text: str
    marks: tuple[str, ...] = ()
    symbol: str = ""


def certainty_symbol(certainty: Certainty) -> str:
    """GRADE's four circles, filled up to the level."""
    filled = CERTAINTY_LEVELS.index(certainty) + 1
    return "\u2295" * filled + "\u25ef" * (4 - filled)


def _decimals(reference: float) -> int:
    """Whole people from 10 per 1000; rarer events keep two significant digits."""
    if reference >= 10 or reference <= 0:
        return 0
    return min(6, 1 - math.floor(math.log10(reference)))


def _precision(reference: float, risks: Sequence[float], differences: Sequence[float]) -> int:
    """The fewest decimals that keep different numbers apart and an effect from printing as 0.

    Differences are an estimate and its limits. If an estimate is too close to 0 for that, the
    limits alone decide, and the estimate is printed as "less than" the last digit.
    """
    start = _decimals(reference)
    choices = range(start, min(start + 3, 6) + 1)

    def readable(values: Sequence[float], decimals: int) -> bool:
        exact = {round(value, 9) for value in values}
        return len({round(value, decimals) for value in exact}) == len(exact)

    for changes, levels in ((differences, risks), (differences[1:], ())):
        for decimals in choices:
            visible = all(round(value, decimals) or not round(value, 9) for value in changes)
            if visible and readable(changes, decimals) and readable(levels, decimals):
                return decimals
    return choices[-1]


def _fewer_or_more(value: float, decimals: int) -> str:
    direction = "fewer" if value <= 0 else "more"
    if round(value, 9) == 0:
        return "0 fewer"
    if round(value, decimals) == 0:
        return f"less than {10.0**-decimals:.{decimals}f} {direction}"
    return f"{abs(value):.{decimals}f} {direction}"


def _limits(item: PerThousand) -> tuple[float, float, float]:
    return item.estimate, item.ci_low, item.ci_high


def _risk(item: PerThousand, decimals: int) -> str:
    return (
        f"{item.estimate:.{decimals}f} per 1000 "
        f"({item.ci_low:.{decimals}f} to {item.ci_high:.{decimals}f})"
    )


def _difference(item: PerThousand, decimals: int) -> str:
    middle, low, high = (_fewer_or_more(value, decimals) for value in _limits(item))
    return f"{middle} per 1000 ({low} to {high})"


def _people(outcome: OutcomeResult) -> _Cell:
    people, studies = outcome.participants, outcome.studies
    text = "Not reported" if people is None else f"{people.value}"
    if outcome.events is not None:
        text += f", {outcome.events.value} with the event"
    if studies is not None:
        text += f" ({studies.value} {'study' if studies.value == 1 else 'studies'})"
    marks = [item.footnote for item in (people, outcome.events, studies) if item is not None]
    return _Cell(text, tuple(dict.fromkeys(mark for mark in marks if mark is not None)))


def _row(outcome: OutcomeResult, absolute: AbsoluteEffect | None) -> list[_Cell]:
    name = outcome.name if outcome.details is None else f"{outcome.name}. {outcome.details}"
    if absolute is not None and absolute.label is not None:
        name += f" [{absolute.label}]"
    effect = outcome.effect
    relative = difference = _Cell("Not estimated")
    if effect is not None:
        shown = interval_text(effect.estimate, effect.ci_low, effect.ci_high, effect.measure)
        cell = _Cell(shown, (effect.footnote,))
        if effect.measure in RATIO_MEASURES:
            relative = cell
        else:
            relative = _Cell("Not applicable")
            if effect.measure != "risk_difference":
                difference = cell
    missing = "Not applicable"
    if effect is None or effect.measure in ABSOLUTE_MEASURES:
        missing = "Not calculated" if outcome.absolute_effects else "No baseline risk given"
        difference = _Cell(missing)
    without = with_it = _Cell(missing)
    if absolute is not None:
        risk, marks = absolute.comparator_per_1000, (absolute.footnote,)
        with_risk, change = absolute.intervention_per_1000, absolute.difference_per_1000
        changes = () if change is None else _limits(change)
        risks = () if risk is None else (risk, *(() if with_risk is None else _limits(with_risk)))
        largest = max((abs(value) for value in changes), default=0.0)
        decimals = _precision(largest if risk is None else risk, risks, changes)
        if risk is not None:
            without = _Cell(f"{risk:.{decimals}f} per 1000", marks)
        if absolute.intervention_per_1000 is not None:
            with_it = _Cell(_risk(absolute.intervention_per_1000, decimals))
        if absolute.difference_per_1000 is not None:
            difference = _Cell(
                _difference(absolute.difference_per_1000, decimals),
                () if risk is not None or effect is None else (effect.footnote, *marks),
            )
    reasons = tuple(
        item.footnote
        for item in (*outcome.downgrades, *outcome.upgrades)
        if item.footnote is not None
    )
    return [
        _Cell(name),
        _people(outcome),
        relative,
        without,
        with_it,
        difference,
        _Cell(CERTAINTY_LABELS[outcome.certainty], reasons, certainty_symbol(outcome.certainty)),
    ]


def _rows(result: SummaryOfFindings) -> list[list[_Cell]]:
    return [
        _row(outcome, absolute)
        for outcome in result.outcomes
        for absolute in (outcome.absolute_effects or (None,))
    ]


def _headings(result: SummaryOfFindings) -> tuple[str, ...]:
    return (
        "Outcome",
        "Participants (studies)",
        "Relative effect (95% CI)",
        f"Risk with {result.comparison}",
        f"Risk with {result.intervention} (95% CI)",
        "Difference (95% CI)",
        "Certainty of the evidence (GRADE)",
    )


def _levels(levels: int) -> str:
    return "0" if levels == 0 else f"\u2212{-levels}"


def _name(outcome: OutcomeResult, result: SummaryOfFindings) -> str:
    """The outcome's name, with its details where another outcome has the same name."""
    repeated = sum(other.name == outcome.name for other in result.outcomes) > 1
    return f"{outcome.name} ({outcome.details or 'no details'})" if repeated else outcome.name


def _checks(result: SummaryOfFindings) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for outcome in result.outcomes:
        for item in outcome.suggestions:
            if item.differs:
                compared = "Differs from the judgement"
            elif item.signal != "information" and (
                (item.signal == "concern") == (item.reviewer_levels < 0)
            ):
                compared = "In line with the judgement"
            else:
                compared = "For information"
            rows.append(
                (
                    _name(outcome, result),
                    DOWNGRADE_LABELS[item.domain],
                    _levels(item.reviewer_levels),
                    f"{item.observation} {item.guidance}",
                    compared,
                )
            )
    return rows


def _facts(result: SummaryOfFindings) -> list[tuple[str, str]]:
    facts = [("Population", result.population)]
    if result.setting is not None:
        facts.append(("Setting", result.setting))
    return [*facts, ("Intervention", result.intervention), ("Comparison", result.comparison)]


def _all_cautions(result: SummaryOfFindings) -> list[str]:
    return [
        *result.cautions,
        *(f"{_name(item, result)}: {line}" for item in result.outcomes for line in item.cautions),
    ]


def _starts(result: SummaryOfFindings) -> list[str]:
    """How each rating was added up, in words."""
    lines = []
    for item in result.outcomes:
        moves = [
            f"{domain.label} {_levels(domain.levels) if domain.levels < 0 else f'+{domain.levels}'}"
            for domain in (*item.downgrades, *item.upgrades)
            if domain.levels
        ]
        lines.append(
            f"{_name(item, result)}: {DESIGN_LABELS[item.study_design]} start at "
            f"{item.starting_level}; {', '.join(moves) or 'no levels moved'}; "
            f"result {CERTAINTY_LABELS[item.certainty].lower()}."
        )
    return lines


def render_markdown(result: SummaryOfFindings) -> str:
    """A Markdown table with lettered footnotes; all supplied text is escaped."""

    def text(value: str) -> str:
        return _MARKDOWN_ACTIVE.sub(r"\\\1", value)

    def cell(item: _Cell) -> str:
        marks = f" ({', '.join(item.marks)})" if item.marks else ""
        return f"{item.symbol} {text(item.text)}{marks}".lstrip()

    def table(headings: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
        return [
            f"| {' | '.join(headings)} |",
            f"|{' --- |' * len(headings)}",
            *(f"| {' | '.join(row)} |" for row in rows),
        ]

    lines = [f"# {text(result.title)}", ""]
    lines += [f"- **{label}:** {text(value)}" for label, value in _facts(result)]
    lines += ["", f"> {result.notice}", ""]
    lines += table(
        [text(item) for item in _headings(result)],
        [[cell(item) for item in row] for row in _rows(result)],
    )
    lines += ["", "## Footnotes", ""]
    lines += [f"- ({note.mark}) {text(note.text)}" for note in result.footnotes]
    lines += ["", "## How each rating was added up", ""]
    lines += [f"- {text(line)}" for line in _starts(result)]
    checks = _checks(result)
    if checks:
        lines += ["", "## Points to check against the data", ""]
        lines += table(CHECK_HEADINGS, [[text(item) for item in row] for row in checks])
    cautions = _all_cautions(result)
    if cautions:
        lines += ["", "## Cautions", "", *(f"- {text(line)}" for line in cautions)]
    lines += ["", "## Methods", "", *(f"- {text(line)}" for line in result.methods)]
    lines += ["", f"Request SHA-256: {result.request_sha256}"]
    return "\n".join(lines) + "\n"


def render_html(result: SummaryOfFindings) -> str:
    """One file without scripts or external resources, with header cells for screen readers."""

    def text(value: str) -> str:
        return escape(value, quote=True)

    def cell(item: _Cell) -> str:
        marks = ", ".join(f'<a href="#note-{mark}">{mark}</a>' for mark in item.marks)
        symbol = f'<span aria-hidden="true">{item.symbol}</span> ' if item.symbol else ""
        shown = _BRACKETS.sub(r'<span class="together">\g<0></span>', text(item.text))
        return symbol + shown + (f" <sup>{marks}</sup>" if marks else "")

    def table(caption: str, headings: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
        head = "".join(f'<th scope="col">{text(item)}</th>' for item in headings)
        body = [
            f'<tr><th scope="row">{row[0]}</th>'
            + "".join(f"<td>{item}</td>" for item in row[1:])
            + "</tr>"
            for row in rows
        ]
        return [
            f'<div class="table"><table><caption>{text(caption)}</caption>',
            f"<thead><tr>{head}</tr></thead>",
            "<tbody>",
            *body,
            "</tbody></table></div>",
        ]

    def listed(title: str, items: Sequence[str]) -> list[str]:
        return [
            f"<h2>{title}</h2>",
            "<ul>",
            *(f"<li>{text(item)}</li>" for item in items),
            "</ul>",
        ]

    facts = "".join(f"<dt>{label}</dt><dd>{text(value)}</dd>" for label, value in _facts(result))
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{text(result.title)}</title><style>{_STYLE}</style></head><body><main>",
        f"<h1>{text(result.title)}</h1>",
        f"<dl>{facts}</dl>",
        f'<p class="notice">{text(result.notice)}</p>',
        *table(
            "Summary of findings",
            _headings(result),
            [[cell(item) for item in row] for row in _rows(result)],
        ),
        "<h2>Footnotes</h2>",
        "<ul>",
        *(
            f'<li id="note-{note.mark}">({note.mark}) {text(note.text)}</li>'
            for note in result.footnotes
        ),
        "</ul>",
        *listed("How each rating was added up", _starts(result)),
    ]
    checks = _checks(result)
    if checks:
        rows = [[text(item) for item in row] for row in checks]
        parts += table("Points to check against the data", CHECK_HEADINGS, rows)
    cautions = _all_cautions(result)
    if cautions:
        parts += listed("Cautions", cautions)
    parts += [
        *listed("Methods", result.methods),
        f"<p>Request SHA-256: {result.request_sha256}</p>",
        "</main></body></html>",
    ]
    return "\n".join(parts) + "\n"


def render_csv(result: SummaryOfFindings) -> str:
    """One row per outcome and baseline risk with unrounded numbers; text is formula-safe."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    notes = {note.mark: note.text for note in result.footnotes}
    for outcome in result.outcomes:
        domains = (*outcome.downgrades, *outcome.upgrades)
        counts = {
            "studies": outcome.studies,
            "participants": outcome.participants,
            "events": outcome.events,
        }
        sources = [
            notes[item.footnote]
            for item in counts.values()
            if item is not None and item.footnote is not None
        ]
        effect = outcome.effect
        shared: dict[str, str | int | float | None] = {
            "schema_version": result.schema_version,
            "csv_text_encoding": "apostrophe-prefix-v1",
            "notice": result.notice,
            "title": result.title,
            "population": result.population,
            "setting": result.setting,
            "intervention": result.intervention,
            "comparison": result.comparison,
            "outcome": outcome.name,
            "details": outcome.details,
            "study_design": outcome.study_design,
            "starting_level": outcome.starting_level,
            **{f"{item.domain}_levels": item.levels for item in domains},
            "certainty": outcome.certainty,
            **{name: None if item is None else item.value for name, item in counts.items()},
            **{
                f"{name}_basis": None if item is None else item.basis
                for name, item in counts.items()
            },
            "counts_source": " ".join(dict.fromkeys(sources)) or None,
            "reasons": " ".join(
                f"{item.label} ({item.levels:+d}): {item.reason}"
                for item in domains
                if item.reason is not None
            )
            or None,
            "data_prompts": " ".join(
                f"{DOWNGRADE_LABELS[item.domain]}: {item.observation}"
                + (" Differs from the judgement." if item.differs else "")
                for item in outcome.suggestions
            )
            or None,
            "cautions": " ".join((*result.cautions, *outcome.cautions)) or None,
            "request_sha256": result.request_sha256,
        }
        if effect is not None:
            shared |= {
                "measure": effect.measure,
                "estimate": effect.estimate,
                "ci_low": effect.ci_low,
                "ci_high": effect.ci_high,
                "effect_basis": effect.basis,
                "effect_source": effect.source,
            }
        for absolute in outcome.absolute_effects or (None,):
            row = dict(shared)
            if absolute is not None:
                row |= {
                    "baseline_label": absolute.label,
                    "baseline_per_1000": absolute.comparator_per_1000,
                    "baseline_basis": absolute.basis,
                    "baseline_source": absolute.source,
                    "absolute_note": absolute.note,
                }
                for name, item in (
                    ("intervention", absolute.intervention_per_1000),
                    ("difference", absolute.difference_per_1000),
                ):
                    if item is not None:
                        row |= {
                            f"{name}_per_1000": item.estimate,
                            f"{name}_ci_low": item.ci_low,
                            f"{name}_ci_high": item.ci_high,
                        }
            writer.writerow([csv_cell(row.get(column)) for column in CSV_COLUMNS])
    return output.getvalue()


def render_json(result: SummaryOfFindings) -> str:
    """The complete result with unrounded numbers."""
    data = result.model_dump(mode="json")
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


_RENDERERS = {
    "json": render_json,
    "markdown": render_markdown,
    "html": render_html,
    "csv": render_csv,
}


def export_summary(result: SummaryOfFindings, format: SummaryFormat = "json") -> SummaryDownload:
    """Serialize one result; the API, the command and Python callers get identical text."""
    return SummaryDownload(
        content=_RENDERERS[format](result),
        media_type=MEDIA_TYPES[format],
        filename=f"summary-of-findings-{result.request_sha256[:12]}.{EXTENSIONS[format]}",
    )

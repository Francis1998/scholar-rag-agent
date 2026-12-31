"""Render a meta-analysis result as JSON, a standalone SVG forest or funnel plot, or CSV."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import Literal

from storage.csv_export import csv_cell
from storage.meta_analysis import (
    ASYMMETRY_CAUTION,
    COMPARABILITY_CAUTION,
    MEASURE_LABELS,
    MIN_ASYMMETRY_STUDIES,
    RATIO_MEASURES,
    EffectMeasure,
    MetaAnalysisResult,
    PooledResult,
    StudyData,
)
from storage.meta_statistics import normal_quantile
from storage.paper_collections import CollectionError
from storage.prisma_render import _em, _wrap, _xml, display_text

MetaAnalysisFormat = Literal["json", "svg", "funnel", "csv"]
MEDIA_TYPES: dict[MetaAnalysisFormat, str] = {
    "json": "application/json",
    "svg": "image/svg+xml",
    "funnel": "image/svg+xml",
    "csv": "text/csv; charset=utf-8",
}

_WIDTH = 1120
_LEFT, _LABEL_RIGHT = 20, 262
_ARM_RIGHTS = (376, 490)
_PLOT_LEFT, _PLOT_RIGHT = 516, 838
_WEIGHT_RIGHT, _EFFECT_RIGHT = 898, 1100
_EFFECT_WIDTH = _EFFECT_RIGHT - _WEIGHT_RIGHT - 10
_HEADER, _ROW, _SQUARE = 84, 24, 16.0
_FUNNEL_LEFT, _FUNNEL_RIGHT, _FUNNEL_TOP, _FUNNEL_BOTTOM = 96, 800, 66, 446
_KEY_LEFT = 828
_TINY = ' class="tiny-weight"'
_INK, _MUTED, _BLUE, _RED = "#111827", "#4b5563", "#1d4ed8", "#b91c1c"

_COUNT_COLUMNS = ("events_treatment", "total_treatment", "events_control", "total_control")
_INPUT_COLUMNS = (
    *_COUNT_COLUMNS,
    "mean_treatment",
    "sd_treatment",
    "mean_control",
    "sd_control",
)
CSV_COLUMNS = (
    "schema_version",
    "csv_text_encoding",
    "row_type",
    "label",
    "document_id",
    "measure",
    "model",
    "tau2_method",
    "interval_method",
    *_INPUT_COLUMNS,
    "estimate",
    "ci_low",
    "ci_high",
    "analysis_effect",
    "standard_error",
    "weight_percent",
    "continuity_corrected",
    "p_value",
    "q",
    "q_df",
    "q_p_value",
    "i_squared_percent",
    "tau_squared",
    "exclusion_code",
    "note",
    "request_sha256",
)


@dataclass(frozen=True)
class MetaAnalysisDownload:
    """Serialized meta-analysis artifact ready for HTTP download."""

    content: str
    media_type: str
    filename: str


def _keeps_meaning(values: Sequence[float], texts: Sequence[str], measure: EffectMeasure) -> bool:
    """Whether rounding kept different values apart and each on its side of no effect."""
    ratio = measure in RATIO_MEASURES
    shown = [float(text) for text in texts]
    if len(set(shown)) < len(set(values)) or (ratio and min(shown) <= 0):
        return False
    scaled = [math.log(value) for value in values] if ratio else list(values)
    # A limit supplied as exactly 1 can come back from exp(log(...)) a hair away from it.
    touching = max(1e-9 * (max(scaled) - min(scaled)), 1e-15)
    null = 1.0 if ratio else 0.0
    return all(
        abs(number) <= touching or ((number > 0) == (rounded > null) and rounded != null)
        for number, rounded in zip(scaled, shown, strict=True)
    )


def _format_values(values: Sequence[float], measure: EffectMeasure) -> list[str]:
    """Two decimals (three for risk differences), or as many more as the values need."""
    texts: list[str] = []
    if max(abs(value) for value in values) < 1e6:
        for decimals in range(3 if measure == "risk_difference" else 2, 7):
            # Adding zero turns a negative zero into a plain one.
            texts = [f"{round(value, decimals) + 0.0:.{decimals}f}" for value in values]
            if _keeps_meaning(values, texts, measure):
                break
        else:
            texts = []
    for digits in range(3, 18):
        if texts:
            break
        candidate = [f"{value:.{digits}g}" for value in values]
        if digits == 17 or _keeps_meaning(values, candidate, measure):
            texts = candidate
    return [text.replace("-", "\u2212") for text in texts]


def format_interval(estimate: float, low: float, high: float, measure: EffectMeasure) -> str:
    """``estimate [low, high]`` with enough digits to show the width and the side of no effect."""
    shown = _format_values((estimate, low, high), measure)
    return f"{shown[0]} [{shown[1]}, {shown[2]}]"


def _p(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def _plain(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}g}".replace("-", "\u2212")


def _model_name(result: MetaAnalysisResult) -> str:
    return "random-effects model" if result.options.model == "random" else "fixed-effect model"


def _fit(text: str, width: float, size: float) -> str:
    """Shorten a label by estimated glyph width so it cannot run into the next column."""
    if _em(text) * size <= width:
        return text
    while text and _em(text + "\u2026") * size > width:
        text = text[:-1]
    return text.rstrip() + "\u2026"


def _arms(data: StudyData) -> tuple[str, str]:
    if data.counts is not None:
        row = data.counts
        return (
            f"{row.events_treatment}/{row.total_treatment}",
            f"{row.events_control}/{row.total_control}",
        )
    if data.continuous is not None:
        arm = data.continuous
        return (
            f"{_plain(arm.mean_treatment)} ({_plain(arm.sd_treatment)}), {arm.total_treatment}",
            f"{_plain(arm.mean_control)} ({_plain(arm.sd_control)}), {arm.total_control}",
        )
    return "supplied", "effect"


@dataclass(frozen=True)
class _Axis:
    low: float
    high: float
    ratio: bool
    start: float = _PLOT_LEFT
    end: float = _PLOT_RIGHT

    def x(self, value: float) -> float:
        """Pixel position of an analysis-scale value, clipped to the plot area."""
        share = (min(max(value, self.low), self.high) - self.low) / (self.high - self.low)
        return round(self.start + share * (self.end - self.start), 3)

    def ticks(self) -> list[tuple[float, str]]:
        if self.ratio:
            decades = range(
                math.floor(self.low / math.log(10)), math.ceil(self.high / math.log(10)) + 1
            )
            thinner = [((1,), 2**power) for power in range(8)]
            # Work with logarithms: a padded axis can pass the largest floating-point number.
            for multiples, step in [((1, 2, 5), 1), *thinner]:
                values = [
                    (math.log(multiple) + power * math.log(10), multiple, power)
                    for power in decades
                    if power % step == 0
                    for multiple in multiples
                    if self.low <= math.log(multiple) + power * math.log(10) <= self.high
                ]
                if len(values) <= 8:
                    break
            if len(values) >= 3:
                return [
                    (
                        x,
                        f"{multiple}e{power:+03d}"
                        if abs(power) > 5
                        else f"{multiple * 10.0**power:g}",
                    )
                    for x, multiple, power in values
                ]
        low, high = (
            (math.exp(self.low), math.exp(self.high)) if self.ratio else (self.low, self.high)
        )
        raw = (high - low) / 5
        power = math.floor(math.log10(raw))
        step_size = next(m * 10.0**power for m in (1, 2, 5, 10) if m * 10.0**power >= raw)
        first = math.ceil(low / step_size)
        decimals = max(0, -math.floor(math.log10(step_size)))
        marks = []
        for index in range(first, math.floor(high / step_size) + 1):
            value = index * step_size
            if self.ratio and value <= 0:
                continue
            # Enough digits to tell neighbours apart on an axis far away from zero.
            digits = max(6, math.floor(math.log10(max(abs(value), 1.0))) - power + 1)
            label = f"{value:.{decimals}f}" if abs(value) < 1e6 else f"{value:.{digits}g}"
            marks.append((math.log(value) if self.ratio else value, label.replace("-", "\u2212")))
        return marks


def _axis(result: MetaAnalysisResult) -> _Axis:
    """Cover every estimate, no effect and the pooled interval; clip only far-out limits."""
    ratio = result.options.measure in RATIO_MEASURES
    core = [0.0, *(study.analysis_effect for study in result.studies)]
    halves = [1.96 * study.standard_error for study in result.studies]
    ends = [
        study.analysis_effect + sign * 1.96 * study.standard_error
        for study in result.studies
        for sign in (-1, 1)
    ]
    if result.pooled is not None:
        pooled = [result.pooled.ci_low, result.pooled.ci_high]
        core += [math.log(value) for value in pooled] if ratio else pooled
    if result.prediction_interval is not None:
        limits = [result.prediction_interval.low, result.prediction_interval.high]
        ends += [math.log(value) for value in limits] if ratio else limits
    low, high = min(core), max(core)
    margin = max(1.5 * median(halves), 0.5 * (high - low)) if halves else 1.0
    low, high = max(low - margin, min([*core, *ends])), min(high + margin, max([*core, *ends]))
    if not halves:
        low, high = -1.0, 1.0
    padding = 0.04 * (high - low)
    return _Axis(low - padding, high + padding, ratio)


def _text(
    x: float,
    y: float,
    text: str,
    *,
    anchor: str = "start",
    bold: bool = False,
    fill: str = _INK,
    width: float = math.inf,
) -> str:
    """One line of text, set smaller when its estimated width exceeds ``width``."""
    weight = ' font-weight="bold"' if bold else ""
    size = min(12.0, math.floor(10 * width / _em(text)) / 10) if width < math.inf else 12.0
    return (
        f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" text-anchor="{anchor}"{weight} '
        f'fill="{fill}">{_xml(text)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, color: str, extra: str = "") -> str:
    return (
        f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" '
        f'stroke-width="1.4"{extra}/>'
    )


def _interval_svg(axis: _Axis, low: float, high: float, y: float, color: str) -> list[str]:
    """A horizontal interval; an arrowhead marks a limit that lies outside the axis."""
    x1, x2 = axis.x(low), axis.x(high)
    parts = [_line(x1, y, x2, y, color)]
    if low < axis.low:
        parts.append(f'<path d="M{x1:g} {y:g}l7 -4v8z" fill="{color}"/>')
    if high > axis.high:
        parts.append(f'<path d="M{x2:g} {y:g}l-7 -4v8z" fill="{color}"/>')
    return parts


def _names(result: MetaAnalysisResult) -> list[str]:
    """Study labels, with the study's place in the list where the same label appears twice."""
    labels = [study.label for study in result.studies]
    return [
        f"{label} (study {number})" if labels.count(label) > 1 else label
        for number, label in enumerate(labels, start=1)
    ]


def _egger_line(result: MetaAnalysisResult) -> str:
    sensitivity = result.sensitivity
    if sensitivity is None or sensitivity.egger_test is None:
        return "" if sensitivity is None else sensitivity.egger_note or ""
    test = sensitivity.egger_test
    return (
        f"Egger's test for funnel plot asymmetry: intercept {_plain(test.intercept, 3)} "
        f"(SE {_plain(test.standard_error, 3)}), t({test.df}) = {_plain(test.statistic, 3)}, "
        f"{_p(test.p_value)}."
    )


def _leave_one_out_lines(result: MetaAnalysisResult) -> list[str]:
    """The range of the re-pooled estimates and the studies that change the conclusion."""
    sensitivity = result.sensitivity
    if sensitivity is None or sensitivity.leave_one_out is None:
        return [] if sensitivity is None else [sensitivity.leave_one_out_note or ""]
    measure = result.options.measure
    named = list(zip(sensitivity.leave_one_out, _names(result), strict=True))
    done = [(row.pooled, name) for row, name in named if row.pooled is not None]
    lines = []
    if done:
        low, high = min(done, key=_estimate_of), max(done, key=_estimate_of)
        shown = _format_values((low[0].estimate, high[0].estimate), measure)
        lines.append(
            f"Leave-one-out: {MEASURE_LABELS[measure][1]} from {shown[0]} (without {low[1]}) to "
            f"{shown[1]} (without {high[1]})."
        )
        flags = (
            ("changes whether the 95% interval includes no effect", "changes_interval_conclusion"),
            ("moves the estimate to the other side of no effect", "changes_direction"),
        )
        for text, flag in flags:
            names = [name for row, name in named if getattr(row, flag)]
            if names:
                lines.append(f"Removing one of these studies {text}: {'; '.join(names)}.")
            else:
                lines.append(f"None of the {len(done)} re-fits {text}.")
    failed = [name for row, name in named if row.pooled is None]
    if failed:
        lines.append(f"Leave-one-out not calculated without: {'; '.join(failed)}.")
    return [" ".join(lines)]


def _estimate_of(item: tuple[PooledResult, str]) -> float:
    return item[0].estimate


def _sensitivity_lines(result: MetaAnalysisResult) -> list[str]:
    """Nothing unless the request asked for it."""
    return [line for line in (*_leave_one_out_lines(result), _egger_line(result)) if line]


def _summary_lines(result: MetaAnalysisResult) -> list[str]:
    """The statistics that belong under the plot and in its description."""
    if result.pooled is None or result.heterogeneity is None:
        return [result.pooling_note or "Nothing was pooled.", *_sensitivity_lines(result)]
    spread, pooled = result.heterogeneity, result.pooled
    tau = "" if spread.tau_squared is None else f"tau\u00b2 = {_plain(spread.tau_squared, 4)}; "
    test = "z" if pooled.df is None else f"t({pooled.df})"
    return [
        f"Heterogeneity: {tau}Q = {spread.q:.2f}, df = {spread.df} ({_p(spread.p_value)}); "
        f"I\u00b2 = {spread.i_squared_percent:.1f}%. "
        f"Test of no overall effect: {test} = {_plain(pooled.statistic, 3)} "
        f"({_p(pooled.p_value)}).",
        *_sensitivity_lines(result),
    ]


def _study_notes(result: MetaAnalysisResult) -> list[str]:
    """Each different note once, with the studies it applies to."""
    labels: dict[str, list[str]] = {}
    for study in result.studies:
        for note in study.notes:
            labels.setdefault(note, []).append(
                f"{study.label} *" if study.continuity_corrected else study.label
            )
    return [f"{'; '.join(names)}: {note}" for note, names in labels.items()]


def _description(result: MetaAnalysisResult) -> str:
    """Everything the picture shows, because role=img hides its text from screen readers."""
    options = result.options
    measure = options.measure
    short = MEASURE_LABELS[measure][1]
    parts = []
    names = [study.label for study in result.studies]
    if result.sensitivity is not None:
        names = _names(result)
    for name, study in zip(names, result.studies, strict=True):
        weight = "" if study.weight_percent is None else f", weight {study.weight_percent:.1f}%"
        shown = format_interval(study.estimate, study.ci_low, study.ci_high, measure)
        arms = "supplied effect"
        if study.data.effect is None:
            treatment, control = _arms(study.data)
            arms = f"{options.treatment_label} {treatment}, {options.control_label} {control}"
        notes = "".join(f" {note}" for note in study.notes)
        parts.append(f"{name}: {arms}; {short} {shown}{weight}.{notes}")
    if result.pooled is not None:
        pooled = result.pooled
        shown = format_interval(pooled.estimate, pooled.ci_low, pooled.ci_high, measure)
        parts.append(f"Pooled, {_model_name(result)}: {short} {shown}.")
    if result.prediction_interval is not None:
        limits = result.prediction_interval
        low, high = _format_values((limits.low, limits.high), measure)
        parts.append(f"95% prediction interval {low} to {high}.")
    for side, text in (("Left", options.left_label), ("Right", options.right_label)):
        if text:
            parts.append(f"{side} of no effect: {text}.")
    parts += _summary_lines(result)
    parts += [f"Not included: {item.label}. {item.reason}" for item in result.excluded]
    parts += [*result.methods, *result.cautions, *_sensitivity_notes(result)]
    return " ".join(parts)


def _sensitivity_notes(result: MetaAnalysisResult) -> list[str]:
    sensitivity = result.sensitivity
    return [] if sensitivity is None else [*sensitivity.methods, *sensitivity.cautions]


def _provenance(result: MetaAnalysisResult) -> list[str]:
    """Which saved numbers and which request a picture was drawn from."""
    lines = []
    if result.source is not None:
        lines.append(
            f"Numbers from extraction form version {result.source.form_version} of collection "
            f"{result.source.collection_id}, revision {result.source.collection_revision}."
        )
    return [*lines, f"Request SHA-256: {result.request_sha256}"]


def _footer(notes: Sequence[str], y: float) -> tuple[list[str], float]:
    """Wrapped notes from ``y`` downwards, and where they end; the main cautions are bold."""
    parts = []
    for note in notes:
        important = note in (COMPARABILITY_CAUTION, ASYMMETRY_CAUTION)
        for line in _wrap(note, (_WIDTH - 2 * _LEFT) / 11):
            weight = ' font-weight="bold"' if important else ""
            parts.append(
                f'<text x="{_LEFT}" y="{y:g}" font-size="11"{weight} fill="{_MUTED}">'
                f"{_xml(line)}</text>"
            )
            y += 15
    return parts, y


def _opening(result: MetaAnalysisResult, name: str, description: str, height: int) -> list[str]:
    """The root element with its accessible name, a white page and the two heading lines."""
    options = result.options
    label = MEASURE_LABELS[options.measure][0]
    scale = ", log scale" if options.measure in RATIO_MEASURES else ""
    heading = f"{name.capitalize()} plot: {options.title}"
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_WIDTH} {height}" role="img" '
        f'aria-labelledby="{name}-title {name}-desc" font-family="Arial, Helvetica, sans-serif">',
        f'<title id="{name}-title">{_xml(heading)}</title>',
        f'<desc id="{name}-desc">{_xml(description)}</desc>',
        f'<rect width="{_WIDTH}" height="{height}" fill="#ffffff"/>',
        f'<text x="{_LEFT}" y="28" font-size="17" font-weight="bold" fill="{_INK}">'
        f"{_xml(_fit(options.title, _WIDTH - 2 * _LEFT, 17))}</text>",
        _text(
            _LEFT,
            48,
            f"{label}{scale}: {options.treatment_label} versus {options.control_label}",
            fill=_MUTED,
        ),
    ]


def render_svg(result: MetaAnalysisResult) -> str:
    """A forest plot: squares sized by weight, a pooled diamond, a log axis for ratios."""
    options = result.options
    measure = options.measure
    short = MEASURE_LABELS[measure][1]
    axis = _axis(result)
    rows: list[str] = []
    top = _HEADER
    heaviest = max((study.weight_percent or 0.0 for study in result.studies), default=0.0)
    y = top + _ROW / 2
    for study in result.studies:
        shown = format_interval(study.estimate, study.ci_low, study.ci_high, measure)
        name = study.label + (" *" if study.continuity_corrected else "")
        half = 1.96 * study.standard_error
        center = axis.x(study.analysis_effect)
        side = 8.0
        if study.weight_percent is not None and heaviest > 0:
            side = _SQUARE * math.sqrt(study.weight_percent / heaviest)
        rows += [
            '<g class="study">',
            f"<title>{_xml(f'{study.label}: {short} {shown}')}</title>",
            _text(_LEFT, y + 4, _fit(name, _LABEL_RIGHT - _LEFT, 12)),
            *(
                _text(right, y + 4, _fit(arm, 108, 11), anchor="end", fill=_MUTED)
                for right, arm in zip(_ARM_RIGHTS, _arms(study.data), strict=True)
            ),
            *_interval_svg(
                axis, study.analysis_effect - half, study.analysis_effect + half, y, _INK
            ),
            f'<rect class="weight" x="{center - side / 2:g}" y="{y - side / 2:g}" '
            f'width="{side:g}" height="{side:g}" fill="{_BLUE}"/>',
            # The area shows the weight, so a square too small to see gets a tick instead.
            *([_line(center, y - 4, center, y + 4, _BLUE, _TINY)] if side < 2 else []),
            _text(
                _WEIGHT_RIGHT,
                y + 4,
                "\u2013" if study.weight_percent is None else f"{study.weight_percent:.1f}%",
                anchor="end",
                fill=_MUTED,
            ),
            _text(_EFFECT_RIGHT, y + 4, shown, anchor="end", width=_EFFECT_WIDTH),
            "</g>",
        ]
        y += _ROW
    if not result.studies:
        rows.append(_text(_LEFT, y + 4, "No study has an estimable effect.", fill=_MUTED))
        y += _ROW
    if result.pooled is not None:
        pooled = result.pooled
        ends = (pooled.ci_low, pooled.estimate, pooled.ci_high)
        low, middle, high = (axis.x(math.log(value) if axis.ratio else value) for value in ends)
        shown = format_interval(pooled.estimate, pooled.ci_low, pooled.ci_high, measure)
        rows += [
            _line(_LEFT, y - _ROW / 2, _EFFECT_RIGHT, y - _ROW / 2, "#d1d5db"),
            _text(_LEFT, y + 4, f"Pooled, {_model_name(result)}", bold=True),
            f'<path class="pooled" d="M{low:g} {y:g}L{middle:g} {y - 8:g}L{high:g} {y:g}'
            f'L{middle:g} {y + 8:g}z" fill="{_RED}" stroke="{_RED}" stroke-linejoin="round"/>',
            _text(_WEIGHT_RIGHT, y + 4, "100.0%", anchor="end", fill=_MUTED),
            _text(_EFFECT_RIGHT, y + 4, shown, anchor="end", bold=True, width=_EFFECT_WIDTH),
        ]
        y += _ROW
    if result.prediction_interval is not None:
        limits = result.prediction_interval
        low, high = (
            (math.log(limits.low), math.log(limits.high))
            if axis.ratio
            else (limits.low, limits.high)
        )
        shown = "[{}, {}]".format(*_format_values((limits.low, limits.high), measure))
        rows += [
            _text(_LEFT, y + 4, "95% prediction interval"),
            *_interval_svg(axis, low, high, y, _RED),
            _text(_EFFECT_RIGHT, y + 4, shown, anchor="end", width=_EFFECT_WIDTH),
        ]
        y += _ROW
    bottom = y - _ROW / 2 + 4
    zero = axis.x(0.0)
    plot = [_line(zero, top - 4, zero, bottom, "#9ca3af", ' class="no-effect"')]
    plot.append(_line(_PLOT_LEFT, bottom, _PLOT_RIGHT, bottom, _INK))
    for value, tick in axis.ticks():
        x = axis.x(value)
        plot += [
            _line(x, bottom, x, bottom + 5, _INK),
            _text(x, bottom + 18, tick, anchor="middle"),
        ]
    y = bottom + 34
    sides = (options.left_label, options.right_label)
    if any(sides):
        if sides[0]:
            shortened = _fit(sides[0], zero - _LABEL_RIGHT - 24, 12)
            plot.append(_text(zero - 8, y, f"\u2190 {shortened}", anchor="end", fill=_MUTED))
        if sides[1]:
            shortened = _fit(sides[1], _EFFECT_RIGHT - zero - 24, 12)
            plot.append(_text(zero + 8, y, f"{shortened} \u2192", fill=_MUTED))
        y += 18
    notes = _summary_lines(result)
    notes += _study_notes(result)
    notes += [f"Not included: {item.label}. {item.reason}" for item in result.excluded]
    notes += [" ".join(result.methods), *result.cautions, *_sensitivity_notes(result)]
    footer, y = _footer([*notes, *_provenance(result)], y + 4)
    arms = (options.treatment_label, options.control_label)
    parts = [
        *_opening(result, "forest", _description(result), math.ceil(y + 4)),
        _text(_LEFT, 74, "Study", bold=True),
        *(
            _text(right, 74, _fit(arm, 108, 12), anchor="end", bold=True)
            for right, arm in zip(_ARM_RIGHTS, arms, strict=True)
        ),
        _text(_WEIGHT_RIGHT, 74, "Weight", anchor="end", bold=True),
        _text(_EFFECT_RIGHT, 74, f"{short} [95% CI]", anchor="end", bold=True),
        _line(_LEFT, 80, _EFFECT_RIGHT, 80, "#d1d5db"),
        *plot,
        *rows,
        *footer,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def _influential(result: MetaAnalysisResult) -> frozenset[int]:
    """Positions of the studies whose removal changes the conclusion, if that was requested."""
    rows = None if result.sensitivity is None else result.sensitivity.leave_one_out
    return frozenset(
        row.study_index
        for row in rows or ()
        if row.changes_interval_conclusion or row.changes_direction
    )


def _funnel_key(axis: _Axis, short: str, *, influential: bool) -> list[str]:
    """What each mark means, to the right of the plot."""
    null = "1" if axis.ratio else "0"
    middle = _KEY_LEFT + 14
    rows = [
        ([_point(middle, 0.0, False)], "One study"),
        ([_line(_KEY_LEFT, 0, _KEY_LEFT + 28, 0, _RED)], f"Pooled {short}"),
        ([_line(_KEY_LEFT, 0, _KEY_LEFT + 28, 0, _INK, _DASHED)], "Pseudo 95% limits"),
    ]
    if influential:
        rows.insert(1, ([_point(middle, 0.0, True)], "Its removal changes the conclusion"))
    if axis.low <= 0.0 <= axis.high:
        rows.append(
            ([_line(_KEY_LEFT, 0, _KEY_LEFT + 28, 0, "#9ca3af")], f"No effect ({short} {null})")
        )
    parts = []
    for index, (marks, text) in enumerate(rows):
        y = _FUNNEL_TOP + 14 + index * _ROW
        parts += [f'<g class="key" transform="translate(0 {y})">', *marks]
        parts += [_text(_KEY_LEFT + 38, 4, text), "</g>"]
    if not axis.low <= 0.0 <= axis.high:
        y = _FUNNEL_TOP + 18 + len(rows) * _ROW
        parts.append(
            _text(_KEY_LEFT, y, f"No effect ({short} {null}) is off this axis.", width=272)
        )
    return parts


_DASHED = ' stroke-dasharray="6 4"'


def _point(x: float, y: float, influential: bool) -> str:
    """A circle, or a diamond for a study whose removal changes the conclusion."""
    if influential:
        return f'<path d="M{x - 7:g} {y:g}l7 -7l7 7l-7 7z" fill="{_RED}" stroke="#ffffff"/>'
    return (
        f'<circle cx="{x:g}" cy="{y:g}" r="5" fill="{_BLUE}" fill-opacity="0.75" stroke="#ffffff"/>'
    )


def _funnel_axis(result: MetaAnalysisResult, center: float, deepest: float) -> _Axis:
    """Cover every estimate and the funnel; no effect too unless that would halve the scale."""
    effects = [study.analysis_effect for study in result.studies]
    half = normal_quantile(0.975) * deepest
    low, high = min(center - half, *effects), max(center + half, *effects)
    if low - (high - low) <= 0.0 <= high + (high - low):
        low, high = min(low, 0.0), max(high, 0.0)
    padding = 0.04 * (high - low)
    ratio = result.options.measure in RATIO_MEASURES
    return _Axis(low - padding, high + padding, ratio, _FUNNEL_LEFT, _FUNNEL_RIGHT)


def render_funnel_svg(result: MetaAnalysisResult) -> str:
    """A funnel plot: each effect against its standard error, most precise studies at the top."""
    options, pooled = result.options, result.pooled
    if pooled is None:
        raise CollectionError(
            "funnel_plot_unavailable",
            "A funnel plot needs a pooled estimate as its centre. "
            f"{result.pooling_note or 'Nothing was pooled.'}",
            422,
        )
    short = MEASURE_LABELS[options.measure][1]
    center = pooled.analysis_effect
    deepest = 1.05 * max(study.standard_error for study in result.studies)
    axis = _funnel_axis(result, center, deepest)
    # The same scale turned downwards: 0 at the top, the largest standard error at the bottom.
    depth = _Axis(0.0, deepest, False, _FUNNEL_TOP, _FUNNEL_BOTTOM)
    half = normal_quantile(0.975) * deepest
    apex, left, right = (axis.x(value) for value in (center, center - half, center + half))
    plot = [
        f'<path class="funnel" d="M{left:g} {_FUNNEL_BOTTOM}L{apex:g} {_FUNNEL_TOP}'
        f'L{right:g} {_FUNNEL_BOTTOM}z" fill="#f3f4f6"/>'
    ]
    for value, tick in axis.ticks():
        x = axis.x(value)
        plot += [
            _line(x, _FUNNEL_BOTTOM, x, _FUNNEL_BOTTOM + 5, _INK),
            _text(x, _FUNNEL_BOTTOM + 19, tick, anchor="middle"),
        ]
    for value, tick in depth.ticks():
        y = depth.x(value)
        plot += [
            _line(_FUNNEL_LEFT - 5, y, _FUNNEL_LEFT, y, _INK),
            _text(_FUNNEL_LEFT - 9, y + 4, tick, anchor="end", width=52),
        ]
    if axis.low <= 0.0 <= axis.high:
        zero = axis.x(0.0)
        plot.append(_line(zero, _FUNNEL_TOP, zero, _FUNNEL_BOTTOM, "#9ca3af", ' class="no-effect"'))
    plot += [
        _line(left, _FUNNEL_BOTTOM, apex, _FUNNEL_TOP, _INK, f' class="limit"{_DASHED}'),
        _line(apex, _FUNNEL_TOP, right, _FUNNEL_BOTTOM, _INK, f' class="limit"{_DASHED}'),
        _line(apex, _FUNNEL_TOP, apex, _FUNNEL_BOTTOM, _RED, ' class="pooled"'),
        _line(_FUNNEL_LEFT, _FUNNEL_TOP, _FUNNEL_LEFT, _FUNNEL_BOTTOM, _INK),
        _line(_FUNNEL_LEFT, _FUNNEL_BOTTOM, _FUNNEL_RIGHT, _FUNNEL_BOTTOM, _INK),
    ]
    influential = _influential(result)
    spoken = []
    for index, study in enumerate(result.studies):
        shown = format_interval(study.estimate, study.ci_low, study.ci_high, options.measure)
        text = (
            f"Study {index + 1} of {len(result.studies)}, {study.label}: {short} {shown}, "
            f"standard error {_plain(study.standard_error, 3)}"
        )
        if index in influential:
            text += "; its removal changes the conclusion"
        spoken.append(f"{text}.")
        plot += [
            '<g class="study">',
            f"<title>{_xml(text)}</title>",
            _point(
                axis.x(study.analysis_effect), depth.x(study.standard_error), index in influential
            ),
            "</g>",
        ]
    middle = (_FUNNEL_TOP + _FUNNEL_BOTTOM) / 2
    scale = " (log scale)" if axis.ratio else ""
    of_what = f"Standard error of {'log ' if axis.ratio else ''}{short}"
    plot += [
        _text(
            (_FUNNEL_LEFT + _FUNNEL_RIGHT) / 2,
            _FUNNEL_BOTTOM + 40,
            f"{short}{scale}",
            anchor="middle",
        ),
        f'<text transform="translate({_LEFT + 10} {middle:g}) rotate(-90)" font-size="12" '
        f'text-anchor="middle" fill="{_INK}">{_xml(of_what)}</text>',
    ]
    shown = format_interval(pooled.estimate, pooled.ci_low, pooled.ci_high, options.measure)
    notes = [
        f"Centre line: pooled effect, {_model_name(result)}, {short} {shown}, "
        f"{len(result.studies)} studies. Dashed lines: this effect \u00b1 1.96 standard errors. If "
        "all studies estimated one common effect and none were missing, about 95% of them would "
        "lie between the dashed lines.",
        *_summary_lines(result),
        ASYMMETRY_CAUTION,
    ]
    cautions = [note for note in _sensitivity_notes(result) if note != ASYMMETRY_CAUTION]
    if len(result.studies) < MIN_ASYMMETRY_STUDIES:
        notes.append("With fewer than 10 studies, the shape of a funnel plot is hard to interpret.")
    notes += [f"Not included: {item.label}. {item.reason}" for item in result.excluded]
    notes += [" ".join(result.methods), *result.cautions, *cautions]
    footer, y = _footer([*notes, *_provenance(result)], _FUNNEL_BOTTOM + 66)
    description = " ".join([*spoken, *notes])
    parts = [
        *_opening(result, "funnel", description, math.ceil(y + 4)),
        *plot,
        *_funnel_key(axis, short, influential=bool(influential)),
        *footer,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def render_csv(result: MetaAnalysisResult) -> str:
    """One row per study, exclusion, pooled estimate and prediction interval.

    With ``sensitivity`` also one row per omitted study and one for Egger's test.
    """
    options = result.options
    common: dict[str, str | int | float | bool | None] = {
        "schema_version": result.schema_version,
        "csv_text_encoding": "apostrophe-prefix-v1",
        "measure": options.measure,
        "model": options.model,
        "tau2_method": options.tau2_method if options.model == "random" else None,
        "interval_method": options.interval_method,
        "request_sha256": result.request_sha256,
    }

    def inputs(data: StudyData | None) -> dict[str, int | float]:
        raw = None if data is None else (data.counts or data.continuous)
        return {} if raw is None else raw.model_dump()

    rows: list[dict[str, str | int | float | bool | None]] = []
    for study in result.studies:
        rows.append(
            {
                "row_type": "study",
                "label": study.label,
                "document_id": None if study.evidence is None else study.evidence.document_id,
                **inputs(study.data),
                "estimate": study.estimate,
                "ci_low": study.ci_low,
                "ci_high": study.ci_high,
                "analysis_effect": study.analysis_effect,
                "standard_error": study.standard_error,
                "weight_percent": study.weight_percent,
                "continuity_corrected": study.continuity_corrected,
                "note": " ".join(study.notes) or None,
            }
        )
    for item in result.excluded:
        rows.append(
            {
                "row_type": "excluded",
                "label": item.label,
                "document_id": item.document_id,
                **inputs(item.data),
                "exclusion_code": item.code,
                "note": item.reason,
            }
        )
    pooled, spread = result.pooled, result.heterogeneity
    if pooled is None or spread is None:
        note = " ".join([result.pooling_note or "Nothing was pooled.", *result.cautions])
        rows.append({"row_type": "not_pooled", "label": "Pooled", "note": note})
    else:
        rows.append(
            {
                "row_type": "pooled",
                "label": "Pooled",
                "estimate": pooled.estimate,
                "ci_low": pooled.ci_low,
                "ci_high": pooled.ci_high,
                "analysis_effect": pooled.analysis_effect,
                "standard_error": pooled.standard_error,
                "weight_percent": 100.0,
                "p_value": pooled.p_value,
                "q": spread.q,
                "q_df": spread.df,
                "q_p_value": spread.p_value,
                "i_squared_percent": spread.i_squared_percent,
                "tau_squared": spread.tau_squared,
                "note": " ".join(result.cautions),
            }
        )
    if result.prediction_interval is not None:
        rows.append(
            {
                "row_type": "prediction_interval",
                "label": "95% prediction interval",
                "ci_low": result.prediction_interval.low,
                "ci_high": result.prediction_interval.high,
            }
        )
    rows += _sensitivity_rows(result)
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        merged = {**common, **row}
        writer.writerow([csv_cell(merged.get(column)) for column in CSV_COLUMNS])
    return output.getvalue()


def _sensitivity_rows(
    result: MetaAnalysisResult,
) -> list[dict[str, str | int | float | bool | None]]:
    sensitivity = result.sensitivity
    if sensitivity is None:
        return []
    rows: list[dict[str, str | int | float | bool | None]] = []
    for item in sensitivity.leave_one_out or ():
        row: dict[str, str | int | float | bool | None] = {
            "row_type": "leave_one_out",
            "label": item.label,
            "document_id": item.document_id,
            "note": item.note,
        }
        if item.pooled is not None and item.heterogeneity is not None:
            place = f"study {item.study_index + 1} of {len(result.studies)}"
            notes = [f"All studies except this one ({place})."]
            if item.changes_interval_conclusion:
                notes.append("Changes whether the interval includes no effect.")
            if item.changes_direction:
                notes.append("Moves the estimate to the other side of no effect.")
            row |= {
                "estimate": item.pooled.estimate,
                "ci_low": item.pooled.ci_low,
                "ci_high": item.pooled.ci_high,
                "analysis_effect": item.pooled.analysis_effect,
                "standard_error": item.pooled.standard_error,
                "p_value": item.pooled.p_value,
                "q": item.heterogeneity.q,
                "q_df": item.heterogeneity.df,
                "q_p_value": item.heterogeneity.p_value,
                "i_squared_percent": item.heterogeneity.i_squared_percent,
                "tau_squared": item.heterogeneity.tau_squared,
                "note": " ".join(notes),
            }
        rows.append(row)
    if sensitivity.leave_one_out is None:
        rows.append(
            {
                "row_type": "leave_one_out",
                "label": "Not calculated",
                "note": sensitivity.leave_one_out_note,
            }
        )
    test = sensitivity.egger_test
    # The intercept is not an effect estimate, so it stays out of the numeric effect columns.
    result_text = (
        sensitivity.egger_note
        if test is None
        else f"Intercept {test.intercept!r}; standard error {test.standard_error!r}; "
        f"t {test.statistic!r}; df {test.df}."
    )
    rows.append(
        {
            "row_type": "egger_test",
            "label": "Egger's test",
            "p_value": None if test is None else test.p_value,
            "note": " ".join([result_text or "", *sensitivity.cautions]).strip(),
        }
    )
    return rows


_RENDERERS = {"svg": render_svg, "funnel": render_funnel_svg, "csv": render_csv}


def export_meta_analysis(
    result: MetaAnalysisResult, format: MetaAnalysisFormat = "json"
) -> MetaAnalysisDownload:
    """Serialize one result; API and Python callers get identical text."""
    if format == "json":
        # Without a sensitivity request the text is what it was before that field existed.
        unused = {"sensitivity"} if result.sensitivity is None else None
        values = result.model_dump(mode="json", exclude=unused)
        content = json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    else:
        content = _RENDERERS[format](result)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", display_text(result.options.title)).strip("-")[:60]
    ending = "-funnel.svg" if format == "funnel" else f".{format}"
    return MetaAnalysisDownload(
        content=content,
        media_type=MEDIA_TYPES[format],
        filename=f"{slug or 'meta-analysis'}-{result.request_sha256[:12]}{ending}",
    )


__all__: Sequence[str] = (
    "MetaAnalysisDownload",
    "MetaAnalysisFormat",
    "export_meta_analysis",
    "format_interval",
    "render_csv",
    "render_funnel_svg",
    "render_svg",
)

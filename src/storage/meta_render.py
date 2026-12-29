"""Render a meta-analysis result as JSON, a standalone SVG forest plot, or CSV."""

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
    COMPARABILITY_CAUTION,
    MEASURE_LABELS,
    RATIO_MEASURES,
    EffectMeasure,
    MetaAnalysisResult,
    StudyData,
)
from storage.prisma_render import _em, _wrap, _xml, display_text

MetaAnalysisFormat = Literal["json", "svg", "csv"]
MEDIA_TYPES: dict[MetaAnalysisFormat, str] = {
    "json": "application/json",
    "svg": "image/svg+xml",
    "csv": "text/csv; charset=utf-8",
}

_WIDTH = 1120
_LEFT, _LABEL_RIGHT = 20, 262
_ARM_RIGHTS = (376, 490)
_PLOT_LEFT, _PLOT_RIGHT = 516, 838
_WEIGHT_RIGHT, _EFFECT_RIGHT = 898, 1100
_EFFECT_WIDTH = _EFFECT_RIGHT - _WEIGHT_RIGHT - 10
_HEADER, _ROW, _SQUARE = 84, 24, 16.0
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

    def x(self, value: float) -> float:
        """Pixel position of an analysis-scale value, clipped to the plot area."""
        share = (min(max(value, self.low), self.high) - self.low) / (self.high - self.low)
        return round(_PLOT_LEFT + share * (_PLOT_RIGHT - _PLOT_LEFT), 3)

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
            label = f"{value:.{decimals}f}" if abs(value) < 1e6 else f"{value:g}"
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


def _summary_lines(result: MetaAnalysisResult) -> list[str]:
    """The statistics that belong under the plot and in its description."""
    if result.pooled is None or result.heterogeneity is None:
        return [result.pooling_note or "Nothing was pooled."]
    spread, pooled = result.heterogeneity, result.pooled
    tau = "" if spread.tau_squared is None else f"tau\u00b2 = {_plain(spread.tau_squared, 4)}; "
    test = "z" if pooled.df is None else f"t({pooled.df})"
    return [
        f"Heterogeneity: {tau}Q = {spread.q:.2f}, df = {spread.df} ({_p(spread.p_value)}); "
        f"I\u00b2 = {spread.i_squared_percent:.1f}%. "
        f"Test of no overall effect: {test} = {_plain(pooled.statistic, 3)} ({_p(pooled.p_value)})."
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
    for study in result.studies:
        weight = "" if study.weight_percent is None else f", weight {study.weight_percent:.1f}%"
        shown = format_interval(study.estimate, study.ci_low, study.ci_high, measure)
        arms = "supplied effect"
        if study.data.effect is None:
            treatment, control = _arms(study.data)
            arms = f"{options.treatment_label} {treatment}, {options.control_label} {control}"
        notes = "".join(f" {note}" for note in study.notes)
        parts.append(f"{study.label}: {arms}; {short} {shown}{weight}.{notes}")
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
    parts += [*result.methods, *result.cautions]
    return " ".join(parts)


def render_svg(result: MetaAnalysisResult) -> str:
    """A forest plot: squares sized by weight, a pooled diamond, a log axis for ratios."""
    options = result.options
    measure = options.measure
    label, short = MEASURE_LABELS[measure]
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
    notes += [" ".join(result.methods), *result.cautions]
    if result.source is not None:
        notes.append(
            f"Numbers from extraction form version {result.source.form_version} of collection "
            f"{result.source.collection_id}, revision {result.source.collection_revision}."
        )
    notes.append(f"Request SHA-256: {result.request_sha256}")
    footer = []
    y += 4
    for note in notes:
        important = note == COMPARABILITY_CAUTION
        for line in _wrap(note, (_WIDTH - 2 * _LEFT) / 11):
            weight = ' font-weight="bold"' if important else ""
            footer.append(
                f'<text x="{_LEFT}" y="{y:g}" font-size="11"{weight} fill="{_MUTED}">'
                f"{_xml(line)}</text>"
            )
            y += 15
    height = math.ceil(y + 4)
    heading = f"Forest plot: {options.title}"
    arms = (options.treatment_label, options.control_label)
    scale = ", log scale" if axis.ratio else ""
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_WIDTH} {height}" role="img" '
        'aria-labelledby="forest-title forest-desc" font-family="Arial, Helvetica, sans-serif">',
        f'<title id="forest-title">{_xml(heading)}</title>',
        f'<desc id="forest-desc">{_xml(_description(result))}</desc>',
        f'<rect width="{_WIDTH}" height="{height}" fill="#ffffff"/>',
        f'<text x="{_LEFT}" y="28" font-size="17" font-weight="bold" fill="{_INK}">'
        f"{_xml(_fit(options.title, _WIDTH - 2 * _LEFT, 17))}</text>",
        _text(_LEFT, 48, f"{label}{scale}: {arms[0]} versus {arms[1]}", fill=_MUTED),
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


def render_csv(result: MetaAnalysisResult) -> str:
    """One row per study, exclusion, pooled estimate and prediction interval."""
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
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        merged = {**common, **row}
        writer.writerow([csv_cell(merged.get(column)) for column in CSV_COLUMNS])
    return output.getvalue()


_RENDERERS = {"svg": render_svg, "csv": render_csv}


def export_meta_analysis(
    result: MetaAnalysisResult, format: MetaAnalysisFormat = "json"
) -> MetaAnalysisDownload:
    """Serialize one result; API and Python callers get identical text."""
    if format == "json":
        content = (
            json.dumps(
                result.model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False
            )
            + "\n"
        )
    else:
        content = _RENDERERS[format](result)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", display_text(result.options.title)).strip("-")[:60]
    return MetaAnalysisDownload(
        content=content,
        media_type=MEDIA_TYPES[format],
        filename=f"{slug or 'meta-analysis'}-{result.request_sha256[:12]}.{format}",
    )


__all__: Sequence[str] = (
    "MetaAnalysisDownload",
    "MetaAnalysisFormat",
    "export_meta_analysis",
    "format_interval",
    "render_csv",
    "render_svg",
)

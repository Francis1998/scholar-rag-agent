"""Render Cochrane Risk-of-Bias summaries as JSON, robvis-ready CSV, Markdown, and SVG."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from html import escape
from typing import Literal

from storage.csv_export import csv_cell
from storage.risk_of_bias import (
    TOOL_DOMAINS,
    BiasJudgment,
    RiskOfBiasSummary,
    RiskOfBiasTool,
    SQLiteRiskOfBias,
)

RiskOfBiasFormat = Literal["json", "csv", "markdown", "svg"]

_JUDGMENT_COLORS: dict[str, tuple[str, str, str]] = {
    "low": ("#16a34a", "+", "Low"),
    "some_concerns": ("#eab308", "-", "Some concerns"),
    "moderate": ("#eab308", "-", "Moderate"),
    "high": ("#dc2626", "X", "High"),
    "serious": ("#dc2626", "X", "Serious"),
    "critical": ("#7f1d1d", "!", "Critical"),
    "no_information": ("#64748b", "?", "No info"),
}


@dataclass(frozen=True)
class RiskOfBiasDownload:
    """Serialized Risk-of-Bias artifact ready for HTTP download."""

    content: str
    media_type: str
    filename: str


def render_csv(summary: RiskOfBiasSummary) -> str:
    """Render a formula-safe CSV compatible with the ``robvis`` R package and spreadsheets."""
    domain_keys = [key for key, _ in TOOL_DOMAINS[summary.tool]]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    headers = [
        "Study",
        "DocumentID",
        "Status",
        *[f"D{idx}" for idx in range(1, len(domain_keys) + 1)],
        "Overall",
        "Reviewers",
    ]
    writer.writerow(headers)
    for study in summary.studies:
        domain_vals = [
            _JUDGMENT_COLORS[study.effective_domains[k]][2]
            if study.effective_domains is not None
            else ""
            for k in domain_keys
        ]
        overall_val = (
            _JUDGMENT_COLORS[study.effective_overall][2]
            if study.effective_overall is not None
            else ""
        )
        writer.writerow(
            [
                csv_cell(study.title),
                csv_cell(study.document_id),
                csv_cell(study.status),
                *[csv_cell(val) for val in domain_vals],
                csv_cell(overall_val),
                csv_cell("; ".join(study.reviewers)),
            ]
        )
    return buf.getvalue()


def render_markdown(summary: RiskOfBiasSummary) -> str:
    """Render a publication-ready Markdown traffic-light summary table."""
    domain_pairs = TOOL_DOMAINS[summary.tool]
    domain_keys = [key for key, _ in domain_pairs]
    title = "Cochrane RoB 2" if summary.tool == "rob2" else "Cochrane ROBINS-I"
    lines = [
        f"# {title} Risk-of-Bias Summary: {summary.collection_name}",
        "",
        f"- Collection: `{summary.collection_id}`",
        f"- Assessed studies: {summary.assessed_studies}/{summary.total_studies}",
        f"- Digest: `{summary.summary_digest[:16]}`",
    ]
    if summary.inter_rater_agreement is not None:
        agree = summary.inter_rater_agreement
        lines.append(
            f"- Dual-reviewer agreement: observed={agree.observed_agreement}, "
            f"kappa={agree.kappa} ({agree.landis_koch_band or agree.kappa_undefined_reason})"
        )
    lines.append("")
    cols = ["Study", "Status", *[f"D{idx}" for idx in range(1, len(domain_keys) + 1)], "Overall"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for study in summary.studies:
        cells = [
            study.title.replace("|", "\\|"),
            study.status,
            *[
                _JUDGMENT_COLORS[study.effective_domains[k]][2]
                if study.effective_domains is not None
                else "—"
                for k in domain_keys
            ],
            _JUDGMENT_COLORS[study.effective_overall][2]
            if study.effective_overall is not None
            else "—",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Domains")
    for idx, (key, label) in enumerate(domain_pairs, start=1):
        counts = ", ".join(
            f"{lvl}={summary.domain_distribution[key][lvl]}" for lvl in summary.judgment_scale
        )
        lines.append(f"- **D{idx}** (`{key}`): {label} ({counts})")
    return "\n".join(lines) + "\n"


def _badge(cx: int, cy: int, judgment: BiasJudgment | None) -> str:
    if judgment is None:
        return (
            f'<circle cx="{cx}" cy="{cy}" r="11" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>'
            f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" font-size="11" '
            f'font-family="sans-serif" fill="#475569">…</text>'
        )
    fill, symbol, _ = _JUDGMENT_COLORS[judgment]
    return (
        f'<circle cx="{cx}" cy="{cy}" r="11" fill="{fill}"/>'
        f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'font-family="sans-serif" fill="#ffffff">{escape(symbol)}</text>'
    )


def render_svg(summary: RiskOfBiasSummary) -> str:
    """Render a standalone, XML-escaped ``robvis``-style traffic-light SVG plot."""
    domain_pairs = TOOL_DOMAINS[summary.tool]
    domain_keys = [key for key, _ in domain_pairs]
    n_cols = len(domain_keys) + 1  # domains + overall
    left_w = 270
    col_w = 64
    row_h = 34
    header_h = 74
    legend_h = 44
    width = left_w + n_cols * col_w + 32
    rows = max(1, len(summary.studies))
    height = header_h + rows * row_h + legend_h + 20
    title = "Cochrane RoB 2" if summary.tool == "rob2" else "Cochrane ROBINS-I"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)} traffic-light plot">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="26" font-size="16" font-weight="bold" font-family="sans-serif" '
        f'fill="#0f172a">{escape(title)}: {escape(summary.collection_name[:44])}</text>',
        f'<text x="16" y="44" font-size="11" font-family="sans-serif" fill="#475569">'
        f"Assessed {summary.assessed_studies}/{summary.total_studies} studies · "
        f"digest {escape(summary.summary_digest[:12])}</text>",
        '<text x="16" y="64" font-size="12" font-weight="bold" font-family="sans-serif" '
        'fill="#334155">Study</text>',
    ]
    for idx in range(len(domain_keys)):
        cx = left_w + idx * col_w + col_w // 2
        parts.append(
            f'<text x="{cx}" y="64" text-anchor="middle" font-size="12" font-weight="bold" '
            f'font-family="sans-serif" fill="#334155">D{idx + 1}</text>'
        )
    ov_cx = left_w + len(domain_keys) * col_w + col_w // 2
    parts.append(
        f'<text x="{ov_cx}" y="64" text-anchor="middle" font-size="12" font-weight="bold" '
        f'font-family="sans-serif" fill="#0f172a">Overall</text>'
    )
    parts.append(
        f'<line x1="16" y1="{header_h}" x2="{width - 16}" y2="{header_h}" '
        f'stroke="#cbd5e1" stroke-width="1"/>'
    )

    if not summary.studies:
        parts.append(
            f'<text x="16" y="{header_h + 22}" font-size="12" font-family="sans-serif" '
            f'fill="#64748b">No studies in collection.</text>'
        )
    else:
        for row_idx, study in enumerate(summary.studies):
            y_top = header_h + row_idx * row_h
            cy = y_top + row_h // 2
            if row_idx % 2 == 1:
                parts.append(
                    f'<rect x="12" y="{y_top}" width="{width - 24}" '
                    f'height="{row_h}" fill="#f8fafc"/>'
                )
            label = study.title if len(study.title) <= 34 else study.title[:33] + "…"
            parts.append(
                f'<text x="16" y="{cy + 4}" font-size="12" font-family="sans-serif" '
                f'fill="#0f172a">{escape(label)}</text>'
            )
            for col_idx, key in enumerate(domain_keys):
                cx = left_w + col_idx * col_w + col_w // 2
                judgment = (
                    study.effective_domains[key] if study.effective_domains is not None else None
                )
                parts.append(_badge(cx, cy, judgment))
            parts.append(_badge(ov_cx, cy, study.effective_overall))

    legend_y = header_h + rows * row_h + 26
    lx = 16
    for level in summary.judgment_scale:
        fill, symbol, text_label = _JUDGMENT_COLORS[level]
        parts.append(f'<circle cx="{lx + 7}" cy="{legend_y - 4}" r="7" fill="{fill}"/>')
        parts.append(
            f'<text x="{lx + 7}" y="{legend_y - 1}" text-anchor="middle" font-size="9" '
            f'font-weight="bold" font-family="sans-serif" fill="#ffffff">{escape(symbol)}</text>'
        )
        parts.append(
            f'<text x="{lx + 19}" y="{legend_y}" font-size="11" font-family="sans-serif" '
            f'fill="#334155">{escape(text_label)}</text>'
        )
        lx += 28 + len(text_label) * 7
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def export_risk_of_bias(
    store: SQLiteRiskOfBias,
    collection_id: str,
    *,
    tool: RiskOfBiasTool = "rob2",
    format: RiskOfBiasFormat = "json",
) -> RiskOfBiasDownload:
    """Build and serialize one Risk-of-Bias download in the requested format."""
    summary = store.summarize(collection_id, tool=tool)
    stem = f"{collection_id}-{tool}-risk-of-bias"
    if format == "json":
        return RiskOfBiasDownload(
            content=summary.model_dump_json(indent=2),
            media_type="application/json",
            filename=f"{stem}.json",
        )
    if format == "csv":
        return RiskOfBiasDownload(
            content=render_csv(summary),
            media_type="text/csv; charset=utf-8",
            filename=f"{stem}.csv",
        )
    if format == "markdown":
        return RiskOfBiasDownload(
            content=render_markdown(summary),
            media_type="text/markdown; charset=utf-8",
            filename=f"{stem}.md",
        )
    return RiskOfBiasDownload(
        content=render_svg(summary),
        media_type="image/svg+xml; charset=utf-8",
        filename=f"{stem}.svg",
    )

"""Offline MultiplicityAdjustmentCueExtractor extraction.

Detects advisory cues from title/abstract/methods via deterministic patterns.
Never calls the network. Distinct from PValueHintExtractor and SubgroupAnalysisCueExtractor.
Fills an Elicit / Consensus / CONSORT evidence-methods gap.
Optional later narrative can use GPT-6.2 Astra / Claude Opus 5.5 / Gemini 4 Neon /
Kimi K3.1 Pro.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_TEXT_FIELDS = ("abstract", "title", "summary", "methods", "method", "results", "discussion")

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "bonferroni",
        re.compile(
            r"\bBonferroni\b|\bbonferroni[- ]correct",
            re.IGNORECASE,
        ),
    ),
    (
        "fdr_bh",
        re.compile(
            r"\bfalse discovery rate\b|\bBenjamini[- ]Hochberg\b|\bFDR\b",
            re.IGNORECASE,
        ),
    ),
    (
        "multiplicity_adjustment",
        re.compile(
            r"\bmultiplicity (?:adjustment|correction)\b|"
            r"\bmultiple[- ]testing correction\b|"
            r"\bfamily[- ]wise error\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class MultiplicityAdjustmentCue:
    """Advisory cues for one paper row."""

    paper_id: str
    adjustment_kind: str | None
    cues: tuple[str, ...]
    matched: tuple[str, ...]
    flagged: bool


class MultiplicityAdjustmentCueExtractor:
    """Extract offline evidence cues."""

    def extract(self, papers: Sequence[dict[str, object]]) -> tuple[MultiplicityAdjustmentCue, ...]:
        """Return cues for ``papers``."""

        if not papers:
            return ()
        results: list[MultiplicityAdjustmentCue] = []
        for index, paper in enumerate(papers):
            paper_id = self._resolve_id(paper, index)
            text = self._collect_text(paper)
            cues: list[str] = []
            matched: list[str] = []
            kind: str | None = None
            if text:
                for label, pattern in _PATTERNS:
                    match = pattern.search(text)
                    if not match:
                        continue
                    cues.append(label)
                    matched.append(match.group(0).strip())
                    if kind is None:
                        kind = label
            results.append(
                MultiplicityAdjustmentCue(
                    paper_id=paper_id,
                    adjustment_kind=kind,
                    cues=tuple(cues),
                    matched=tuple(matched),
                    flagged=bool(cues),
                )
            )
        return tuple(results)

    @staticmethod
    def _resolve_id(paper: dict[str, object], index: int) -> str:
        for key in ("paper_id", "id", "doi", "document_id"):
            value = paper.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return f"paper-{index}"

    @staticmethod
    def _collect_text(paper: dict[str, object]) -> str:
        parts: list[str] = []
        for key in _TEXT_FIELDS:
            value = paper.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        return "\n".join(parts)

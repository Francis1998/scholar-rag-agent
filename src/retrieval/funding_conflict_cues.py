"""Offline FundingConflictCueExtractor extraction.

Detects advisory cues from title/abstract/methods via deterministic patterns.
Never calls the network. Distinct from OpenDataAvailabilityFlagger and RetractionFlagger.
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
        "industry_funded",
        re.compile(
            r"\bindustry[- ]funded\b|\bsponsored by (?:Pfizer|Novartis|Merck|Roche|AstraZeneca)\b|"
            r"\bpharmaceutical (?:company )?sponsor",
            re.IGNORECASE,
        ),
    ),
    (
        "conflict_of_interest",
        re.compile(
            r"\bconflicts? of interest\b|\bcompeting interests\b|\bCOI disclosure\b",
            re.IGNORECASE,
        ),
    ),
    (
        "author_employee",
        re.compile(
            r"\bauthors? (?:are|were) employees?\b|\bemployee(?:s)? of the sponsor\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class FundingConflictCue:
    """Advisory cues for one paper row."""

    paper_id: str
    cue_kind: str | None
    cues: tuple[str, ...]
    matched: tuple[str, ...]
    flagged: bool


class FundingConflictCueExtractor:
    """Extract offline evidence cues."""

    def extract(self, papers: Sequence[dict[str, object]]) -> tuple[FundingConflictCue, ...]:
        """Return cues for ``papers``."""

        if not papers:
            return ()
        results: list[FundingConflictCue] = []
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
                FundingConflictCue(
                    paper_id=paper_id,
                    cue_kind=kind,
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

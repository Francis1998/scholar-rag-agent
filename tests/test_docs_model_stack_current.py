"""Guard user-facing prose against retired model-stack boilerplate.

Guides, module docstrings, and rendered markdown footers used to advertise
"GPT-5.5 / Claude Sonnet 4.6 / Gemini 3.x / Kimi K2" long after providers moved
to GPT-6, Claude 5.5, Gemini 4, and Kimi K3.1. Superseded models stay
available but may only be named beside their successors: Claude Fable 5.2
replaced Fable 5.1 on 2026-11-09, and on 2026-11-17 GPT-6.2 Astra replaced
GPT-6 Astra and GPT-6.2 Sol replaced GPT-6.1 Sol; GPT-6 Astra may no longer head
a "GPT-6 Astra / ..." compatible-model list. A line that enumerates Gemini 4
Carbon and Hydrogen must also name Neon (2026-11-18). Gemini Helium succeeded Gemini 4
Hydrogen on 2026-12-18, so nothing may still recommend upgrading to Hydrogen, and each
configuration reference must name ``gemini-helium``. Google deprecated Gemini 4
Argon on 2026-12-01 and serves it with Carbon from 2026-12-15, so every
paragraph or table row naming Argon must call it deprecated.
The defaults tables in README, both configuration references, and the provider
guide must name exactly the IDs in ``llm.defaults``, and the guide's dated
lineup must keep the GPT-6.2, Neon, Carbon and deprecated Argon rows with their
sourced list prices.
Historical records (CHANGELOG, daily improvement and PR logs) are exempt;
tests are not scanned.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from llm.defaults import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_KIMI_MODEL,
    DEFAULT_OPENAI_MODEL,
)

ROOT = Path(__file__).resolve().parents[1]

RETIRED_PROSE = re.compile(
    r"\bGPT-5\.5\b|\bGPT-4o\b|\bClaude\s+(?:Sonnet|Opus)\s+4\.\d\b"
    r"|\bSonnet\s+4\.6\b|\bKimi\s+K2\b(?!\.\d)|\bGemini\s+2\.5\b"
)
# A line matching the first pattern must also match the second.
REQUIRED_COMPANIONS = {
    "claude-fable-5-1": (
        re.compile(r"\bFable\s+5\.1\b|\bclaude-fable-5-1\b"),
        re.compile(r"\bFable\s+5\.2\b|\bclaude-fable-5-2\b"),
    ),
    "gpt-6-astra": (
        re.compile(r"\bgpt-6-astra\b"),
        re.compile(r"\bgpt-6\.2-astra\b"),
    ),
    "gpt-6.1-sol": (
        re.compile(r"\b6\.1\s+Sol\b|\bgpt-6\.1-sol\b"),
        re.compile(r"\b6\.2\s+Sol\b|\bgpt-6\.2-sol\b"),
    ),
    "gemini-4-lineup": (
        re.compile(
            r"(?:\bCarbon\b|gemini-4-carbon).*(?:\bHydrogen\b|gemini-4-hydrogen)"
            r"|(?:\bHydrogen\b|gemini-4-hydrogen).*(?:\bCarbon\b|gemini-4-carbon)"
        ),
        re.compile(r"\bNeon\b|\bgemini-4-neon\b"),
    ),
}
# The superseded flagship heading a "GPT-6 Astra / Claude ..." list, even when the list
# wraps across lines, bold markers, or implicitly concatenated string literals.
STALE_LIST_HEAD = re.compile(r"\bGPT-6\s+Astra[\s*\"#>]*[/,][\s*\"#>]*Claude\b")
DEPRECATED_ARGON = re.compile(r"\bArgon\b|\bgemini-4-argon\b")

EXEMPT = {
    Path("CHANGELOG.md"),
    Path("DAILY_IMPROVEMENTS.md"),
    Path("docs/PULL_SHARK_LOG.md"),
}


def _prose_files() -> list[Path]:
    """Return the user-facing docs and non-test sources to scan."""
    files = [*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md")]
    files += [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/**/*.py")]
    return sorted(p for p in files if p.relative_to(ROOT) not in EXEMPT)


def test_scan_covers_guides_and_sources() -> None:
    """The guard must actually see the guide catalog and retrieval sources."""
    rels = {p.relative_to(ROOT).as_posix() for p in _prose_files()}

    assert "README.md" in rels
    assert "src/retrieval/related_works.py" in rels
    assert sum(r.startswith("docs/guides/") for r in rels) > 100


def test_no_retired_model_stack_in_prose() -> None:
    """Docs, docstrings, and rendered footers name the current model stack."""
    offenders = [
        f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:120]}"
        for path in _prose_files()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if RETIRED_PROSE.search(line)
    ]

    assert offenders == [], "retired model names in prose:\n" + "\n".join(offenders[:40])


@pytest.mark.parametrize("rule", REQUIRED_COMPANIONS)
def test_lineup_prose_names_the_current_models(rule: str) -> None:
    """Lineups must not present superseded models as current or omit Gemini 4 Neon."""
    stale, current = REQUIRED_COMPANIONS[rule]
    offenders = [
        f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:120]}"
        for path in _prose_files()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if stale.search(line) and not current.search(line)
    ]

    assert offenders == [], f"stale {rule} prose:\n" + "\n".join(offenders[:40])


def test_compatible_model_lists_start_with_the_current_openai_flagship() -> None:
    """Docstrings, footers, and guides list GPT-6.2 Astra, not GPT-6 Astra, first."""
    offenders = [
        f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, match.start()) + 1}"
        for path in _prose_files()
        for text in [path.read_text(encoding="utf-8")]
        for match in STALE_LIST_HEAD.finditer(text)
    ]

    assert offenders == [], "superseded GPT-6 Astra lists:\n" + "\n".join(offenders[:40])
    assert not STALE_LIST_HEAD.search("GPT-6.2 Astra costs 20% less than GPT-6 Astra, keeps")
    assert STALE_LIST_HEAD.search('use GPT-6 Astra / "\n    "Claude Opus 5.5')


def _paragraphs_and_rows(text: str) -> list[str]:
    """Split markdown or docstrings into blank-line paragraphs; table rows stand alone."""
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        units += [line for line in lines if line.lstrip().startswith("|")]
        units.append("\n".join(line for line in lines if not line.lstrip().startswith("|")))
    return units


def _names_argon_as_current(unit: str) -> bool:
    """Return whether a paragraph or table row names Argon without calling it deprecated."""
    return bool(DEPRECATED_ARGON.search(unit)) and not re.search("deprecat", unit, re.IGNORECASE)


def test_gemini_4_argon_is_only_named_as_deprecated() -> None:
    """Argon (deprecated 2026-12-01, served by Carbon from 2026-12-15) is never current."""
    offenders = [
        f"{path.relative_to(ROOT)}: {' '.join(unit.split())[:120]}"
        for path in _prose_files()
        for unit in _paragraphs_and_rows(path.read_text(encoding="utf-8"))
        if _names_argon_as_current(unit)
    ]

    assert offenders == [], "Gemini 4 Argon named as current:\n" + "\n".join(offenders[:40])


def test_argon_guard_flags_current_lineups_but_not_deprecation_notes() -> None:
    """The paragraph guard catches the old lineup wording and accepts the new notes."""
    stale = "Google lists Gemini 4 Carbon, Neon,\nArgon, and Hydrogen.\n\nOther text."
    noted = "Google lists Gemini 4 Carbon, Neon, and Hydrogen;\nArgon is deprecated."
    row = "| `gemini-4-argon` | Efficient frontier reasoning |\n| `gemini-4-neon` | deprecated? |"

    flagged = [
        unit
        for text in (stale, noted, row)
        for unit in _paragraphs_and_rows(text)
        if _names_argon_as_current(unit)
    ]

    assert flagged == [
        "Google lists Gemini 4 Carbon, Neon,\nArgon, and Hydrogen.",
        "| `gemini-4-argon` | Efficient frontier reasoning |",
    ]


def _recommends_hydrogen(unit: str) -> bool:
    """Return whether a paragraph or row presents Hydrogen as Google's current upgrade."""
    return bool(
        re.search(r"\bHydrogen\b|gemini-4-hydrogen", unit)
        and re.search(r"recommend\w*\s+(?:\S+\s+){0,3}upgrade", unit)
        and not re.search(r"\bHelium\b|gemini-helium", unit)
    )


def test_gemini_helium_is_documented_as_the_successor_to_hydrogen() -> None:
    """Hydrogen is not advertised as the upgrade, and every reference names Helium."""
    offenders = [
        f"{path.relative_to(ROOT)}: {' '.join(unit.split())[:120]}"
        for path in _prose_files()
        for unit in _paragraphs_and_rows(path.read_text(encoding="utf-8"))
        if _recommends_hydrogen(unit)
    ]

    assert offenders == [], "Hydrogen recommended without Helium:\n" + "\n".join(offenders)
    assert _recommends_hydrogen("`gemini-4-hydrogen`, its recommended\nupgrade from 3.8 Flash")
    for document in (*DEFAULT_TABLES, ".env.example"):
        assert "gemini-helium" in (ROOT / document).read_text(encoding="utf-8"), document


CODE_DEFAULTS = {
    ("openai", DEFAULT_OPENAI_MODEL),
    ("anthropic", DEFAULT_ANTHROPIC_MODEL),
    ("gemini", DEFAULT_GEMINI_MODEL),
    ("kimi", DEFAULT_KIMI_MODEL),
}
FAMILIES = {
    "OPENAI": "openai",
    "OpenAI": "openai",
    "ANTHROPIC": "anthropic",
    "Anthropic": "anthropic",
    "GEMINI": "gemini",
    "Google": "gemini",
    "KIMI": "kimi",
    "Kimi": "kimi",
    "Moonshot": "kimi",
}
DEFAULT_ROW = re.compile(
    r"^\| (?:`SCHOLAR_RAG_(?P<env>[A-Z]+)_MODEL`(?: \| `\w+`)?|(?P<provider>\w+))"
    r" \| `(?P<model>[^`]+)` \|"
)
# Each defaults table, located by its header row.
DEFAULT_TABLES = {
    "README.md": "| Provider | Repository default |",
    "CONFIGURATION.md": "| Variable | Default | Purpose |",
    "docs/CONFIGURATION.md": "| Environment variable | `Settings` field |",
    "docs/guides/PROVIDER_MODELS_GUIDE.md": "| Provider | Requested API model ID |",
}
LINEUP_HEADER = "| Provider | Model ID | Official positioning | List price |"
# Model ID -> fragments its lineup row must carry (sourced 2026-11-19 list prices;
# Gemini 4 Carbon and the deprecated Argon rechecked 2026-12-06).
LINEUP_FACTS = {
    "gpt-6.3-astra": ("**Verified 2026-12-13.**", "supersedes `gpt-6.2-astra`", "$8 / $40"),
    "gpt-6.2-astra": ("**New 2026-11-17.**", "supersedes `gpt-6-astra`", "$8 / $40"),
    "gpt-6.2-sol": ("**New 2026-11-17.**", "supersedes `gpt-6.1-sol`", "$2 / $10"),
    "gpt-6-astra": ("superseded by `gpt-6.2-astra`, still available", "$10 / $50"),
    "gpt-6.1-sol": ("superseded by `gpt-6.2-sol`, still available", "$2 / $10"),
    "claude-sonnet-5-6": ("**Verified 2026-12-22.**", "adaptive", "$2 / $10"),
    "kimi-k3.2-flash": (
        "**Verified 2026-12-29.**",
        "`max` (default)",
        "$0.30 / $1.20",
    ),
    "gemini-helium": (
        "**Verified 2026-12-24.**",
        "succeeds `gemini-4-hydrogen`",
        "`high` (default)",
        "$1.50 / $7.50",
    ),
    "gemini-4-hydrogen": ("succeeded by `gemini-helium`, still available", "$1.50 / $7.50"),
    "gemini-4-neon": ("**New 2026-11-18.**", "paid tier only", "`high` (default)", "$3 / $15"),
    "gemini-4-carbon": ("serves every request for the deprecated `gemini-4-argon`", "$4 / $20"),
    "gemini-4-argon": (
        "**Deprecated 2026-12-01.**",
        "**2026-12-15**",
        "routed to `gemini-4-carbon` at Carbon rates",
        "explicit overrides stay accepted",
        "$4 / $20",
    ),
}


def _table(doc: str, header: str) -> list[str]:
    """Return the markdown table rows that start at ``header`` in ``doc``."""
    lines = (ROOT / doc).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    return lines[start:end]


@pytest.mark.parametrize("doc", DEFAULT_TABLES)
def test_documented_default_tables_match_code_defaults(doc: str) -> None:
    """Every defaults table names exactly the model IDs that ``llm.defaults`` sends."""
    rows = {
        (FAMILIES[match["env"] or match["provider"]], match["model"])
        for line in _table(doc, DEFAULT_TABLES[doc])
        if (match := DEFAULT_ROW.match(line)) and (match["env"] or match["provider"]) in FAMILIES
    }

    assert rows == CODE_DEFAULTS


def test_provider_guide_lineup_marks_defaults_and_successors() -> None:
    """The dated lineup marks the code defaults and pins the 2026-11-19 / 12-06 facts."""
    rows = {
        match["model"]: line
        for line in _table("docs/guides/PROVIDER_MODELS_GUIDE.md", LINEUP_HEADER)
        if (match := re.match(r"^\| [^|]+ \| \[?`(?P<model>[^`]+)`", line))
    }
    marked = {
        model
        for model, line in rows.items()
        if re.search(r"\*\*repository (?:SPEED )?default\*\*", line)
    }

    assert marked == {model for _, model in CODE_DEFAULTS}
    for model, fragments in LINEUP_FACTS.items():
        assert [f for f in fragments if f not in rows.get(model, "")] == [], model

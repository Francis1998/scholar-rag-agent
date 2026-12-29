"""Check a PubMed search strategy and translate it to Web of Science and Scopus, offline."""

import argparse
import sys
from pathlib import Path

from ingestion.search_strategy import (
    MAX_QUERY_CHARACTERS,
    StrategyReport,
    check_search_strategy,
)

DATABASE_NAMES = {"web_of_science": "Web of Science", "scopus": "Scopus"}
MAX_EXCERPT = 60


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _excerpt(query: str, start: int, end: int) -> str:
    text = " ".join(query[start:end].split())
    text = "".join(character if character.isprintable() else "?" for character in text)
    return text if len(text) <= MAX_EXCERPT else text[: MAX_EXCERPT - 3] + "..."


def format_report(query: str, report: StrategyReport) -> str:
    """Write findings, the explicit PubMed query and both translations as plain text."""
    errors = sum(finding.severity == "error" for finding in report.findings)
    warnings = len(report.findings) - errors
    lines = [f"PubMed query: {_count(errors, 'error')}, {_count(warnings, 'warning')}"]
    for finding in report.findings:
        excerpt = _excerpt(query, finding.start, finding.end)
        lines += [
            f"  {finding.severity} {finding.code} at {finding.start}-{finding.end}: {excerpt}",
            f"    {finding.message}",
        ]
    if report.findings_omitted:
        lines.append(f"  {report.findings_omitted} more findings are not shown.")
    if report.pubmed is None:
        lines += ["", "Nothing was translated. Fix the errors first."]
        return "\n".join(lines) + "\n"
    lines += ["", "PubMed, with explicit parentheses", f"  {report.pubmed}"]
    for translation in report.translations:
        manual = sum(note.kind == "manual" for note in translation.notes)
        approximate = sum(note.kind == "approximate" for note in translation.notes)
        state = "ready" if translation.ready else f"NOT READY, {_count(manual, 'manual decision')}"
        if approximate:
            state += f", {_count(approximate, 'approximation')}"
        lines += [
            "",
            f"{DATABASE_NAMES[translation.database]} ({state})",
            f"  {translation.draft}",
        ]
        for note in translation.notes:
            number = f" {note.number}" if note.number is not None else ""
            lines += [f"  {note.kind}{number} {note.code}: {note.source}", f"    {note.message}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Exit 0 without lint errors, 1 with lint errors, and 2 when there is no usable input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="PubMed query; quote it for your shell")
    parser.add_argument("--file", type=Path, help="Read the query from a UTF-8 text file")
    parser.add_argument("--format", choices=["text", "json"], default="text", help="Default: text")
    arguments = parser.parse_args(argv)
    if (arguments.query is None) == (arguments.file is None):
        parser.error("give either a query or --file")
    query = arguments.query
    if arguments.file is not None:
        try:
            with arguments.file.open(encoding="utf-8-sig") as source:
                # One character over the limit is enough for the check to refuse the query.
                query = source.read(MAX_QUERY_CHARACTERS + 1)
        except (OSError, UnicodeError) as exc:
            parser.error(f"cannot read the query file: {exc}")
    report = check_search_strategy(query)
    if arguments.format == "json":
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(format_report(query, report))
    if not report.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

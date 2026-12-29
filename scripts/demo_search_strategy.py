"""Run the real strategy command on a small query and render its output as a GIF."""

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from scripts.check_search_strategy import main
from scripts.create_evidence_gif import render_panels

MIXED = '"sleep apnea"[tiab] OR insomnia[tiab] AND child*[tiab]'
WITH_MESH = '"Sleep Apnea Syndromes"[Mesh] OR "sleep apnea"[ti]'
BROKEN = "insomnia[ab] AND NOT ast*[ti]"


def run_command(query: str) -> tuple[int, str]:
    """Return the exit code and standard output of one ``scholar-rag-strategy`` run."""
    output, code = io.StringIO(), 0
    with redirect_stdout(output):
        try:
            main([query, "--format", "json"])
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, output.getvalue()


def build_panels() -> list[str]:
    """Return four panels; every query and finding below the titles is command output."""
    mixed_code, mixed_output = run_command(MIXED)
    mesh_code, mesh_output = run_command(WITH_MESH)
    broken_code, broken_output = run_command(BROKEN)
    mixed, mesh, broken = (json.loads(o) for o in (mixed_output, mesh_output, broken_output))
    wos, scopus = mixed["translations"]
    warning = mixed["findings"][0]
    decision = mesh["translations"][0]["notes"][0]
    return [
        "1. PubMed reads AND and OR from left to right\n"
        f"scholar-rag-strategy '{MIXED}'\n"
        f"{warning['severity']} {warning['code']} at {warning['start']}-{warning['end']}\n"
        "The same search with explicit parentheses:\n"
        f"{mixed['pubmed']}\n"
        f"Exit {mixed_code}",
        "2. Each output keeps that meaning\n"
        f"Web of Science (ready: {json.dumps(wos['ready'])})\n{wos['query']}\n"
        f"Scopus (ready: {json.dumps(scopus['ready'])})\n{scopus['query']}",
        "3. A MeSH heading becomes a decision for you\n"
        f"scholar-rag-strategy '{WITH_MESH}'\n"
        f"{mesh['translations'][0]['draft']}\n"
        f"{decision['kind']} {decision['number']} {decision['code']}\n"
        f"{decision['message']}\n"
        f"Exit {mesh_code}, ready: {json.dumps(mesh['translations'][0]['ready'])}",
        "4. Mistakes that change what PubMed searches\n"
        f"scholar-rag-strategy '{BROKEN}'\n"
        + "\n".join(
            f"{finding['code']}: {finding['message'].split('. ')[0]}."
            for finding in broken["findings"]
        )
        + f"\nExit {broken_code}: nothing was translated.",
    ]


def run_demo(output_dir: Path) -> str:
    """Write the transcript and the GIF to a new directory."""
    output_dir.mkdir(parents=True)
    panels = build_panels()
    transcript = "\n\n".join(panels) + "\n"
    (output_dir / "search-strategy.txt").write_text(transcript, encoding="utf-8")
    render_panels(
        panels, output_dir / "search-strategy.gif", banner="SCHOLAR RAG / SEARCH STRATEGY / OFFLINE"
    )
    return transcript


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(run_demo(parser.parse_args().output_dir), end="")

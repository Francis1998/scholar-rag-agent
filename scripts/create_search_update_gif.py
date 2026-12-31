"""Illustrate executed search-update output with the existing Pillow renderer."""

import argparse
from pathlib import Path

from scripts.create_evidence_gif import render_panels
from scripts.demo_search_update import PANEL_TITLES


def create_preview(transcript_path: Path, output_path: Path) -> None:
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output_path}; choose a new filename.")
    panels = transcript_path.read_text(encoding="utf-8").strip().split("\n\n")
    if [panel.splitlines()[0] for panel in panels] != list(PANEL_TITLES):
        raise ValueError("Expected the four panels written by demo_search_update.")
    render_panels(panels, output_path, banner="SCHOLAR RAG / SEARCH UPDATE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    create_preview(args.transcript, args.output)
    print(f"Saved executed-output illustration: {args.output}")


if __name__ == "__main__":
    main()

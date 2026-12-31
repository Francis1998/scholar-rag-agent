"""The published GRADE illustration and guide examples must come from the shipped code."""

import json
import re
from pathlib import Path

import pytest
from PIL import Image
from scripts.create_grade_summary_gif import create_preview
from scripts.demo_grade_summary import STOCKINGS, run_demo

from storage.grade_render import render_markdown
from storage.grade_summary import SummaryOfFindingsRequest, summarize_findings

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
GUIDE = ROOT / "docs/guides/GRADE_SUMMARY_OF_FINDINGS_GUIDE.md"


def test_demo_reproduces_the_published_transcript(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    transcript = run_demo(output)
    assert (ASSETS / "grade-summary.txt").read_text(encoding="utf-8") == transcript
    assert {path.name for path in output.iterdir()} == {
        "request.json",
        "table.csv",
        "table.html",
        "table.md",
        "transcript.txt",
    }
    with pytest.raises(FileExistsError):
        run_demo(output)


def test_preview_has_five_frames_and_never_overwrites(tmp_path: Path) -> None:
    raster, gif = tmp_path / "table.png", tmp_path / "preview.gif"
    Image.new("RGB", (2560, 1800), "white").save(raster)
    create_preview(ASSETS / "grade-summary.txt", raster, gif)
    for path in (gif, ASSETS / "grade-summary.gif"):
        with Image.open(path) as animation:
            assert animation.n_frames == 5 and animation.size == (1120, 540)
    assert (ASSETS / "grade-summary.gif").stat().st_size < 1_000_000
    with pytest.raises(FileExistsError):
        create_preview(ASSETS / "grade-summary.txt", raster, gif)


def test_guide_shows_the_real_request_and_table() -> None:
    guide = GUIDE.read_text(encoding="utf-8")
    block = re.search(r"```json\n(.*?)```", guide, re.S)
    assert block is not None
    assert json.loads(block.group(1)) == STOCKINGS
    result = summarize_findings(SummaryOfFindingsRequest.model_validate_json(block.group(1)))
    printed = [line for line in render_markdown(result).splitlines() if "per 1000 (" in line]
    assert len(printed) == 2 and all(line in guide for line in printed)

"""The published strategy guide and illustration must match what the command prints."""

from pathlib import Path
from typing import get_args

from PIL import Image
from scripts.check_search_strategy import format_report
from scripts.demo_search_strategy import run_demo

from ingestion.search_strategy import FindingCode, NoteCode, check_search_strategy

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/guides/SEARCH_STRATEGY_GUIDE.md").read_text(encoding="utf-8")


def test_demo_reproduces_the_published_transcript(tmp_path: Path) -> None:
    transcript = run_demo(tmp_path / "demo")
    published = ROOT / "docs/assets/search-strategy.txt"
    assert transcript == published.read_text(encoding="utf-8")
    with Image.open(tmp_path / "demo/search-strategy.gif") as image:
        assert image.n_frames == 4


def test_guide_example_is_command_output_and_every_code_is_explained() -> None:
    query = (
        '("sleep apnea"[tiab] OR "Sleep Apnea Syndromes"[Mesh]) AND child*[tw] AND 2015:2026[dp]'
    )
    assert f"'{query}'" in GUIDE
    output = format_report(query, check_search_strategy(query))
    assert output[output.index("Web of Science") : output.index("\n\nScopus")] in GUIDE
    for code in (*get_args(FindingCode), *get_args(NoteCode)):
        assert f"`{code}`" in GUIDE, code

"""The published search-update illustration must come from a measured offline run."""

import json
from pathlib import Path

import pytest
from PIL import Image
from scripts.create_search_update_gif import create_preview
from scripts.demo_search_update import OUTPUT_NAMES, run_demo

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets"


def test_demo_compares_applies_and_matches_the_published_transcript(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    transcript = run_demo(output)
    assert {path.name for path in output.iterdir()} == set(OUTPUT_NAMES)
    assert (ASSETS / "search-update.txt").read_text(encoding="utf-8") == transcript
    checks = json.loads((output / "checks.json").read_text(encoding="utf-8"))
    assert checks["database_unchanged_by_comparison"] and checks["decisions_kept"]
    assert checks["members_kept_in_order"] and checks["database_removed"]
    assert checks["applied"] == ["search_update", 2, 1, 2]
    assert checks["totals"]["included_papers_with_new_notices"] == 2
    assert not any(checks["forbidden_call_counts"].values())
    gif = tmp_path / "update.gif"
    create_preview(output / "transcript.txt", gif)
    with Image.open(gif) as animation:
        assert animation.n_frames == 4
    with pytest.raises(FileExistsError):
        create_preview(output / "transcript.txt", gif)
    with pytest.raises(FileExistsError):
        run_demo(output)

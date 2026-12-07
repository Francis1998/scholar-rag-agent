"""The published PRISMA flow example and illustration must come from a measured offline run."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from scripts.create_prisma_flow_gif import create_preview
from scripts.demo_prisma_flow import OUTPUT_NAMES, run_demo

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"


def test_demo_imports_screens_and_draws_a_reproducible_prisma_flow(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    transcript = run_demo(output)

    assert {path.name for path in output.iterdir()} == set(OUTPUT_NAMES)
    checks = json.loads((output / "checks.json").read_text())
    assert (checks["preview_status"], checks["commit_status"]) == (200, 201)
    assert checks["collection"] == ["Sleep and caffeine review", 1, 6]
    assert checks["files"] == [
        ["pubmed-search.ris", "ris", 4, 3],
        ["zotero-library.json", "csl_json", 4, 3],
    ]
    assert checks["screening_statuses"] == [200] * 6 and checks["queue"] == [0, 3, 3]
    assert checks["counts"] == {
        "identified": 8,
        "duplicates_removed": 1,
        "automation_excluded": 0,
        "other_removed": 1,
        "records_screened": 6,
        "records_excluded": 3,
        "records_awaiting": 0,
        "reports_sought": 3,
        "reports_not_retrieved": 0,
        "reports_assessed": 3,
        "reports_excluded": 0,
        "studies_included": 3,
        "reports_included": 3,
    }
    assert checks["exclusion_reasons"] == [
        ["Wrong population: shift or flight crews", 2],
        ["Not a sleep outcome", 1],
    ]
    assert all(holds for *_, holds in checks["checks"]) and checks["complete"]
    assert set(checks["download_statuses"].values()) == {200}
    assert checks["svg_parses"] and checks["flow_sha256_in_svg"]
    assert checks["overrides"] == {
        "reports_not_retrieved": [1, "user_supplied"],
        "reports_assessed": [2, "derived"],
        "reports_excluded": [1, "user_supplied"],
        "reports_included": [1, "derived"],
        "studies_included": [1, "derived"],
    }
    assert checks["user_lines_in_svg"] == 5
    assert checks["inconsistent"] == [422, "prisma_overrides_inconsistent"]
    assert checks["explorer"] == [200, True, True]
    assert not any(checks["forbidden_call_counts"].values()) and checks["database_removed"]
    for name, size in checks["output_bytes"].items():
        content = (output / name).read_bytes()
        assert len(content) == size
        assert checks["sha256"][name] == hashlib.sha256(content).hexdigest()
    assert (ASSETS / "prisma-flow.txt").read_text() == transcript
    for asset, produced in (
        ("prisma-flow-diagram.svg", "prisma-flow.svg"),
        ("prisma-flow-diagram-overrides.svg", "prisma-flow-overrides.svg"),
    ):
        assert (ASSETS / asset).read_bytes() == (output / produced).read_bytes()


def test_preview_renders_six_frames_and_never_overwrites(tmp_path: Path) -> None:
    raster = tmp_path / "diagram.png"
    Image.new("RGB", (2000, 1492), "white").save(raster)
    gif, still = tmp_path / "preview.gif", tmp_path / "preview.png"
    create_preview(
        ASSETS / "prisma-flow.txt",
        ASSETS / "prisma-flow-diagram-overrides.svg",
        raster,
        gif,
        still,
    )

    with Image.open(gif) as animation, Image.open(still) as preview:
        assert animation.n_frames == 6 and animation.info["loop"] == 0
        assert animation.size == preview.size == (1120, 540)
    with Image.open(ASSETS / "prisma-flow.gif") as published:
        assert published.n_frames == 6 and published.size == (1120, 540)
    assert (ASSETS / "prisma-flow.gif").stat().st_size < 1_500_000
    with pytest.raises(FileExistsError):
        create_preview(
            ASSETS / "prisma-flow.txt",
            ASSETS / "prisma-flow-diagram-overrides.svg",
            raster,
            gif,
            tmp_path / "other.png",
        )


@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_demo_never_overwrites_user_output(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "existing"
    if kind == "directory":
        target.mkdir()
    elif kind == "file":
        target.write_text("Keep this")
    else:
        target.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        run_demo(target)
    if kind == "file":
        assert target.read_text() == "Keep this"

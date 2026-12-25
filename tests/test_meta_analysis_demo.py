"""The published meta-analysis illustration must come from a measured offline run."""

import json
import re
from pathlib import Path

import pytest
from PIL import Image
from scripts.create_meta_analysis_gif import create_preview
from scripts.demo_meta_analysis import run_demo

from storage.meta_analysis import MetaAnalysisRequest, analyze_studies

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
GUIDE = ROOT / "docs/guides/META_ANALYSIS_GUIDE.md"


def _without_collection_id(svg: str) -> str:
    return re.sub(r"col_[0-9a-f]{32}", "col_", svg)


def test_demo_reproduces_the_published_transcript_and_forest_plot(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    transcript = run_demo(output)

    assert (ASSETS / "meta-analysis.txt").read_text(encoding="utf-8") == transcript
    published = (ASSETS / "meta-analysis-forest-plot.svg").read_text(encoding="utf-8")
    produced = (output / "forest-plot.svg").read_text(encoding="utf-8")
    assert _without_collection_id(produced) == _without_collection_id(published)
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert all(len(study["evidence"]["inputs"]) == 4 for study in result["studies"])
    with pytest.raises(FileExistsError):
        run_demo(output)


def test_preview_has_five_frames_and_never_overwrites(tmp_path: Path) -> None:
    raster, gif = tmp_path / "plot.png", tmp_path / "preview.gif"
    Image.new("RGB", (2240, 1256), "white").save(raster)
    transcript, svg = ASSETS / "meta-analysis.txt", ASSETS / "meta-analysis-forest-plot.svg"
    create_preview(transcript, svg, raster, gif)

    for path in (gif, ASSETS / "meta-analysis.gif"):
        with Image.open(path) as animation:
            assert animation.n_frames == 5 and animation.size == (1120, 540)
    assert (ASSETS / "meta-analysis.gif").stat().st_size < 1_500_000
    with pytest.raises(FileExistsError):
        create_preview(transcript, svg, raster, gif)


def test_guide_request_runs_as_printed() -> None:
    block = re.search(r"```json\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S)
    assert block is not None
    result = analyze_studies(MetaAnalysisRequest.model_validate_json(block.group(1)))
    assert len(result.studies) == 3 and result.pooled is not None

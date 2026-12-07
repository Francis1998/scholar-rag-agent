"""The published data-extraction illustration must come from a measured offline run."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from scripts.create_data_extraction_gif import create_preview
from scripts.demo_data_extraction import OUTPUT_NAMES, run_demo

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"


def test_demo_extracts_rejects_fabrication_resolves_and_exports(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    transcript = run_demo(output)
    assert {path.name for path in output.iterdir()} == set(OUTPUT_NAMES)
    checks = json.loads((output / "checks.json").read_text())
    assert checks["form"] == [200, 1, 5]
    assert checks["form_unchanged"] == [409, "extraction_form_unchanged"]
    assert checks["suggested"] == ["population", "sample_size"]
    assert checks["dropped"] == [
        ["intervention", "quote_not_found", "metformin 1000 mg once daily"],
        ["intervention", "no_verified_quote", None],
    ]
    assert checks["located_quote"] == {"start": 38, "end": 45, "quote": "n = 120"}
    assert checks["accepted_origin"] == "llm_suggestion"
    assert checks["wrong_offsets"] == [422, "invalid_extraction_quote"]
    assert checks["alice_complete"] == [200, "complete"]
    assert checks["hidden"] == [409, "extraction_comparison_hidden"]
    assert checks["comparison"] == [4, 1]
    assert checks["disagreement"] == ["sample_size", 120, 118]
    assert checks["consensus"] == [200, "lead", 120]
    assert checks["csv_rows"] == [
        ["'pmid:90000001", "'consensus"],
        ["'pmid:90000002", "'single_extraction"],
    ]
    assert checks["csv_sample_size"] == ["120", "'[38:45] n = 120"]
    assert checks["csv_injection"] == '\'=HYPERLINK("http://evil.invalid")'
    assert checks["all_scope_included"] == [True, True, False]
    assert checks["overview_status"] == [200, True]
    assert checks["events"][0] == "form_version_created"
    assert checks["events"][-1] == "record_created" and "consensus_resolved" in checks["events"]
    assert checks["model_calls"] == 1
    assert not any(checks["forbidden_call_counts"].values()) and checks["database_removed"]
    for name, size in checks["output_bytes"].items():
        content = (output / name).read_bytes()
        assert len(content) == size
        assert checks["sha256"][name] == hashlib.sha256(content).hexdigest()
    gif, still = tmp_path / "preview.gif", tmp_path / "preview.png"
    create_preview(output / "transcript.txt", gif, still)
    with Image.open(gif) as animation, Image.open(still) as preview:
        assert animation.n_frames == 4 and animation.info["loop"] == 0
        assert animation.size == preview.size == (1120, 540)
    with pytest.raises(FileExistsError):
        create_preview(output / "transcript.txt", gif, still)
    assert (ASSETS / "data-extraction.txt").read_text() == transcript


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

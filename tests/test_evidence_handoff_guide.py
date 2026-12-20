"""Run the recipient's documented commands with only a copy of the synthetic export."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = Path("docs/assets/exoplanet-evidence.json")
GUIDE = (ROOT / "docs/guides/EVIDENCE_HANDOFF_GUIDE.md").read_text(encoding="utf-8")
CHECK, REDIRECT = re.findall(r"```bash\n(.*?)\n```", GUIDE, re.DOTALL)


def run(workspace: Path, commands: str) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("The handoff guide uses Bash process substitution")
    return subprocess.run(  # noqa: S603
        [bash, "--noprofile", "--norc", "-e"],
        input=commands,
        cwd=workspace,
        env={"PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath))},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.fixture
def export_copy(tmp_path: Path) -> Path:
    copy = tmp_path / SAMPLE
    copy.parent.mkdir(parents=True)
    return shutil.copyfile(ROOT / SAMPLE, copy)


def test_handoff_rejects_redirected_link_despite_unchanged_digest(
    tmp_path: Path, export_copy: Path
) -> None:
    (expected,) = re.findall(r"```text\n(.*?)\n```", GUIDE, re.DOTALL)
    result = run(tmp_path, f"{CHECK}\n{REDIRECT}\n")
    assert result.returncode == 1
    assert result.stdout == expected + "\n"
    assert result.stderr == "STOP: citation 1 points to the wrong source\n"
    assert export_copy.read_bytes() == (ROOT / SAMPLE).read_bytes()


def test_handoff_checks_run_identity_and_passage_text(tmp_path: Path, export_copy: Path) -> None:
    bundle = json.loads(export_copy.read_bytes())
    original_id = bundle["run_id"]
    bundle["run_id"] = "another-run"
    export_copy.write_text(json.dumps(bundle), encoding="utf-8")
    wrong_run = run(tmp_path, CHECK)
    assert wrong_run.returncode == 1
    assert wrong_run.stderr == "STOP: unexpected run ID\n"

    bundle["run_id"] = original_id
    bundle["snapshot"]["sources"][0]["chunk"]["text"] += " Extra text."
    export_copy.write_text(json.dumps(bundle), encoding="utf-8")
    changed = run(tmp_path, CHECK)
    assert changed.returncode == 1
    assert changed.stderr == "STOP: passage 1 changed\n"


def test_handoff_resolves_by_id_and_rejects_a_misquoted_second_citation(
    tmp_path: Path, export_copy: Path
) -> None:
    bundle = json.loads(export_copy.read_bytes())
    bundle["answer"]["citations"].reverse()
    bundle["citation_evidence"].reverse()
    for number, link in enumerate(bundle["citation_evidence"], 1):
        link["citation_number"] = number
    export_copy.write_text(json.dumps(bundle), encoding="utf-8")

    reordered = run(tmp_path, CHECK)
    assert reordered.returncode == 0, reordered.stderr
    assert reordered.stdout.splitlines()[1:] == [
        "citation 1 -> frozen source 2",
        "citation 2 -> frozen source 1",
    ]

    bundle["answer"]["citations"][1]["snippet"] = "A different passage."
    export_copy.write_text(json.dumps(bundle), encoding="utf-8")
    refused = run(tmp_path, CHECK)
    assert refused.returncode == 1
    assert refused.stdout == ""
    assert refused.stderr == "STOP: citation 2 does not match the passage\n"

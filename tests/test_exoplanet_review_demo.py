"""Reproduce the public astronomy walkthrough without live providers or an ambient corpus."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scripts.create_exoplanet_review_gif import create_gif
from scripts.demo_evidence_export import offline_settings
from scripts.demo_exoplanet_review import NOTES, run_demo

from api.application import create_app
from llm.fake import FakeLLMAdapter


def test_offline_comparison_leaves_reviewable_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    ambient_db = tmp_path / "not-the-demo.sqlite3"
    monkeypatch.setenv("SCHOLAR_RAG_DATABASE_PATH", str(ambient_db))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-demo-key")
    denied = Mock(side_effect=AssertionError("The demo attempted network I/O"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", denied)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", denied)

    output = tmp_path / "review"
    with patch.object(
        FakeLLMAdapter, "generate", autospec=True, side_effect=FakeLLMAdapter.generate
    ) as generate:
        transcript = run_demo(output)
    generate.assert_awaited_once()
    assert not ambient_db.exists()
    denied.assert_not_called()
    preview = json.loads((output / "preview.json").read_bytes())
    assert generate.await_args.args[1].context == preview["context"]
    assert preview["plan"]["observation"]["intent"] == "comparison"
    assert [t["task_id"] for t in preview["plan"]["tasks"]] == [
        "comparison-evidence",
        "contrast-findings",
    ]
    assert {s["chunk"]["text"] for s in preview["sources"]} == {note["text"] for note in NOTES}
    assert preview["evidence_assessment"] == {
        "observed_documents": 2,
        "required_documents": 2,
        "passed": True,
    }
    blocked = json.loads((output / "one-note-events.json").read_bytes())
    assert blocked[-1]["payload"]["to_state"] == "ERROR"
    assert blocked[-1]["payload"]["payload"]["code"] == "insufficient_evidence_documents"
    assert not any(e["event_type"] == "generation_record" for e in blocked)

    evidence = (output / "evidence.json").read_bytes()
    bundle = json.loads(evidence)
    assert bundle["snapshot"]["sources"] == preview["sources"]
    assert bundle["snapshot"]["request"]["context"] == preview["context"]
    assert bundle["generation"]["provider"] == "fake"
    assert {c["chunk_id"] for c in bundle["answer"]["citations"]} == {
        s["chunk"]["chunk_id"] for s in preview["sources"]
    }
    assets = Path(__file__).resolve().parents[1] / "docs" / "assets"
    assert transcript + "\n" == (assets / "exoplanet-review.txt").read_text(encoding="utf-8")
    recorded = json.loads((assets / "exoplanet-evidence.json").read_bytes())
    assert recorded["snapshot"]["context_sha256"] == bundle["snapshot"]["context_sha256"]
    with TestClient(create_app(offline_settings(output / "corpus.sqlite3"))) as restarted:
        runs = restarted.get("/runs").raise_for_status().json()["runs"]
        assert {run["run_id"]: run["recorded_state"] for run in runs} == {
            blocked[0]["run_id"]: "ERROR",
            bundle["run_id"]: "DONE",
        }
        path = f"/runs/{bundle['run_id']}/export"
        assert restarted.get(path).raise_for_status().content == evidence
        assert (
            restarted.get(path + "?format=html").raise_for_status().content
            == (output / "reader.html").read_bytes()
        )
    with pytest.raises(FileExistsError):
        run_demo(output)
    assert (output / "evidence.json").read_bytes() == evidence


def test_homepage_animation_reproduces_a_fresh_cli_run(tmp_path: Path) -> None:
    generated = tmp_path / "replayed.gif"
    create_gif(generated)
    committed = Path(__file__).resolve().parents[1] / "docs/assets/exoplanet-review.gif"
    assert committed.stat().st_size <= 1_572_864
    with Image.open(generated) as fresh, Image.open(committed) as saved:
        assert fresh.size == saved.size == (760, 360)
        assert fresh.n_frames == saved.n_frames == 4
        frames = set()
        for i in range(saved.n_frames):
            saved.seek(i)
            fresh.seek(i)
            pixels = saved.convert("RGB").tobytes()
            assert fresh.convert("RGB").tobytes() == pixels
            assert fresh.info["duration"] == saved.info["duration"] >= 3500
            frames.add(pixels)
        assert len(frames) == saved.n_frames

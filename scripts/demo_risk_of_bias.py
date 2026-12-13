"""Run an offline Cochrane Risk-of-Bias demo and render ``docs/assets/risk-of-bias.gif``."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from api.application import create_app  # noqa: E402
from config import Settings  # noqa: E402
from retrieval.models import Document  # noqa: E402
from scripts.create_evidence_gif import render_panels  # noqa: E402


def _rob2(d4: str = "low", quote: str | None = None) -> dict[str, dict[str, object]]:
    data: dict[str, dict[str, object]] = {
        "d1_randomization": {"judgment": "low", "rationale": "Central computer randomization."},
        "d2_deviations": {"judgment": "low", "rationale": "Protocol adherence > 95%."},
        "d3_missing_data": {"judgment": "low", "rationale": "Complete outcome follow-up."},
        "d4_measurement": {"judgment": d4, "rationale": "Outcome assessment protocol."},
        "d5_selection": {"judgment": "low", "rationale": "Prespecified primary endpoint."},
    }
    if quote is not None:
        data["d1_randomization"]["quote"] = quote
    return data


def run_demo() -> list[str]:
    """Execute a live offline RoB 2 dual-reviewer appraisal and return four summary panels."""
    with tempfile.TemporaryDirectory(prefix="scholar-rob-demo-") as tmp:
        settings = Settings(_env_file=None, database_path=str(Path(tmp) / "scholar.db"))
        app = create_app(settings)
        container = app.state.container
        container.ingestion_pipeline.ingest_documents(
            [
                Document(
                    document_id="rct-cardio-01",
                    title="Cardio-Protect Multicenter RCT (2025)",
                    text="Patients were randomized 1:1 via a central web sequence.",
                    source="pubmed",
                ),
                Document(
                    document_id="rct-cardio-02",
                    title="Open-Heart Pilot Trial (2026)",
                    text="Open-label intervention with unblinded local outcome scoring.",
                    source="pubmed",
                ),
            ]
        )
        col = container.paper_collections.create(
            name="Cardiology RCT Review",
            document_ids=["rct-cardio-01", "rct-cardio-02"],
        )
        client = TestClient(app)
        cid = col.collection_id

        r1 = client.put(
            f"/collections/{cid}/risk-of-bias/rct-cardio-01",
            json={
                "tool": "rob2",
                "reviewer": "alice",
                "domains": _rob2(quote="randomized 1:1 via a central web sequence"),
            },
        )
        r2 = client.put(
            f"/collections/{cid}/risk-of-bias/rct-cardio-01",
            json={"tool": "rob2", "reviewer": "bob", "domains": _rob2()},
        )
        client.put(
            f"/collections/{cid}/risk-of-bias/rct-cardio-02",
            json={"tool": "rob2", "reviewer": "alice", "domains": _rob2(d4="some_concerns")},
        )
        client.put(
            f"/collections/{cid}/risk-of-bias/rct-cardio-02",
            json={"tool": "rob2", "reviewer": "bob", "domains": _rob2(d4="high")},
        )
        before = client.get(f"/collections/{cid}/risk-of-bias", params={"tool": "rob2"}).json()
        cons = client.put(
            f"/collections/{cid}/risk-of-bias/rct-cardio-02/consensus",
            json={
                "tool": "rob2",
                "resolved_by": "lead_reviewer",
                "domains": _rob2(d4="high"),
                "rationale": "Unblinded outcome scoring introduces high detection bias.",
            },
        ).json()
        after = client.get(f"/collections/{cid}/risk-of-bias", params={"tool": "rob2"}).json()
        svg = client.get(
            f"/collections/{cid}/risk-of-bias", params={"tool": "rob2", "format": "svg"}
        ).text
        csv_text = client.get(
            f"/collections/{cid}/risk-of-bias", params={"tool": "rob2", "format": "csv"}
        ).text

        agree = before["inter_rater_agreement"]
        panels = [
            "\n".join(
                [
                    "1. Quote-Verified Cochrane RoB 2 Appraisals",
                    f"PUT /collections/{cid[:16]}.../risk-of-bias/rct-cardio-01",
                    f"  alice -> HTTP {r1.status_code} | verified | overall={r1.json()['overall']}",
                    f"  bob   -> HTTP {r2.status_code} | overall={r2.json()['overall']}",
                    "Fabricated quotes fail closed with HTTP 422 (quote_not_found).",
                ]
            ),
            "\n".join(
                [
                    "2. Dual-Reviewer Conflict & Inter-Rater Agreement",
                    f"GET /collections/{cid[:16]}.../risk-of-bias?tool=rob2",
                    f"  status_counts: agreed={before['status_counts']['agreed']}, "
                    f"conflict={before['status_counts']['conflict']}",
                    f"  inter-rater: observed={agree['observed_agreement']}, "
                    f"kappa={agree['kappa']} ({agree['landis_koch_band']})",
                    "Conflict surfaced on rct-cardio-02 D4 (some_concerns vs high).",
                ]
            ),
            "\n".join(
                [
                    "3. Named Consensus Resolution",
                    f"PUT /collections/{cid[:16]}.../risk-of-bias/rct-cardio-02/consensus",
                    f"  by={cons['resolved_by']} | derived_overall={cons['derived_overall']}",
                    f"  overall_distribution: {after['overall_distribution']}",
                    f"  summary_digest={after['summary_digest'][:16]}",
                ]
            ),
            "\n".join(
                [
                    "4. Traffic-Light SVG & robvis CSV Export",
                    f"GET .../risk-of-bias?tool=rob2&format=svg -> {len(svg)} B (sandboxed SVG)",
                    f"GET .../risk-of-bias?tool=rob2&format=csv -> {len(csv_text.splitlines())} ln",
                    "CSV columns: Study,DocumentID,Status,D1,D2,D3,D4,D5,Overall,Reviewers",
                    "Supports both RoB 2 (5 RCT domains) and ROBINS-I (7 cohort domains).",
                ]
            ),
        ]
        return panels


def main() -> int:
    panels = run_demo()
    output = ROOT / "docs" / "assets" / "risk-of-bias.gif"
    render_panels(panels, output, banner="SCHOLAR RAG / COCHRANE RISK OF BIAS (RoB 2 & ROBINS-I)")
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

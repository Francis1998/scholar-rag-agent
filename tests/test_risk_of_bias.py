"""Tests for Cochrane Risk-of-Bias assessment (RoB 2 & ROBINS-I) and exports."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient

from api.application import create_app
from config import Settings
from retrieval.models import Document
from storage.risk_of_bias import (
    AssessmentInput,
    DomainAssessment,
    derive_overall_judgment,
)


def _rob2_domains(
    d1: str = "low",
    d2: str = "low",
    d3: str = "low",
    d4: str = "low",
    d5: str = "low",
    quote: str | None = None,
) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {
        "d1_randomization": {"judgment": d1, "rationale": "Central computer randomization."},
        "d2_deviations": {"judgment": d2, "rationale": "Double-blinded protocol adherence."},
        "d3_missing_data": {"judgment": d3, "rationale": "98% follow-up completion."},
        "d4_measurement": {"judgment": d4, "rationale": "Blinded outcome adjudication."},
        "d5_selection": {"judgment": d5, "rationale": "Matched prespecified SAP."},
    }
    if quote is not None:
        out["d1_randomization"]["quote"] = quote
    return out


def _robins_i_domains(
    *,
    d1: str = "low",
    d2: str = "low",
    d3: str = "low",
    d4: str = "low",
    d5: str = "low",
    d6: str = "low",
    d7: str = "low",
) -> dict[str, dict[str, object]]:
    return {
        "d1_confounding": {"judgment": d1, "rationale": "Propensity-score adjusted."},
        "d2_selection": {"judgment": d2, "rationale": "Consecutive cohort enrollment."},
        "d3_classification": {"judgment": d3, "rationale": "Pharmacy dispensing records."},
        "d4_deviations": {"judgment": d4, "rationale": "No co-intervention imbalance."},
        "d5_missing_data": {"judgment": d5, "rationale": "Complete registry capture."},
        "d6_measurement": {"judgment": d6, "rationale": "Objective mortality endpoint."},
        "d7_reporting": {"judgment": d7, "rationale": "All protocol outcomes reported."},
    }


@pytest.mark.parametrize(
    ("judgments", "expected"),
    [
        (("low", "low", "low", "low", "low"), "low"),
        (("low", "some_concerns", "low", "low", "low"), "some_concerns"),
        (("low", "some_concerns", "low", "high", "low"), "high"),
    ],
)
def test_rob2_overall_derivation(judgments: tuple[str, ...], expected: str) -> None:
    keys = (
        "d1_randomization",
        "d2_deviations",
        "d3_missing_data",
        "d4_measurement",
        "d5_selection",
    )
    domains = {
        k: DomainAssessment(judgment=j, rationale="Observed.")  # type: ignore[arg-type]
        for k, j in zip(keys, judgments, strict=True)
    }
    assert derive_overall_judgment("rob2", domains) == expected


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "low"),
        ({"d5": "no_information"}, "no_information"),
        ({"d1": "moderate", "d5": "no_information"}, "moderate"),
        ({"d1": "moderate", "d2": "serious"}, "serious"),
        ({"d1": "serious", "d6": "critical"}, "critical"),
    ],
)
def test_robins_i_overall_derivation(overrides: dict[str, str], expected: str) -> None:
    raw = _robins_i_domains(**overrides)
    domains = {k: DomainAssessment.model_validate(v) for k, v in raw.items()}
    assert derive_overall_judgment("robins_i", domains) == expected


def test_assessment_input_rejects_wrong_domains_and_unjustified_override() -> None:
    with pytest.raises(ValueError, match="exact domains"):
        AssessmentInput.model_validate(
            {
                "tool": "rob2",
                "reviewer": "alice",
                "domains": {"d1_randomization": {"judgment": "low", "rationale": "ok"}},
            }
        )
    with pytest.raises(ValueError, match="overall_rationale is required"):
        AssessmentInput.model_validate(
            {
                "tool": "rob2",
                "reviewer": "alice",
                "domains": _rob2_domains(),
                "overall_override": "some_concerns",
            }
        )


def _seeded_client(tmp_path: Path) -> tuple[TestClient, str]:
    settings = Settings(_env_file=None, database_path=str(tmp_path / "scholar.db"))
    app = create_app(settings)
    container = app.state.container
    container.ingestion_pipeline.ingest_documents(
        [
            Document(
                document_id="trial-alpha",
                title="Alpha Randomized Controlled Trial",
                text="Participants were randomized 1:1 via a central web sequence.",
                source="pubmed",
                metadata={"year": "2025"},
            ),
            Document(
                document_id="trial-beta",
                title="=Beta Open-Label Trial <v2>",
                text="Open-label design without blinded outcome assessors.",
                source="pubmed",
                metadata={"year": "2026"},
            ),
            Document(
                document_id="cohort-gamma",
                title="Gamma Observational Cohort",
                text="Registry cohort adjusted with inverse probability weighting.",
                source="pubmed",
                metadata={"year": "2026"},
            ),
        ]
    )
    collection = container.paper_collections.create(
        name="Cardio Systematic Review",
        document_ids=["trial-alpha", "trial-beta", "cohort-gamma"],
    )
    return TestClient(app), collection.collection_id


def test_dual_reviewer_rob2_quotes_consensus_and_all_exports(tmp_path: Path) -> None:
    client, cid = _seeded_client(tmp_path)

    # Fabricated quote fails closed with HTTP 422.
    bad_quote = client.put(
        f"/collections/{cid}/risk-of-bias/trial-alpha",
        json={
            "tool": "rob2",
            "reviewer": "reviewer_a",
            "domains": _rob2_domains(quote="this quote is not in the paper"),
        },
    )
    assert bad_quote.status_code == 422
    assert bad_quote.json()["detail"]["code"] == "quote_not_found"

    # Verbatim quote succeeds and derives overall=low.
    r_a1 = client.put(
        f"/collections/{cid}/risk-of-bias/trial-alpha",
        json={
            "tool": "rob2",
            "reviewer": "reviewer_a",
            "domains": _rob2_domains(quote="randomized 1:1 via a central web sequence"),
        },
    )
    assert r_a1.status_code == 200, r_a1.text
    assert r_a1.json()["overall"] == "low"

    # Second reviewer agrees on trial-alpha (overall=low) and disagrees on trial-beta.
    assert (
        client.put(
            f"/collections/{cid}/risk-of-bias/trial-alpha",
            json={"tool": "rob2", "reviewer": "reviewer_b", "domains": _rob2_domains()},
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"/collections/{cid}/risk-of-bias/trial-beta",
            json={
                "tool": "rob2",
                "reviewer": "reviewer_a",
                "domains": _rob2_domains(d4="some_concerns"),
            },
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"/collections/{cid}/risk-of-bias/trial-beta",
            json={
                "tool": "rob2",
                "reviewer": "reviewer_b",
                "domains": _rob2_domains(d4="high"),
            },
        ).status_code
        == 200
    )

    # Summary reports 1 agreed, 1 conflict, 1 unassessed, and computes Cohen's kappa.
    summary = client.get(f"/collections/{cid}/risk-of-bias", params={"tool": "rob2"})
    assert summary.status_code == 200, summary.text
    body = summary.json()
    assert body["status_counts"] == {
        "unassessed": 1,
        "single_reviewer": 0,
        "agreed": 1,
        "conflict": 1,
        "consensus": 0,
    }
    assert body["inter_rater_agreement"] is not None
    assert body["inter_rater_agreement"]["compared"] == 2
    assert body["inter_rater_agreement"]["agreements"] == 1

    # Resolve conflict on trial-beta via named consensus.
    resolved = client.put(
        f"/collections/{cid}/risk-of-bias/trial-beta/consensus",
        json={
            "tool": "rob2",
            "resolved_by": "lead_methodologist",
            "domains": _rob2_domains(d4="high", quote="Open-label design"),
            "rationale": "Lack of outcome-assessor blinding introduces high detection bias.",
        },
    )
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["overall"] == "high"

    # Also record a ROBINS-I appraisal on cohort-gamma (independent from RoB 2).
    robins = client.put(
        f"/collections/{cid}/risk-of-bias/cohort-gamma",
        json={
            "tool": "robins_i",
            "reviewer": "reviewer_a",
            "domains": _robins_i_domains(d1="moderate"),
        },
    )
    assert robins.status_code == 200
    assert robins.json()["overall"] == "moderate"

    # CSV escapes leading "=" formula injection and carries robvis D1..D5 + Overall columns.
    csv_resp = client.get(
        f"/collections/{cid}/risk-of-bias", params={"tool": "rob2", "format": "csv"}
    )
    assert csv_resp.status_code == 200
    assert "Study,DocumentID,Status,D1,D2,D3,D4,D5,Overall,Reviewers" in csv_resp.text
    assert "'=Beta Open-Label Trial <v2>" in csv_resp.text

    # Markdown renders cleanly with agreement and domain breakdown.
    md_resp = client.get(
        f"/collections/{cid}/risk-of-bias", params={"tool": "rob2", "format": "markdown"}
    )
    assert md_resp.status_code == 200
    assert "# Cochrane RoB 2 Risk-of-Bias Summary" in md_resp.text
    assert "Dual-reviewer agreement:" in md_resp.text

    # Standalone SVG parses as valid XML and escapes "<v2>" properly.
    svg_resp = client.get(
        f"/collections/{cid}/risk-of-bias", params={"tool": "rob2", "format": "svg"}
    )
    assert svg_resp.status_code == 200
    assert svg_resp.headers["content-security-policy"] == "default-src 'none'; sandbox"
    root = ElementTree.fromstring(svg_resp.text)  # noqa: S314
    assert root.tag.endswith("svg")
    assert "&lt;v2&gt;" in svg_resp.text

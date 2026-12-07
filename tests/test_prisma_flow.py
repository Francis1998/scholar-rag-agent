"""PRISMA 2020 flow counts from saved imports and decisions: arithmetic, provenance, safety."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx
import pytest
from fastapi.testclient import TestClient
from scripts.demo_evidence_export import offline_settings

from api.application import create_app
from api.dependencies import AppContainer
from ingestion.reference_import import (
    ImportedPaper,
    ImportFileSummary,
    ImportTarget,
    ImportTotals,
    LabelCounts,
    ReferenceImportRecord,
    UploadedFile,
)
from retrieval.models import Document
from storage.dual_screening import (
    BasisReference,
    ProtocolChange,
    ResolutionSubmission,
    ReviewerSubmission,
)
from storage.paper_collections import CollectionEdit, CollectionError, PaperCollection
from storage.paper_screening import ScreeningSubmission
from storage.prisma_flow import (
    MemberOutcome,
    PrismaCount,
    PrismaFlow,
    PrismaInputs,
    PrismaOverrides,
    ScreeningOutcomes,
    build_prisma_flow,
    flow_digest,
    parse_overrides,
    read_prisma_inputs,
)
from storage.prisma_render import (
    export_prisma_flow,
    render_csv,
    render_markdown,
    render_mermaid,
    render_prisma_flow,
    render_svg,
)

HOSTILE = 'Shift <script>alert("x")</script> & ]]> <!-- \u202eevil'
RIS = """TY  - JOUR
TI  - Caffeine timing and sleep onset in adolescents: a randomised crossover trial
PY  - 2021
DO  - 10.5555/SLEEP.2021.001
AB  - Evening caffeine delayed sleep onset.
ER  - 

TY  - JOUR
AB  - An exported record that lost its title.
ER  - 

TY  - JOUR
TI  - Blue light exposure and melatonin suppression in shift workers
PY  - 2019
DO  - 10.5555/LIGHT.2019.042
ER  - 

TY  - JOUR
TI  - Napping and declarative memory consolidation in older adults
PY  - 2020
DO  - 10.5555/NAP.2020.007
ER  - 
"""
CSL = [
    {
        "id": "z1",
        "type": "article-journal",
        "title": "Caffeine Timing and Sleep Onset in Adolescents: A Randomised Crossover Trial",
        "DOI": "10.5555/sleep.2021.001",
        "issued": {"date-parts": [[2021]]},
    },
    {
        "id": "z2",
        "type": "article-journal",
        "title": "Exercise timing and subjective sleep quality in students",
        "DOI": "10.5555/EX.2022.010",
        "issued": {"date-parts": [[2022]]},
    },
    {
        "id": "z3",
        "type": "article-journal",
        "title": f"Melatonin for jet lag {HOSTILE}",
        "DOI": "10.5555/JET.2018.003",
        "issued": {"date-parts": [[2018]]},
    },
]
REGISTER_CSV = (
    "title,doi,year\n"
    "Blue light exposure and melatonin suppression in shift workers,10.5555/light.2019.042,2019\n"
    "Weekend catch-up sleep and metabolic markers,10.5555/WEEKEND.2023.5,2023\n"
)
WRONG_POPULATION = "Wrong population: shift workers"


@dataclass
class Scenario:
    client: TestClient
    container: AppContainer
    collection: PaperCollection
    ids: dict[str, str]
    database: Path

    @property
    def url(self) -> str:
        return f"/collections/{self.collection.collection_id}/prisma-flow"

    def get(self, **params: object) -> httpx.Response:
        return self.client.get(
            self.url, params={"collection_revision": self.collection.revision, **params}
        )

    def flow(self, overrides: PrismaOverrides | None = None) -> PrismaFlow:
        inputs = read_prisma_inputs(
            self.container.paper_screening,
            self.collection.collection_id,
            collection_revision=self.collection.revision,
        )
        return build_prisma_flow(inputs, overrides)

    def decide(self, key: str, decision: str, reason: str) -> None:
        self.container.paper_screening.submit(
            self.collection.collection_id,
            self.ids[key],
            ScreeningSubmission(
                collection_revision=self.collection.revision,
                expected_decision_revision=0,
                decision=decision,
                reason=reason,
            ),
        )


def _commit(container: AppContainer, files: list[UploadedFile], target: ImportTarget) -> str:
    preview = container.reference_imports.preview(files, target)
    return container.reference_imports.commit(preview.draft_id).record.import_id


def _titled(container: AppContainer, collection: PaperCollection) -> dict[str, str]:
    keys = {
        "Caffeine": "caffeine",
        "Blue light": "light",
        "Napping": "nap",
        "Exercise": "exercise",
        "Melatonin": "jetlag",
        "Weekend": "weekend",
        "Actigraphy": "direct",
    }
    with container.paper_collections.resolved_collection(collection.collection_id) as (
        connection,
        _,
    ):
        rows = connection.execute(
            "SELECT document_id, title FROM documents WHERE document_id IN "
            "(SELECT value FROM json_each(?))",
            (json.dumps(collection.document_ids),),
        ).fetchall()
    return {
        key: row[0] for row in rows for prefix, key in keys.items() if row[1].startswith(prefix)
    }


@pytest.fixture
def scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Scenario]:
    """Two imports (RIS + CSL-JSON, then a register CSV), a removal and a direct addition."""

    def denied(*args: object, **kwargs: object) -> None:
        raise AssertionError("PRISMA flows must not use the network.")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", denied)
    app = create_app(offline_settings(tmp_path / "prisma.sqlite3"))
    with TestClient(app) as client:
        container: AppContainer = app.state.container
        _commit(
            container,
            [
                UploadedFile("pubmed-search.ris", RIS.encode()),
                UploadedFile("zotero-library.json", json.dumps(CSL).encode()),
            ],
            ImportTarget(new_collection_name="Sleep review"),
        )
        (summary,) = container.paper_collections.list_collections().collections
        collection = container.paper_collections.get(summary.collection_id)
        _commit(
            container,
            [UploadedFile("trials-register.csv", REGISTER_CSV.encode())],
            ImportTarget(
                collection_id=collection.collection_id, collection_revision=collection.revision
            ),
        )
        collection = container.paper_collections.get(collection.collection_id)
        container.document_store.add_documents(
            [
                Document(
                    document_id="pubmed-direct-1",
                    title="Actigraphy-measured sleep in adolescents",
                    text="Synthetic abstract.",
                    source="https://pubmed.ncbi.nlm.nih.gov/1/",
                    metadata={"source_type": "pubmed"},
                )
            ],
            [],
        )
        exercise = _titled(container, collection)["exercise"]
        collection = container.paper_collections.edit(
            collection.collection_id,
            changes=CollectionEdit(
                name=collection.name,
                expected_revision=collection.revision,
                add_document_ids=("pubmed-direct-1",),
                remove_document_ids=(exercise,),
            ),
        )
        yield Scenario(
            client,
            container,
            collection,
            {**_titled(container, collection), "exercise": exercise},
            tmp_path / "prisma.sqlite3",
        )


def _screen_single(scenario: Scenario, direct: str = "unsure") -> None:
    scenario.decide("caffeine", "include", "Adolescents, caffeine timing, sleep onset")
    scenario.decide("nap", "include", "Older adults, napping, sleep-dependent memory")
    scenario.decide("light", "exclude", WRONG_POPULATION)
    scenario.decide("jetlag", "exclude", WRONG_POPULATION)
    scenario.decide("weekend", "exclude", "Not a sleep outcome")
    scenario.decide("direct", direct, "Need the full text")


def _parse_svg(svg: str) -> ElementTree.Element:
    # The renderer's own output; parsing it proves it is well-formed XML.
    return ElementTree.fromstring(svg.encode("utf-8"))  # noqa: S314


def _svg_text(svg: str) -> str:
    """Visible SVG text with wrapped lines rejoined by one space."""
    root = _parse_svg(svg)
    return " ".join(element.text or "" for element in root.iter("{http://www.w3.org/2000/svg}text"))


def _counts(flow: PrismaFlow) -> dict[str, int | None]:
    names = (
        "identified",
        "duplicates_removed",
        "automation_excluded",
        "other_removed",
        "records_screened",
        "records_excluded",
        "records_awaiting",
        "reports_sought",
        "reports_not_retrieved",
        "reports_assessed",
        "reports_excluded",
        "studies_included",
        "reports_included",
    )
    return {name: getattr(flow, name).count for name in names}


def _invariants(flow: PrismaFlow) -> None:
    counts = _counts(flow)
    removed = sum(counts[name] or 0 for name in ("duplicates_removed", "automation_excluded"))
    removed += counts["other_removed"] or 0
    assert counts["identified"] == sum(source.records for source in flow.sources)
    assert counts["identified"] == flow.databases + flow.registers
    assert (counts["identified"] or 0) - removed == flow.current_members
    assert all(check.holds for check in flow.checks)
    if flow.screening_withheld:
        return
    screened, excluded = counts["records_screened"] or 0, counts["records_excluded"] or 0
    assert screened + (counts["records_awaiting"] or 0) == flow.current_members
    assert screened - excluded == counts["reports_sought"]
    assert (counts["reports_sought"] or 0) - (counts["reports_not_retrieved"] or 0) == counts[
        "reports_assessed"
    ]
    assert (counts["reports_assessed"] or 0) - (counts["reports_excluded"] or 0) == counts[
        "reports_included"
    ]
    assert 0 <= (counts["studies_included"] or 0) <= (counts["reports_included"] or 0)


def test_single_reviewer_flow_partitions_every_record_with_provenance(scenario: Scenario) -> None:
    _screen_single(scenario)
    flow = scenario.flow()

    assert _counts(flow) == {
        "identified": 10,
        "duplicates_removed": 2,
        "automation_excluded": 0,
        "other_removed": 2,
        "records_screened": 5,
        "records_excluded": 3,
        "records_awaiting": 1,
        "reports_sought": 2,
        "reports_not_retrieved": 0,
        "reports_assessed": 2,
        "reports_excluded": 0,
        "studies_included": 2,
        "reports_included": 2,
    }
    _invariants(flow)
    ids = scenario.ids
    assert [(source.label, source.records) for source in flow.sources] == [
        ("pubmed-search.ris (RIS)", 4),
        ("zotero-library.json (CSL-JSON)", 3),
        ("trials-register.csv (CSV)", 2),
        ("Collection members added without an import record (source: pubmed)", 1),
    ]
    assert [source.key.split(":")[-1] for source in flow.sources] == ["1", "2", "1", "pubmed"]
    assert flow.sources[-1].document_ids == (ids["direct"],)
    assert (flow.duplicates_within_import, flow.duplicates_of_existing_members) == (1, 1)
    assert [(group.reason, group.count) for group in flow.other_removed_reasons] == [
        ("skipped by import: missing_title", 1),
        ("imported, then removed from the collection", 1),
    ]
    assert [item.document_id for item in flow.removed_after_import] == [ids["exercise"]]
    assert [
        (group.reason, group.count, group.document_ids) for group in flow.records_excluded_reasons
    ] == [
        (WRONG_POPULATION, 2, (ids["light"], ids["jetlag"])),
        ("Not a sleep outcome", 1, (ids["weekend"],)),
    ]
    decisions = flow.records_excluded.provenance.decisions
    assert [(ref.basis, ref.reviewers, ref.revisions) for ref in decisions] == [
        ("single_reviewer_decision", ("default",), (1,))
    ] * 3
    assert flow.reports_sought.provenance.document_ids == (ids["caffeine"], ids["nap"])
    assert flow.records_awaiting.provenance.document_ids == (ids["direct"],)
    assert flow.awaiting_breakdown == {"unsure": 1}
    assert flow.reports_not_retrieved.basis == "derived" and not flow.complete
    assert flow.screening_mode == "single_reviewer" and not flow.screening_withheld
    assert any("1 of 6 current members await" in note for note in flow.notes)
    assert flow.import_ids == tuple(source.import_id for source in flow.sources[::2][:2])


def test_imported_labels_and_stale_decisions_never_count_as_screened(scenario: Scenario) -> None:
    flow = scenario.flow()

    assert flow.records_screened.count == 0 and flow.records_awaiting.count == 6
    assert flow.awaiting_breakdown == {"unscreened": 6}
    _screen_single(scenario)
    collection = scenario.collection
    scenario.collection = scenario.container.paper_collections.edit(
        collection.collection_id,
        changes=CollectionEdit(
            name="Sleep review (renamed)", expected_revision=collection.revision
        ),
    )
    stale = scenario.flow()

    assert stale.records_screened.count == 0 and stale.awaiting_breakdown == {"stale": 6}
    assert stale.studies_included.count == 0
    _invariants(stale)


def test_overrides_are_labelled_user_supplied_in_every_format(scenario: Scenario) -> None:
    _screen_single(scenario, direct="exclude")
    key = scenario.flow().sources[0].key
    overrides = parse_overrides(
        json.dumps(
            {
                "sources": {
                    key: {"label": "PubMed (MEDLINE)", "records": 6},
                    "direct:pubmed": {"kind": "register"},
                },
                "automation_excluded": 2,
                "reports_excluded": [{"reason": "No sleep outcome at full text", "count": 1}],
            }
        )
    )
    flow = scenario.flow(overrides)

    _invariants(flow)
    assert (flow.identified.count, flow.identified.basis, flow.identified.replaced_count) == (
        12,
        "user_supplied",
        10,
    )
    assert (flow.automation_excluded.basis, flow.automation_excluded.replaced_count) == (
        "user_supplied",
        0,
    )
    assert (flow.databases, flow.registers) == (11, 1)
    first = flow.sources[0]
    assert (first.label, first.recorded_label, first.label_basis, first.records_basis) == (
        "PubMed (MEDLINE)",
        "pubmed-search.ris (RIS)",
        "user_supplied",
        "user_supplied",
    )
    assert flow.sources[-1].kind_basis == "user_supplied"
    assert (flow.reports_excluded.count, flow.reports_excluded.basis) == (1, "user_supplied")
    assert (flow.reports_included.count, flow.studies_included.count) == (1, 1)
    assert flow.reports_included.provenance.document_ids == ()
    svg = render_svg(flow)
    assert "Records marked as ineligible by automation tools (n = 2)\u2021" in svg
    assert "PubMed (MEDLINE) (n = 6)\u2021" in svg and "Registers (n = 1)" in svg
    assert "No sleep outcome at full text (n = 1)\u2021" in svg
    markdown = render_markdown(flow)
    assert (
        "| Identification | Records marked as ineligible by automation tools | 2 | "
        "user-supplied \u2021 | 0 |" in markdown
    )
    assert "| `" + key + "` | PubMed \\(MEDLINE\\) | database | 6 | user-supplied" in markdown
    assert "#8225;" in render_mermaid(flow)
    rows = {line.split(",")[0]: line for line in render_csv(flow).splitlines()}
    assert rows["database_specific_results"].endswith(
        '"PubMed (MEDLINE) \u2021, 6; zotero-library.json (CSL-JSON), 3; '
        'trials-register.csv (CSV), 2"'
    )
    assert rows["register_specific_results"].endswith(
        '"Collection members added without an import record (source: pubmed) \u2021, 1"'
    )
    assert rows["excluded_automatic"].endswith(",2")
    assert rows["dbr_excluded"].endswith(',"No sleep outcome at full text \u2021, 1"')
    assert json.loads(flow.to_json())["overrides"]["automation_excluded"] == 2


def test_studies_override_allows_several_reports_per_study(scenario: Scenario) -> None:
    _screen_single(scenario)
    flow = scenario.flow(PrismaOverrides(studies_included=1))

    assert (flow.studies_included.count, flow.studies_included.basis) == (1, "user_supplied")
    assert (flow.reports_included.count, flow.reports_included.basis) == (2, "derived")
    assert "Studies included in review (n = 1)\u2021" in render_svg(flow)


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"automation_excluded": 1}, "minus records removed before screening (5) is 5, but"),
        ({"other_removed": 0}, "records identified (10) minus records removed before"),
        ({"reports_not_retrieved": 3}, "reports not retrieved (3) exceeds reports sought"),
        (
            {"reports_excluded": [{"reason": "a", "count": 2}, {"reason": "b", "count": 1}]},
            "reports excluded (3) exceeds reports assessed for eligibility (2)",
        ),
        ({"studies_included": 5}, "studies included (5) must be between 1 and the reports"),
        ({"studies_included": 0}, "studies included (0) must be between 1"),
    ],
)
def test_inconsistent_overrides_fail_with_an_explanation(
    scenario: Scenario, overrides: dict[str, object], fragment: str
) -> None:
    _screen_single(scenario)
    response = scenario.get(overrides=json.dumps(overrides))

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "prisma_overrides_inconsistent"
    assert fragment in detail["message"] and "nothing was drawn" in detail["message"]
    with pytest.raises(CollectionError) as raised:
        scenario.flow(PrismaOverrides.model_validate(overrides))
    assert raised.value.status_code == 422


@pytest.mark.parametrize(
    "raw",
    [
        '{"bogus": 1}',
        '{"automation_excluded": -1}',
        '{"automation_excluded": 1.0}',
        '{"automation_excluded": true}',
        '{"automation_excluded": NaN}',
        '{"automation_excluded": 1, "automation_excluded": 2}',
        '{"automation_excluded": 100000001}',
        "[1]",
        "not json",
        '{"sources": {"direct:arxiv": {"label": "arXiv"}}}',
        '{"sources": {"direct:pubmed": {}}}',
        '{"sources": {"../etc": {"label": "x"}}}',
        '{"reports_excluded": [{"reason": "a", "count": 1}, {"reason": "a", "count": 1}]}',
        '{"reports_excluded": [{"reason": "two\\nlines", "count": 1}]}',
        '{"reports_excluded": [{"reason": "zero", "count": 0}]}',
        '{"sources": {"direct:pubmed": {"label": "' + "x" * 201 + '"}}}',
    ],
)
def test_invalid_overrides_fail_without_echoing_input(scenario: Scenario, raw: str) -> None:
    response = scenario.get(overrides=raw)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_prisma_overrides"
    assert "bogus" not in detail["message"] and "arxiv" not in detail["message"]


def _review(scenario: Scenario, reviewer: str, key: str, decision: str, reason: str) -> None:
    scenario.container.dual_screening.submit(
        scenario.collection.collection_id,
        scenario.ids[key],
        ReviewerSubmission(
            reviewer=reviewer,
            collection_revision=scenario.collection.revision,
            expected_decision_revision=0,
            decision=decision,
            reason=reason,
        ),
    )


def _team_reviews(scenario: Scenario) -> None:
    for key, ana, ben in (
        ("caffeine", "include", "include"),
        ("nap", "include", "exclude"),
        ("light", "exclude", "exclude"),
        ("jetlag", "exclude", "exclude"),
        ("weekend", "exclude", "include"),
    ):
        _review(scenario, "ana", key, ana, f"SECRET-ANA-{key}")
        reason = "SECRET-ANA-light" if key == "light" else f"SECRET-BEN-{key}"
        _review(scenario, "ben", key, ben, reason)
    _review(scenario, "ana", "direct", "include", "SECRET-ANA-direct")


def test_blind_mode_withholds_every_screening_outcome(scenario: Scenario) -> None:
    _team_reviews(scenario)
    flow = scenario.flow()

    assert flow.screening_mode == "team" and flow.blind_mode and flow.screening_withheld
    assert all(
        getattr(flow, name).basis == "withheld"
        for name in ("records_screened", "records_excluded", "reports_sought", "studies_included")
    )
    assert flow.identified.count == 10 and flow.current_members == 6
    assert [check.name for check in flow.checks] == ["identification"]
    _invariants(flow)
    outputs = [scenario.get(format=fmt) for fmt in ("json", "markdown", "svg", "mermaid")]
    for response in outputs:
        assert response.status_code == 200
        assert "SECRET" not in response.text and "team_agreement" not in response.text
        assert "single_reviewer_decision" not in response.text
    assert "Records screened (withheld: blind mode is on)" in outputs[2].text
    data = json.loads(outputs[0].text)
    assert data["records_excluded_reasons"] == [] and data["awaiting_breakdown"] == {}
    assert data["records_screened"] == {
        "count": None,
        "basis": "withheld",
        "replaced_count": None,
        "provenance": {"import_ids": [], "document_ids": [], "decisions": []},
    }
    csv_response = scenario.get(format="csv")
    assert csv_response.status_code == 409
    assert csv_response.json()["detail"]["code"] == "screening_blind_mode_on"
    full_text = scenario.get(overrides='{"reports_not_retrieved": 0}')
    assert full_text.status_code == 409 and "SECRET" not in full_text.text
    identification = scenario.flow(PrismaOverrides(duplicates_removed=2))
    assert identification.duplicates_removed.basis == "user_supplied"


def test_unblinded_team_counts_only_final_outcomes(scenario: Scenario) -> None:
    _team_reviews(scenario)
    dual = scenario.container.dual_screening
    collection_id = scenario.collection.collection_id
    dual.set_protocol(
        collection_id,
        ProtocolChange(
            blind=False,
            exclusion_reasons_must_match=False,
            expected_protocol_revision=0,
            changed_by="lead",
        ),
    )
    dual.resolve(
        collection_id,
        scenario.ids["nap"],
        ResolutionSubmission(
            resolver="lead",
            collection_revision=scenario.collection.revision,
            expected_resolution_revision=0,
            expected_basis=(
                BasisReference(reviewer="ana", revision=1),
                BasisReference(reviewer="ben", revision=1),
            ),
            decision="include",
            rationale="Lead: memory outcome qualifies",
        ),
    )
    flow = scenario.flow()

    ids = scenario.ids
    assert (flow.screening_mode, flow.blind_mode, flow.screening_withheld) == ("team", False, False)
    assert _counts(flow)["records_screened"] == 4
    assert flow.records_excluded.provenance.document_ids == (ids["light"], ids["jetlag"])
    assert [(group.reason, group.count) for group in flow.records_excluded_reasons] == [
        ("SECRET-ANA-light", 1),
        (None, 1),
    ]
    assert flow.awaiting_breakdown == {"single_review": 1, "conflict": 1}
    assert flow.reports_sought.provenance.document_ids == (ids["caffeine"], ids["nap"])
    refs = {ref.document_id: ref for ref in flow.records_screened.provenance.decisions}
    assert (refs[ids["nap"]].basis, refs[ids["nap"]].reviewers) == ("team_resolution", ("lead",))
    assert (refs[ids["caffeine"]].basis, refs[ids["caffeine"]].reviewers) == (
        "team_agreement",
        ("ana", "ben"),
    )
    assert ids["weekend"] not in refs and ids["direct"] not in refs
    _invariants(flow)
    assert "No single recorded reason (independent reviewers gave different reasons)" in (
        _svg_text(render_svg(flow))
    )
    response = scenario.client.get(
        "/explore/screening-conflicts",
        params={
            "collection_id": collection_id,
            "collection_revision": scenario.collection.revision,
        },
    )
    assert "download-prisma-flow-svg" in response.text


def _record(
    import_id: str,
    collection_id: str,
    files: list[tuple[str, str, int, int, int, int, dict[str, int]]],
    papers: list[tuple[str, int]],
    created: datetime,
    revision: int = 1,
) -> ReferenceImportRecord:
    summaries = []
    for index, (name, fmt, read, within, existing, new, skipped) in enumerate(files, 1):
        summaries.append(
            ImportFileSummary(
                file_index=index,
                file_name=name,
                format=fmt,
                format_detected=True,
                sha256=hashlib.sha256(name.encode()).hexdigest(),
                byte_count=100,
                records_read=read,
                records_skipped=sum(skipped.values()),
                duplicates_in_import=within,
                duplicates_in_collection=existing,
                papers_to_add=new,
                labels=LabelCounts(unlabelled=read),
                skipped_reasons=skipped,
            )
        )

    def total(name: str) -> int:
        return sum(getattr(item, name) for item in summaries)

    return ReferenceImportRecord(
        import_id=import_id,
        draft_id="imd_" + import_id[4:],
        collection_id=collection_id,
        collection_revision=revision,
        created_at=created,
        totals=ImportTotals(
            files=len(summaries),
            records_read=total("records_read"),
            records_skipped=total("records_skipped"),
            duplicates_in_import=total("duplicates_in_import"),
            duplicates_in_collection=total("duplicates_in_collection"),
            papers_to_add=total("papers_to_add"),
            existing_documents_reused=0,
            labels=LabelCounts(unlabelled=total("records_read")),
        ),
        files=tuple(summaries),
        papers=tuple(
            ImportedPaper(document_id=document, file_index=index, record_index=n, created=True)
            for n, (document, index) in enumerate(papers, 1)
        ),
    )


COLLECTION_ID = "col_" + "c" * 32
FIRST, SECOND = "imp_" + "1" * 32, "imp_" + "2" * 32


def _pure_inputs() -> PrismaInputs:
    """Hostile names and reasons, a re-import after removal and a direct member."""
    members = ("paper-a", "paper-b", "paper-c", "paper-d", "direct-1")
    first = _record(
        FIRST,
        COLLECTION_ID,
        [
            (f"{HOSTILE}.ris", "ris", 5, 0, 0, 4, {"missing_title": 1}),
            ("embase;export,2026.csv", "csv", 3, 2, 0, 1, {}),
        ],
        [("paper-a", 1), ("paper-b", 1), ("paper-c", 1), ("paper-x", 1), ("paper-d", 2)],
        datetime(2026, 12, 1, 9, 0, tzinfo=UTC),
    )
    second = _record(
        SECOND,
        COLLECTION_ID,
        [("re-export.ris", "ris", 2, 0, 1, 1, {})],
        [("paper-c", 1)],
        datetime(2026, 12, 2, 9, 0, tzinfo=UTC),
        revision=2,
    )
    outcomes = (
        *(
            MemberOutcome(
                document_id=document,
                status=status,
                exclusion_reason=reason,
                decision={
                    "document_id": document,
                    "basis": "single_reviewer_decision",
                    "reviewers": ("default",),
                    "revisions": (1,),
                },
            )
            for document, status, reason in (
                ("paper-a", "include", None),
                ("paper-b", "include", None),
                ("paper-c", "exclude", HOSTILE + "\nsecond line"),
                ("paper-d", "include", None),
                ("direct-1", "exclude", "=HYPERLINK(1)"),
            )
        ),
    )
    return PrismaInputs(
        collection=PaperCollection(
            collection_id=COLLECTION_ID, name=f"Review {HOSTILE}", revision=3, document_ids=members
        ),
        imports=(second, first),
        member_source_types={
            **dict.fromkeys(members[:4], "reference_import"),
            "direct-1": "Weird type!",
        },
        screening=ScreeningOutcomes(
            mode="single_reviewer", blind=False, withheld=False, outcomes=outcomes
        ),
    )


def test_reimport_after_removal_and_odd_source_types_stay_consistent() -> None:
    flow = build_prisma_flow(_pure_inputs())

    assert flow.import_ids == (FIRST, SECOND)
    assert [item.model_dump() for item in flow.removed_after_import] == [
        {"import_id": FIRST, "document_id": "paper-c"},
        {"import_id": FIRST, "document_id": "paper-x"},
    ]
    assert [source.key for source in flow.sources][-1] == "direct:other"
    assert _counts(flow)["identified"] == 11 and _counts(flow)["other_removed"] == 3
    _invariants(flow)


def test_svg_is_well_formed_escaped_and_self_contained() -> None:
    flow = build_prisma_flow(_pure_inputs())
    svg = render_svg(flow)
    root = _parse_svg(svg)

    namespace = "{http://www.w3.org/2000/svg}"
    tags = {element.tag.removeprefix(namespace) for element in root.iter()}
    assert tags <= {"svg", "title", "desc", "defs", "marker", "path", "rect", "text", "g"}
    assert "<script" not in svg and "<!--" not in svg and "]]>" not in svg
    assert "\u202e" not in svg and "href" not in svg and "style" not in svg
    assert "http" not in svg.replace('xmlns="http://www.w3.org/2000/svg"', "")
    texts = _svg_text(svg)
    assert 'Shift <script>alert("x")</script> & ]]> <!-- \ufffdevil.ris (RIS) (n = 5)' in texts
    assert "second line" in texts and flow.flow_sha256 in texts
    assert root.attrib["width"] == "1000" and root.attrib["viewBox"].startswith("0 0 1000 ")
    inline = render_svg(flow, standalone=False)
    assert not inline.startswith("<?xml") and 'width="100%"' in inline
    mermaid = render_mermaid(flow)
    assert "<script" not in mermaid and "#60;script#62;" in mermaid and "\n    end\n" in mermaid
    labels = re.findall(r'^\s+\w+\["(.*)"\]$', mermaid, re.MULTILINE)
    assert labels and all('"' not in label for label in labels)
    markdown = render_markdown(flow)
    prose, diagram = markdown.split("```mermaid\n")
    assert re.search(r"(?<!\\)[<>&]", prose) is None and "\\<script\\>" in prose
    assert "<script" not in diagram and "<br/>" in diagram
    rows = {line.split(",")[0]: line for line in render_csv(flow).splitlines()}
    assert "embase export 2026.csv (CSV), 3" in rows["database_specific_results"]
    parsed = {row["data"]: row["n"] for row in csv.DictReader(io.StringIO(render_csv(flow)))}
    assert not set("'\"\\") & set(parsed["database_specific_results"])


def test_rendering_is_deterministic_golden_output() -> None:
    first, second = build_prisma_flow(_pure_inputs()), build_prisma_flow(_pure_inputs())

    assert first == second
    digests = {
        fmt: hashlib.sha256(render_prisma_flow(first, fmt).encode()).hexdigest()[:16]
        for fmt in ("json", "markdown", "svg", "mermaid", "csv")
    }
    assert {fmt: render_prisma_flow(second, fmt) for fmt in digests} == {
        fmt: render_prisma_flow(first, fmt) for fmt in digests
    }
    assert first.flow_sha256 == "c08f1c6313cf28dbc58ab5f8bf54947d5330b1f62d53026f16ade39352b62358"
    assert digests == {
        "json": "23e7ce135a2278ec",
        "markdown": "48d4f3a21ced34e2",
        "svg": "7b41134565bbc942",
        "mermaid": "e4a139fa7870d3e4",
        "csv": "eac4feb25c78797e",
    }


def test_tampered_flows_are_rejected_before_rendering() -> None:
    flow = build_prisma_flow(_pure_inputs())
    tampered = flow.model_copy(update={"records_screened": PrismaCount(count=99, basis="recorded")})

    for render in (render_svg, render_markdown, render_mermaid, render_csv, PrismaFlow.to_json):
        with pytest.raises(CollectionError) as raised:
            render(tampered)
        assert (raised.value.code, raised.value.status_code) == ("invalid_prisma_flow", 409)
    failing = {
        **flow.model_dump(mode="json"),
        "checks": [{**flow.checks[0].model_dump(), "holds": False}],
    }
    with pytest.raises(ValueError, match="consistency check"):
        PrismaFlow.model_validate({**failing, "flow_sha256": flow_digest(failing)})


@pytest.mark.parametrize(
    ("fmt", "media_type", "extension"),
    [
        ("json", "application/json", "json"),
        ("markdown", "text/markdown; charset=utf-8", "md"),
        ("svg", "image/svg+xml", "svg"),
        ("mermaid", "text/plain; charset=utf-8", "mmd"),
        ("csv", "text/csv; charset=utf-8", "csv"),
    ],
)
def test_api_downloads_match_python_bytes_with_safe_headers(
    scenario: Scenario, fmt: str, media_type: str, extension: str
) -> None:
    _screen_single(scenario, direct="exclude" if fmt == "csv" else "unsure")
    response = scenario.get(format=fmt)

    collection = scenario.collection
    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    assert response.headers["content-disposition"] == (
        f'attachment; filename="prisma-flow-{collection.collection_id}-r{collection.revision}.'
        f'{extension}"'
    )
    assert response.headers["content-security-policy"] == "default-src 'none'; sandbox"
    assert response.headers["cache-control"] == "no-store"
    expected = export_prisma_flow(
        scenario.container.paper_screening,
        collection.collection_id,
        collection_revision=collection.revision,
        format=fmt,  # type: ignore[arg-type]
    )
    assert response.content == expected.content
    if fmt != "csv":
        assert scenario.flow().flow_sha256 in response.text


def test_api_rejects_bad_requests_and_stale_revisions(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    collection = scenario.collection
    missing = "/collections/col_" + "0" * 32 + "/prisma-flow"
    cases = [
        (scenario.client.get(missing, params={"collection_revision": 1}), 404),
        (scenario.get(collection_revision=collection.revision + 1), 409),
        (scenario.client.post(scenario.url, params={"collection_revision": 1}), 405),
        (scenario.get(format="pdf"), 422),
        (scenario.get(extra="1"), 422),
        (scenario.client.get(scenario.url + "?collection_revision=1&collection_revision=1"), 422),
        (scenario.client.get(scenario.url + "?collection_revision=%2B1"), 422),
        (scenario.client.get(scenario.url, params={"collection_revision": "1\x00"}), 422),
        (
            scenario.client.get("/collections/not-a-collection/prisma-flow?collection_revision=1"),
            422,
        ),
    ]
    monkeypatch.setattr("api.prisma_flow.MAX_QUERY_BYTES", 64)
    cases.append((scenario.get(overrides="{}" + " " * 64), 422))
    for response, status in cases:
        assert response.status_code == status, response.text
        assert response.headers["cache-control"] == "no-store"
    codes = [response.json()["detail"]["code"] for response, _ in cases]
    assert codes[:3] == [
        "collection_not_found",
        "collection_revision_conflict",
        "prisma_flow_method_not_allowed",
    ]
    assert set(codes[3:]) == {"invalid_prisma_flow_request"}
    assert cases[2][0].headers["allow"] == "GET"


def test_invalid_saved_import_record_fails_closed(scenario: Scenario) -> None:
    connection = sqlite3.connect(scenario.database)
    with connection:
        record = json.loads(
            connection.execute("SELECT record FROM reference_imports").fetchone()[0]
        )
        record["totals"]["records_read"] += 1
        connection.execute(
            "UPDATE reference_imports SET record = ? WHERE import_id = ?",
            (json.dumps(record), record["import_id"]),
        )
    connection.close()
    response = scenario.get()

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "invalid_reference_import_record"


def test_collection_page_links_to_the_read_only_explorer_page(scenario: Scenario) -> None:
    _screen_single(scenario)
    collection = scenario.collection
    page = scenario.client.get(
        "/explore/collection",
        params={
            "collection_id": collection.collection_id,
            "collection_revision": collection.revision,
        },
    )
    links = dict(re.findall(r'<a id="([^"]+)" href="([^"]+)"', page.text))
    assert links["download-prisma-flow-svg"].endswith(
        "prisma-flow?collection_revision=3&amp;format=svg"
    )
    explorer = scenario.client.get(links["prisma-flow"].replace("&amp;", "&"))

    assert explorer.status_code == 200
    assert explorer.headers["content-security-policy"].startswith("default-src 'none'")
    text = explorer.text
    assert (
        '<figure id="prisma-diagram"><svg xmlns="http://www.w3.org/2000/svg" width="100%"' in text
    )
    assert "<?xml" not in text and "Back to collection inspection" in text
    assert '<code id="prisma-flow-sha256">' + scenario.flow().flow_sha256 in text
    assert "<th scope='row'>Records excluded</th><td>3</td><td>recorded</td>" in text
    assert "screening incomplete: 1 awaiting a decision" in text
    overrides = '{"reports_excluded": [{"reason": "<b>Wrong outcome</b>", "count": 1}]}'
    redrawn = scenario.client.get(
        "/explore/prisma-flow",
        params={
            "collection_id": collection.collection_id,
            "collection_revision": collection.revision,
            "overrides": overrides,
        },
    )
    assert redrawn.status_code == 200
    assert "&lt;b&gt;Wrong outcome&lt;/b&gt; (n = 1)\u2021" in redrawn.text
    assert "<b>Wrong outcome" not in redrawn.text
    assert "overrides=%7B%22reports_excluded%22" in redrawn.text
    assert "<th scope='row'>Reports excluded</th><td>1</td><td>user-supplied \u2021</td>" in (
        redrawn.text
    )


def test_explorer_page_explains_failures_without_echoing_input(scenario: Scenario) -> None:
    collection = scenario.collection
    base = {"collection_id": collection.collection_id, "collection_revision": collection.revision}
    inconsistent = scenario.client.get(
        "/explore/prisma-flow", params={**base, "overrides": '{"reports_not_retrieved": 9}'}
    )
    assert inconsistent.status_code == 422
    assert "reports not retrieved (9) exceeds reports sought for retrieval (0)" in (
        inconsistent.text
    )
    assert 'id="prisma-without-overrides"' in inconsistent.text
    invalid = scenario.client.get(
        "/explore/prisma-flow", params={**base, "overrides": '{"<script>": 1}'}
    )
    assert invalid.status_code == 422 and "<script>" not in invalid.text
    assert "overrides must be one JSON object" in invalid.text
    for params, status in (
        ({**base, "unknown": "1"}, 422),
        ({**base, "collection_revision": collection.revision + 1}, 409),
        ({"collection_id": "col_" + "0" * 32, "collection_revision": 1}, 404),
    ):
        assert scenario.client.get("/explore/prisma-flow", params=params).status_code == status
    blank = scenario.client.get("/explore/prisma-flow", params={**base, "overrides": "  \r\n"})
    assert blank.status_code == 200 and "overrides=" not in blank.text.split("<figure")[0]
    posted = scenario.client.post("/explore/prisma-flow", params=base)
    assert posted.status_code == 405 and posted.headers["allow"] == "GET"


# Regressions from the first review round: each failed before its fix.


def _sqlite_record(scenario: Scenario, update: dict[str, object] | None = None) -> None:
    """Rewrite the first saved import record in place, as corrupted or crafted storage."""
    connection = sqlite3.connect(scenario.database)
    with connection:
        import_id, raw = connection.execute(
            "SELECT import_id, record FROM reference_imports ORDER BY collection_revision LIMIT 1"
        ).fetchone()
        record = json.loads(raw)
        for key, value in (update or {}).items():
            record[key] = value
        connection.execute(
            "UPDATE reference_imports SET record = ? WHERE import_id = ?",
            (json.dumps(record), import_id),
        )
    connection.close()


def test_oversized_saved_import_records_fail_before_they_are_parsed(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = sqlite3.connect(scenario.database)
    raw = connection.execute("SELECT record FROM reference_imports LIMIT 1").fetchone()[0]
    connection.close()
    record = json.loads(raw)
    record["files"][0]["skipped_reasons"]["x" * 1_100_000] = 0
    _sqlite_record(scenario, {"files": record["files"]})
    response = scenario.get()

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "prisma_import_history_too_large"
    monkeypatch.setattr("storage.prisma_flow._MAX_IMPORT_HISTORY_CHARACTERS", 100)
    assert scenario.get().json()["detail"]["code"] == "prisma_import_history_too_large"


def test_explorer_shows_the_studies_check_as_an_inequality(scenario: Scenario) -> None:
    _screen_single(scenario)
    collection = scenario.collection
    page = scenario.client.get(
        "/explore/prisma-flow",
        params={
            "collection_id": collection.collection_id,
            "collection_revision": collection.revision,
            "overrides": '{"studies_included": 1}',
        },
    )

    assert "1 \u2264 2 (holds)" in page.text and "1 = 2 (holds)" not in page.text
    flow = scenario.flow(PrismaOverrides(studies_included=1))
    assert [(check.name, check.relation) for check in flow.checks][-1] == ("studies", "<=")


def test_lone_surrogates_in_override_text_are_invalid_overrides(scenario: Scenario) -> None:
    raw = '{"reports_excluded": [{"reason": "\\ud800", "count": 1}]}'
    response = scenario.get(overrides=raw)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_prisma_overrides"
    with pytest.raises(CollectionError) as raised:
        parse_overrides(raw)
    assert raised.value.code == "invalid_prisma_overrides"


def test_import_order_follows_collection_revisions_not_clocks() -> None:
    inputs = _pure_inputs()
    first, second = sorted(inputs.imports, key=lambda record: record.import_id)
    later_clock = first.model_copy(update={"created_at": datetime(2026, 12, 3, tzinfo=UTC)})
    flow = build_prisma_flow(
        inputs.model_copy(
            update={"imports": (second.model_copy(update={"collection_revision": 2}), later_clock)}
        )
    )

    assert flow.import_ids == (FIRST, SECOND)
    assert [(item.import_id, item.document_id) for item in flow.removed_after_import] == [
        (FIRST, "paper-c"),
        (FIRST, "paper-x"),
    ]


def test_negative_saved_counts_fail_closed() -> None:
    members = tuple(f"paper-{index}" for index in range(6))
    record = _record(
        FIRST,
        COLLECTION_ID,
        [("a.ris", "ris", 3, -1, 0, 4, {}), ("b.ris", "ris", 3, 1, 0, 2, {})],
        [(member, 1 if index < 4 else 2) for index, member in enumerate(members)],
        datetime(2026, 12, 1, tzinfo=UTC),
    )
    inputs = PrismaInputs(
        collection=PaperCollection(
            collection_id=COLLECTION_ID, name="Corrupted", revision=1, document_ids=members
        ),
        imports=(record,),
        member_source_types=dict.fromkeys(members, "reference_import"),
        screening=ScreeningOutcomes(
            mode="single_reviewer",
            blind=False,
            withheld=False,
            outcomes=tuple(
                MemberOutcome(document_id=member, status="awaiting", awaiting="unscreened")
                for member in members
            ),
        ),
    )

    with pytest.raises(CollectionError) as raised:
        build_prisma_flow(inputs)
    assert (raised.value.code, raised.value.status_code) == ("invalid_reference_import_record", 409)


def test_assessed_reports_keep_provenance_when_only_exclusions_are_supplied(
    scenario: Scenario,
) -> None:
    _screen_single(scenario)
    flow = scenario.flow(
        PrismaOverrides.model_validate({"reports_excluded": [{"reason": "No outcome", "count": 1}]})
    )

    assert flow.reports_assessed.provenance.document_ids == (
        scenario.ids["caffeine"],
        scenario.ids["nap"],
    )
    assert flow.reports_included.provenance.document_ids == ()


def test_source_type_is_read_from_metadata_of_any_size(scenario: Scenario) -> None:
    connection = sqlite3.connect(scenario.database)
    with connection:
        connection.execute(
            "UPDATE documents SET metadata = ? WHERE document_id = ?",
            (json.dumps({"source_type": "pubmed", "padding": "x" * 70_000}), "pubmed-direct-1"),
        )
    connection.close()

    assert scenario.flow().sources[-1].key == "direct:pubmed"


def _many_sources() -> PrismaInputs:
    members = tuple(f"paper-{index}" for index in range(10))
    record = _record(
        FIRST,
        COLLECTION_ID,
        [(f"export-{index}.ris", "ris", 1, 0, 0, 1, {}) for index in range(1, 11)],
        [(member, index) for index, member in enumerate(members, 1)],
        datetime(2026, 12, 1, tzinfo=UTC),
    )
    reasons = [f"Reason {index}" for index in range(9)]
    return PrismaInputs(
        collection=PaperCollection(
            collection_id=COLLECTION_ID, name="Many sources", revision=1, document_ids=members
        ),
        imports=(record,),
        member_source_types=dict.fromkeys(members, "reference_import"),
        screening=ScreeningOutcomes(
            mode="single_reviewer",
            blind=False,
            withheld=False,
            outcomes=tuple(
                MemberOutcome(
                    document_id=member,
                    status="exclude" if index < 9 else "include",
                    exclusion_reason=reasons[index] if index < 9 else None,
                    decision={
                        "document_id": member,
                        "basis": "single_reviewer_decision",
                        "reviewers": ("default",),
                        "revisions": (1,),
                    },
                )
                for index, member in enumerate(members)
            ),
        ),
    )


def test_summarised_sources_and_reasons_keep_their_user_marks() -> None:
    tenth = FIRST + ":10"
    overrides = {"sources": {tenth: {"records": 3}}, "automation_excluded": 2}
    flow = build_prisma_flow(_many_sources(), PrismaOverrides.model_validate(overrides))
    texts = _svg_text(render_svg(flow))

    assert "Databases (n = 12)\u2021" in texts
    assert "2 more sources (n = 4)\u2021; see the JSON or Markdown download" in texts
    assert "1 more reasons (n = 1); see the JSON or Markdown download" in texts
    assert "2 more sources (n = 4)#8225;" in render_mermaid(flow)
    unmarked = build_prisma_flow(_many_sources())
    assert "2 more sources (n = 2); see" in _svg_text(render_svg(unmarked))


def test_awaiting_box_is_a_status_note_not_a_screening_branch(scenario: Scenario) -> None:
    _screen_single(scenario)
    flow = scenario.flow()
    svg = render_svg(flow)

    assert "Records awaiting a screening decision (n = 1)" in _svg_text(svg)
    assert svg.count("marker-end") == 8
    mermaid = render_mermaid(flow)
    assert "awaiting[" in mermaid and "-> awaiting" not in mermaid


def test_svg_description_carries_every_box_for_screen_readers(scenario: Scenario) -> None:
    _screen_single(scenario)
    root = _parse_svg(render_svg(scenario.flow()))
    description = root.find("{http://www.w3.org/2000/svg}desc")

    assert description is not None and description.text is not None
    for text in (
        "Records identified from: Databases (n = 10)",
        "Records screened (n = 5)",
        f"{WRONG_POPULATION} (n = 2)",
        "Studies included in review (n = 2)",
    ):
        assert text in description.text


def test_markdown_keeps_long_reasons_whole(scenario: Scenario) -> None:
    reason = " ".join(["word"] * 150)
    scenario.decide("light", "exclude", reason)

    assert reason in render_markdown(scenario.flow())


def test_csv_refuses_incomplete_screening(scenario: Scenario) -> None:
    _screen_single(scenario)
    response = scenario.get(format="csv")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "prisma_screening_incomplete"


def test_csv_box_text_labels_derived_and_user_supplied_counts(scenario: Scenario) -> None:
    for key, decision in (
        ("caffeine", "include"),
        ("nap", "include"),
        ("light", "exclude"),
        ("jetlag", "exclude"),
        ("weekend", "exclude"),
        ("direct", "exclude"),
    ):
        scenario.decide(key, decision, "Synthetic reason")
    derived = {line.split(",")[0]: line for line in render_csv(scenario.flow()).splitlines()}
    key = scenario.flow().sources[0].key
    supplied = render_csv(
        scenario.flow(
            PrismaOverrides.model_validate(
                {"sources": {key: {"label": "PubMed"}}, "reports_not_retrieved": 0}
            )
        )
    )
    rows = {line.split(",")[0]: line for line in supplied.splitlines()}

    assert ",Reports not retrieved \u2020," in derived["dbr_notretrieved_reports"]
    assert ",Reports not retrieved \u2021," in rows["dbr_notretrieved_reports"]
    assert ",Records screened," in rows["records_screened"]
    assert '"PubMed \u2021, 4;' in rows["database_specific_results"]
    assert ",New studies included in review \u2020," in rows["new_studies"]


# Post-merge review of #472's final head: each failed on main before its fix.


def test_explorer_failures_unrelated_to_overrides_keep_collection_navigation(
    scenario: Scenario,
) -> None:
    collection = scenario.collection
    stale = scenario.client.get(
        "/explore/prisma-flow",
        params={
            "collection_id": collection.collection_id,
            "collection_revision": collection.revision + 1,
            "overrides": '{"reports_not_retrieved": 0}',
        },
    )

    assert stale.status_code == 409
    assert 'id="back-to-collections"' in stale.text
    assert 'id="prisma-without-overrides"' not in stale.text
    inconsistent = scenario.client.get(
        "/explore/prisma-flow",
        params={
            "collection_id": collection.collection_id,
            "collection_revision": collection.revision,
            "overrides": '{"reports_not_retrieved": 9}',
        },
    )
    assert inconsistent.status_code == 422
    assert 'id="prisma-without-overrides"' in inconsistent.text
    assert 'id="back-to-collections"' in inconsistent.text


def test_papers_screened_then_removed_are_reported_as_such(scenario: Scenario) -> None:
    scenario.decide("light", "exclude", WRONG_POPULATION)
    collection = scenario.collection
    scenario.collection = scenario.container.paper_collections.edit(
        collection.collection_id,
        changes=CollectionEdit(
            name=collection.name,
            expected_revision=collection.revision,
            remove_document_ids=(scenario.ids["light"],),
        ),
    )
    flow = scenario.flow()

    groups = {group.reason: group for group in flow.other_removed_reasons}
    screened = groups["imported, screened at an earlier revision, then removed from the collection"]
    assert screened.document_ids == (scenario.ids["light"],) and screened.count == 1
    assert groups["imported, then removed from the collection"].document_ids == (
        scenario.ids["exercise"],
    )
    assert any("1 imported record was screened at an earlier revision" in n for n in flow.notes)
    _invariants(flow)


@pytest.mark.parametrize(
    "update",
    [
        {"created_at": "2026-12-06T17:00:00"},
        {"papers": "padded-id"},
    ],
)
def test_saved_import_records_that_break_flow_models_fail_closed(
    scenario: Scenario, update: dict[str, object]
) -> None:
    if update.get("papers") == "padded-id":
        connection = sqlite3.connect(scenario.database)
        raw = connection.execute(
            "SELECT record FROM reference_imports ORDER BY collection_revision LIMIT 1"
        ).fetchone()[0]
        connection.close()
        papers = json.loads(raw)["papers"]
        papers[0]["document_id"] = " padded "
        update = {"papers": papers}
    _sqlite_record(scenario, update)
    response = scenario.get()

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "invalid_reference_import_record"


def test_non_text_import_records_are_rejected_before_bodies_are_fetched(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = sqlite3.connect(scenario.database)
    with connection:
        connection.execute(
            "INSERT INTO reference_imports "
            "(import_id, collection_id, collection_revision, created_at, record) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                "imp_" + "b" * 32,
                scenario.collection.collection_id,
                99,
                "2026-12-06T17:00:00+00:00",
                b"\x00" * 2048,
            ),
        )
    connection.close()
    monkeypatch.setattr(
        "storage.prisma_flow._IMPORTS_SELECT", "SELECT * FROM body_select_must_not_run"
    )
    response = scenario.get()

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "invalid_reference_import_record"


def test_import_records_with_an_embedded_nul_fail_closed(scenario: Scenario) -> None:
    connection = sqlite3.connect(scenario.database)
    with connection:
        import_id, raw = connection.execute(
            "SELECT import_id, record FROM reference_imports ORDER BY collection_revision LIMIT 1"
        ).fetchone()
        connection.execute(
            "UPDATE reference_imports SET record = ? WHERE import_id = ?",
            (raw + "\x00" + "x" * 4096, import_id),
        )
    connection.close()
    response = scenario.get()

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "invalid_reference_import_record"


def test_wide_characters_wrap_within_their_boxes(scenario: Scenario) -> None:
    _screen_single(scenario)
    key = scenario.flow().sources[0].key
    flow = scenario.flow(
        PrismaOverrides.model_validate({"sources": {key: {"label": "\u7814" * 50}}})
    )
    root = _parse_svg(render_svg(flow))

    widest = max(
        int(text.attrib["font-size"]) * (text.text or "").count("\u7814")
        for text in root.iter("{http://www.w3.org/2000/svg}text")
    )
    # The main column's boxes are 400 px wide with 10 px padding on each side.
    assert 0 < widest <= 380
    assert "\u7814" * 50 in _svg_text(render_svg(flow)).replace(" ", "")


def test_csv_labels_are_safe_inside_prisma2020_quoted_labels(scenario: Scenario) -> None:
    _screen_single(scenario, direct="exclude")
    first, second = (source.key for source in scenario.flow().sources[:2])
    overrides = {
        "sources": {
            first: {"label": '=HYPERLINK("https://example.invalid")'},
            second: {"label": "Smith's \\ library"},
        },
        "reports_excluded": [{"reason": "Not author's population", "count": 1}],
    }
    rows = {
        row["data"]: row
        for row in csv.DictReader(
            io.StringIO(render_csv(scenario.flow(PrismaOverrides.model_validate(overrides))))
        )
    }

    for name in ("database_specific_results", "dbr_excluded"):
        assert not set("'\"\\") & set(rows[name]["n"]), rows[name]["n"]
    assert rows["database_specific_results"]["n"].startswith("\uff1dHYPERLINK(\u201dhttps")
    assert "Smith\u2019s / library \u2021, 3" in rows["database_specific_results"]["n"]
    assert rows["dbr_excluded"]["n"] == "Not author\u2019s population \u2021, 1"

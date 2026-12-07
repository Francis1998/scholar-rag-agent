"""Structured data extraction: forms, quote verification, suggestions, consensus, exports."""

import csv
import io
import json
import socket
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import quote as url_quote

import httpx
import pytest
from fastapi.testclient import TestClient
from scripts.demo_evidence_export import offline_settings

from agent.evidence import text_digest
from api.application import create_app
from api.dependencies import AppContainer
from llm.base import BaseLLMAdapter
from llm.router import ModelRouter, RoutingLLMAdapter
from llm.schemas import LLMRequest, LLMResponse
from retrieval.models import Document
from storage.document_store import SQLiteDocumentStore
from storage.paper_collections import PaperCollection
from storage.paper_screening import ScreeningSubmission

TEXT = (
    "Adults with type 2 diabetes (n = 120) were randomised.\r\n"
    "Metformin 500 mg twice daily was compared with placebo; Caf\u00e9 e\u0301 \U0001f52c "
    "HbA1c fell by 0.8% (95% CI 0.5 to 1.1). Blinded outcome assessors used placebo."
)
IDS = ("doi:10.5555/extract-1", "paper/../two?x#1", "paper-three")
TEXTS = (
    TEXT,
    '=HYPERLINK("http://evil.invalid") Children (n = 40) received zinc or placebo.',
    "An excluded cohort study of 900 workers.",
)


def denied(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("Data extraction must not use the network.")


def span(text: str, fragment: str, occurrence: int = 0) -> dict[str, Any]:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(fragment, start + 1)
    return {"start": start, "end": start + len(fragment), "quote": fragment}


def reported(value: object, *quotes: dict[str, Any]) -> dict[str, Any]:
    return {"status": "reported", "value": value, "quotes": list(quotes)}


FORM: dict[str, Any] = {
    "name": "PICO v1",
    "changed_by": "lead",
    "fields": [
        {"key": "population", "label": "Population", "type": "text", "required": True},
        {"key": "intervention", "label": "Intervention", "type": "text", "required": True},
        {"key": "comparator", "label": "Comparator", "type": "text"},
        {
            "key": "sample_size",
            "label": "Randomised participants",
            "type": "integer",
            "required": True,
            "unit": "participants",
            "instructions": "Total randomised, not analysed.",
        },
        {
            "key": "design",
            "label": "Study design",
            "type": "enum",
            "options": ["rct", "cohort", "case_control"],
        },
        {"key": "blinded", "label": "Blinded assessors", "type": "boolean"},
        {"key": "effect", "label": "HbA1c change", "type": "number", "unit": "%"},
        {"key": "published", "label": "Publication date", "type": "date"},
    ],
}


class ScriptedExtractor(BaseLLMAdapter):
    """An offline provider routed through ModelRouter; it never touches the network."""

    provider_name = "fake"

    def __init__(self, answer: str | Exception) -> None:
        self.answer = answer
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return LLMResponse(text=self.answer, raw_provider="fake", model_name="scripted-extractor")


@dataclass
class Team:
    client: TestClient
    container: AppContainer
    collection: PaperCollection
    path: Path

    @property
    def base(self) -> str:
        return f"/collections/{self.collection.collection_id}/extraction"

    def url(self, kind: str, index: int) -> str:
        return f"{self.base}/{kind}/{url_quote(IDS[index], safe='')}"

    def form(self, expected: int = 0, **changes: object) -> httpx.Response:
        return self.client.put(
            f"{self.base}/form", json={**FORM, "expected_version": expected, **changes}
        )

    def record(
        self,
        extractor: str,
        values: dict[str, Any],
        *,
        index: int = 0,
        status: str = "draft",
        expected: int = 0,
        version: int = 1,
        digest: str | None = None,
    ) -> httpx.Response:
        return self.client.put(
            self.url("records", index),
            json={
                "extractor": extractor,
                "form_version": version,
                "expected_revision": expected,
                "source_text_sha256": digest or text_digest(TEXTS[index]),
                "status": status,
                "values": values,
            },
        )

    def use(self, answer: str | Exception) -> ScriptedExtractor:
        adapter = ScriptedExtractor(answer)
        self.container.llm = RoutingLLMAdapter(
            ModelRouter(adapters={"fake": adapter}, default_provider="fake")
        )
        return adapter


def ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    result: dict[str, Any] = response.json()
    return result


def failed(response: httpx.Response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code
    assert response.headers["cache-control"] == "no-store"
    assert "PRIVATE" not in response.text


@pytest.fixture
def team(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Team]:
    for target, method in (
        (httpx.HTTPTransport, "handle_request"),
        (httpx.AsyncHTTPTransport, "handle_async_request"),
        (socket, "create_connection"),
        (socket.socket, "connect"),
    ):
        monkeypatch.setattr(target, method, denied)
    path = tmp_path / "extraction.sqlite3"
    app = create_app(offline_settings(path))
    SQLiteDocumentStore(path).add_documents(
        [
            Document(
                document_id=identifier,
                title=f"=SUM(A1) synthetic trial {index}" if index == 1 else f"Trial {index}",
                text=TEXTS[index],
                source="synthetic:extraction",
            )
            for index, identifier in enumerate(IDS)
        ],
        [],
    )
    container: AppContainer = app.state.container
    collection = container.paper_collections.create(name="Diabetes review", document_ids=IDS)
    for identifier, decision in zip(IDS, ("include", "include", "exclude"), strict=True):
        container.paper_screening.submit(
            collection.collection_id,
            identifier,
            ScreeningSubmission(
                collection_revision=1,
                expected_decision_revision=0,
                decision=decision,
                reason="PRIVATE screening reason",
            ),
        )
    with TestClient(app) as client:
        yield Team(client, container, collection, path)


POPULATION = reported("Adults with type 2 diabetes", span(TEXT, "Adults with type 2 diabetes"))
INTERVENTION = reported("Metformin 500 mg twice daily", span(TEXT, "Metformin 500 mg twice daily"))
SAMPLE = reported(120, span(TEXT, "n = 120"))


def complete_values(sample: dict[str, Any] = SAMPLE) -> dict[str, Any]:
    return {"population": POPULATION, "intervention": INTERVENTION, "sample_size": sample}


def test_form_versions_append_and_records_keep_their_version(team: Team) -> None:
    first = ok(team.form())
    assert (first["version"], first["created_by"]) == (1, "lead")
    failed(team.form(), 409, "extraction_form_version_conflict")
    failed(team.form(expected=1), 409, "extraction_form_unchanged")
    saved = ok(team.record("alice", complete_values(), status="complete"))["record"]
    assert (saved["form_version"], saved["revision"]) == (1, 1)
    fields = [*FORM["fields"], {"key": "funding", "label": "Funding source", "type": "text"}]
    second = ok(team.form(expected=1, name="PICO v2", fields=fields))
    assert second["version"] == 2 and second["fields"][-1]["key"] == "funding"
    assert ok(team.client.get(f"{team.base}/form"))["version"] == 2
    assert ok(team.client.get(f"{team.base}/form", params={"version": 1}))["name"] == "PICO v1"
    failed(
        team.client.get(f"{team.base}/form", params={"version": 3}),
        404,
        "extraction_form_not_found",
    )
    kept = ok(team.client.get(team.url("records", 0), params={"extractor": "alice"}))["record"]
    assert kept["form_version"] == 1
    stale = team.record("alice", complete_values(), status="complete", expected=1)
    failed(stale, 409, "extraction_form_version_stale")
    moved = ok(team.record("alice", complete_values(), expected=1, version=2))["record"]
    assert (moved["form_version"], moved["revision"]) == (2, 2)


@pytest.mark.parametrize(
    "field",
    [
        {"key": "design", "label": "Design", "type": "enum"},
        {"key": "design", "label": "Design", "type": "enum", "options": ["rct", "rct"]},
        {"key": "design", "label": "Design", "type": "text", "options": ["a", "b"]},
        {"key": "age", "label": "Age", "type": "text", "unit": "years"},
        {"key": "Bad-Key", "label": "Bad", "type": "text"},
        {"key": "a__b", "label": "Double underscore", "type": "text"},
        {"key": "trailing_", "label": "Trailing", "type": "text"},
        {"key": "x" * 41, "label": "Long", "type": "text"},
        {"key": "label", "label": "Line\nbreak", "type": "text"},
        {"key": "label", "label": " padded", "type": "text"},
        {"key": "label", "label": "x" * 121, "type": "text"},
        {"key": "kind", "label": "Kind", "type": "url"},
        {"key": "notes", "label": "Notes", "type": "text", "required": "yes"},
        {"key": "notes", "label": "Notes", "type": "text", "instructions": "x" * 1001},
        {"key": "notes", "label": "Notes", "type": "text", "extra": True},
    ],
)
def test_invalid_form_fields_are_rejected_without_echo(team: Team, field: dict[str, Any]) -> None:
    failed(team.form(fields=[field]), 422, "invalid_extraction_request")
    failed(team.client.get(f"{team.base}/form"), 404, "extraction_form_not_found")


def test_form_bounds_unique_keys_and_named_editor(team: Team) -> None:
    duplicate = [FORM["fields"][0], FORM["fields"][0]]
    failed(team.form(fields=duplicate), 422, "invalid_extraction_request")
    many = [{"key": f"f{index}", "label": f"F{index}", "type": "text"} for index in range(41)]
    failed(team.form(fields=many), 422, "invalid_extraction_request")
    failed(team.form(fields=[]), 422, "invalid_extraction_request")
    failed(team.form(changed_by="default"), 422, "invalid_extraction_request")
    assert ok(team.form(fields=many[:40]))["version"] == 1


def test_quotes_count_unicode_code_points_without_normalization(team: Team) -> None:
    ok(team.form())
    emoji = span(TEXT, "\U0001f52c")
    combining = span(TEXT, "\u0301")
    crlf = span(TEXT, "randomised.\r\nMetformin")
    values = {
        "population": reported("Adults", span(TEXT, "Adults"), crlf),
        "intervention": reported("Caf\u00e9 marker", emoji, combining),
        "comparator": reported("placebo", span(TEXT, "placebo", 1)),
    }
    saved = ok(team.record("alice", values))["record"]
    assert saved["values"]["intervention"]["quotes"][0]["end"] - emoji["start"] == 1
    assert saved["source_text_sha256"] == text_digest(TEXT)
    byte_offset = len(TEXT[: emoji["start"]].encode("utf-8"))
    wrong = [
        {"start": byte_offset, "end": byte_offset + 4, "quote": "\U0001f52c"},
        {**span(TEXT, "e\u0301"), "quote": "\u00e9"},
        {**span(TEXT, "Caf\u00e9"), "quote": "Cafe\u0301"},
        {**crlf, "quote": "randomised.\nMetformin"},
        {**span(TEXT, "placebo"), "start": span(TEXT, "placebo")["start"] + 1},
        {"start": len(TEXT) - 2, "end": len(TEXT) + 5, "quote": "o."},
        {**span(TEXT, "Adults"), "quote": "adults"},
    ]
    for quote in wrong:
        bad = {"population": reported("Adults", quote)}
        failed(team.record("alice", bad, expected=1), 422, "invalid_extraction_quote")
    assert (
        ok(team.client.get(team.url("records", 0), params={"extractor": "alice"}))["record"]
        == saved
    )


def test_pinned_digest_detects_changed_text_and_rechecks_quotes(team: Team) -> None:
    ok(team.form())
    failed(team.record("alice", {}, digest="0" * 64), 409, "extraction_source_changed")
    failed(team.record("alice", {}, digest="A" * 64), 422, "invalid_extraction_request")
    ok(team.record("alice", complete_values()))
    SQLiteDocumentStore(team.path).add_documents(
        [Document(document_id=IDS[0], title="Trial 0", text="Changed " + TEXT, source="s")], []
    )
    view = ok(team.client.get(team.url("records", 0), params={"extractor": "alice"}))
    assert view["source_current"] is False
    failed(team.record("alice", complete_values(), expected=1), 409, "extraction_source_changed")
    shifted = {"population": reported("Adults", span("Changed " + TEXT, "Adults"))}
    moved = ok(team.record("alice", shifted, expected=1, digest=text_digest("Changed " + TEXT)))
    assert moved["source_current"] is True
    assert moved["record"]["values"]["population"]["quotes"][0]["start"] == 8


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sample_size", 120.5),
        ("sample_size", True),
        ("sample_size", "120"),
        ("sample_size", 2**53 + 1),
        ("effect", "0.8"),
        ("effect", False),
        ("effect", float("nan")),
        ("effect", float("inf")),
        ("effect", 10**400),
        ("effect", -(10**301)),
        ("design", "RCT"),
        ("design", 1),
        ("blinded", "yes"),
        ("blinded", 1),
        ("published", "2021-02-30"),
        ("published", "21-02-03"),
        ("published", "0000"),
        ("published", 2021),
        ("population", "   "),
        ("population", "x" * 2001),
        ("population", 5),
    ],
)
def test_values_must_match_field_types(team: Team, key: str, value: object) -> None:
    ok(team.form())
    body = {
        "extractor": "alice",
        "form_version": 1,
        "expected_revision": 0,
        "source_text_sha256": text_digest(TEXT),
        "status": "draft",
        "values": {key: reported(value, span(TEXT, "Adults"))},
    }
    response = team.client.put(
        team.url("records", 0),
        content=json.dumps(body),
        headers={"content-type": "application/json"},
    )
    failed(response, 422, "invalid_extraction_value")
    assert key in response.json()["detail"]["message"]


def test_typed_values_not_reported_and_required_fields(team: Team) -> None:
    ok(team.form())
    values = {
        **complete_values(),
        "comparator": {"status": "not_reported"},
        "design": reported("rct", span(TEXT, "randomised")),
        "blinded": reported(True, span(TEXT, "Blinded outcome assessors")),
        "effect": reported(-0.8, span(TEXT, "HbA1c fell by 0.8%")),
        "published": reported("2021-03", span(TEXT, "Adults")),
    }
    saved = ok(team.record("alice", values, status="complete"))["record"]
    assert saved["status"] == "complete"
    assert saved["values"]["comparator"] == {
        "status": "not_reported",
        "value": None,
        "quotes": [],
        "origin": "human",
        "accepted_by": None,
    }
    assert saved["values"]["effect"]["value"] == -0.8
    for broken in (
        {"population": {"status": "reported", "value": "Adults", "quotes": []}},
        {"population": {"status": "reported", "quotes": [span(TEXT, "Adults")]}},
        {"population": {"status": "not_reported", "value": "Adults"}},
        {"population": {"status": "unknown"}},
        {"population": reported("A", span(TEXT, "A"), span(TEXT, "A"))},
        {"population": reported("A", *[span(TEXT, "a", index) for index in range(6)])},
        {"population": reported("A", {"start": 3, "end": 3, "quote": "x"})},
    ):
        failed(team.record("bob", broken), 422, "invalid_extraction_request")
    failed(
        team.record("bob", {"funding": reported("x", span(TEXT, "Adults"))}),
        422,
        "invalid_extraction_value",
    )
    missing = team.record("bob", {"population": POPULATION}, status="complete")
    failed(missing, 422, "extraction_required_missing")
    assert "intervention, sample_size" in missing.json()["detail"]["message"]


def answer(**values: object) -> str:
    return "Here are the values:\n```json\n" + json.dumps({"values": values}) + "\n```"


def suggest(team: Team, extractor: str = "alice", expected: int = 0) -> httpx.Response:
    return team.client.post(
        team.url("suggestions", 0),
        json={"extractor": extractor, "form_version": 1, "expected_revision": expected},
    )


def test_suggestions_keep_only_verified_quotes_and_report_hallucinations(team: Team) -> None:
    ok(team.form())
    adapter = team.use(
        answer(
            population=reported(
                "Adults with type 2 diabetes", span(TEXT, "Adults with type 2 diabetes")
            ),
            sample_size={"status": "reported", "value": 120, "quotes": [{"quote": "n = 120"}]},
            intervention=reported(
                "Metformin 1000 mg",
                {"quote": "Metformin 1000 mg once daily", "start": 56, "end": 84},
            ),
            comparator=reported("placebo", {"quote": "placebo"}),
            design=reported("rct", {"quote": "randomised", "start": 0, "end": 3}),
            effect=reported("big", span(TEXT, "HbA1c fell by 0.8%")),
            blinded={"status": "not_reported", "value": None},
            funding=reported("Industry", {"quote": "funded by"}),
        )
    )
    report = ok(suggest(team))
    record = report["record"]["record"]
    assert (record["status"], record["values"], record["revision"]) == ("draft", {}, 1)
    assert sorted(record["suggestions"]) == ["blinded", "design", "population", "sample_size"]
    assert record["suggestions"]["sample_size"]["quotes"] == [span(TEXT, "n = 120")]
    assert record["suggestions"]["design"]["quotes"] == [span(TEXT, "randomised")]
    assert record["suggestions"]["population"]["provider"] == "fake"
    assert record["suggestions"]["population"]["model_name"] == "scripted-extractor"
    assert {(item["field_key"], item["reason"]) for item in report["dropped"]} == {
        ("intervention", "quote_not_found"),
        ("intervention", "no_verified_quote"),
        ("comparator", "quote_ambiguous"),
        ("comparator", "no_verified_quote"),
        ("effect", "invalid_value"),
        ("funding", "unknown_field"),
    }
    fabricated = next(item for item in report["dropped"] if item["reason"] == "quote_not_found")
    assert fabricated["quote"] == "Metformin 1000 mg once daily"
    assert report["suggested_fields"] == ["blinded", "design", "population", "sample_size"]
    assert (report["context_characters"], report["context_truncated"]) == (len(TEXT), False)
    request = adapter.requests[0]
    assert request.context == TEXT and request.task_type == "reasoning"
    assert '"sample_size" (integer; unit: participants)' in request.prompt
    blocked = team.record("alice", complete_values(), status="complete", expected=1)
    failed(blocked, 409, "extraction_suggestions_pending")


def test_humans_accept_reject_or_edit_each_suggestion(team: Team) -> None:
    ok(team.form())
    team.use(
        answer(
            population=reported(
                "Adults with type 2 diabetes", span(TEXT, "Adults with type 2 diabetes")
            ),
            sample_size=reported(120, span(TEXT, "n = 120")),
            design=reported("cohort", span(TEXT, "randomised")),
            effect=reported(-0.8, span(TEXT, "HbA1c fell by 0.8%")),
        )
    )
    ok(suggest(team))
    review = f"{team.base}/suggestion-reviews/{url_quote(IDS[0], safe='')}"
    body = {"extractor": "alice", "expected_revision": 1, "accept": ["population", "sample_size"]}
    failed(
        team.client.post(review, json={**body, "reject": ["population"]}),
        422,
        "invalid_extraction_request",
    )
    failed(
        team.client.post(review, json={**body, "accept": ["comparator"]}),
        422,
        "extraction_suggestion_not_pending",
    )
    failed(
        team.client.post(review, json={**body, "expected_revision": 2}),
        409,
        "extraction_revision_conflict",
    )
    record = ok(team.client.post(review, json={**body, "reject": ["design"]}))["record"]
    assert record["revision"] == 2
    assert record["values"]["population"]["origin"] == "llm_suggestion"
    assert record["values"]["population"]["accepted_by"] == "alice"
    assert sorted(record["suggestions"]) == ["effect"]
    edited = {
        "population": record["values"]["population"],
        "sample_size": record["values"]["sample_size"],
        "intervention": INTERVENTION,
        "effect": reported(-0.8, span(TEXT, "HbA1c fell by 0.8%")),
    }
    for value in edited.values():
        value.pop("origin", None)
        value.pop("accepted_by", None)
    final = ok(team.record("alice", edited, status="complete", expected=2))["record"]
    assert (final["status"], final["suggestions"]) == ("complete", {})
    assert final["values"]["population"]["origin"] == "llm_suggestion"
    assert final["values"]["effect"]["origin"] == "human"
    assert final["values"]["intervention"]["origin"] == "human"
    failed(suggest(team, expected=3), 409, "extraction_record_complete")


@pytest.mark.parametrize(
    ("answer_text", "status", "code"),
    [
        (
            "The retrieved literature indicates: nothing",
            502,
            "extraction_suggestion_invalid_output",
        ),
        ('{"values": [1, 2]}', 502, "extraction_suggestion_invalid_output"),
        ('{"values": {"effect": NaN}}', 502, "extraction_suggestion_invalid_output"),
        (RuntimeError("provider down"), 502, "extraction_suggestion_provider_error"),
    ],
)
def test_unusable_model_output_stores_nothing(
    team: Team, answer_text: str | Exception, status: int, code: str
) -> None:
    ok(team.form())
    team.use(answer_text)
    failed(suggest(team), status, code)
    failed(
        team.client.get(team.url("records", 0), params={"extractor": "alice"}),
        404,
        "extraction_record_not_found",
    )


def test_default_offline_fake_adapter_cannot_suggest(team: Team) -> None:
    ok(team.form())
    failed(suggest(team), 502, "extraction_suggestion_invalid_output")
    assert ok(team.client.get(f"{team.base}/events"))["events"][0]["event_type"] == (
        "form_version_created"
    )


def consensus(team: Team, choices: dict[str, Any], **changes: object) -> httpx.Response:
    body: dict[str, Any] = {
        "resolver": "lead",
        "expected_revision": 0,
        "basis": [{"extractor": "alice", "revision": 1}, {"extractor": "bob", "revision": 1}],
        "choices": choices,
        "rationale": "Checked the methods section together.",
        **changes,
    }
    return team.client.put(team.url("consensus", 0), json=body)


def test_double_extraction_stays_blind_then_compares_and_resolves(team: Team) -> None:
    ok(team.form())
    comparison = team.url("comparisons", 0)
    failed(team.client.get(comparison), 409, "extraction_comparison_hidden")
    ok(team.record("alice", complete_values(), status="complete"))
    bob = complete_values(reported(118, span(TEXT, "n = 120")))
    ok(team.record("bob", bob))
    failed(team.client.get(comparison), 409, "extraction_comparison_hidden")
    overview = ok(team.client.get(f"{team.base}/overview", params={"collection_revision": 1}))
    first = overview["papers"][0]
    assert (first["extraction_status"], first["included"]) == ("draft", True)
    assert [item["status"] for item in first["extractors"]] == ["complete", "draft"]
    assert '"values"' not in json.dumps(overview) and "Adults" not in json.dumps(overview)
    failed(
        consensus(team, {"sample_size": {"adopt": "alice"}}), 409, "extraction_comparison_hidden"
    )
    ok(team.record("bob", bob, status="complete", expected=1))
    result = ok(team.client.get(comparison))
    assert (result["agreements"], result["disagreements"]) == (7, 1)
    assert result["basis"] == [
        {"extractor": "alice", "revision": 1},
        {"extractor": "bob", "revision": 2},
    ]
    disagreement = next(item for item in result["fields"] if item["agreement"] == "disagree")
    assert disagreement["field_key"] == "sample_size"
    assert disagreement["values"]["alice"]["value"] == 120
    assert disagreement["values"]["bob"]["value"] == 118
    assert result["consensus_status"] == "none"
    basis = result["basis"]
    failed(consensus(team, {"sample_size": {"adopt": "alice"}}), 409, "extraction_basis_changed")
    failed(
        consensus(team, {"population": {"adopt": "alice"}}, basis=basis),
        422,
        "invalid_extraction_consensus",
    )
    failed(
        consensus(team, {"sample_size": {"adopt": "carol"}}, basis=basis),
        422,
        "invalid_extraction_consensus",
    )
    failed(
        consensus(
            team,
            {"sample_size": {"value": reported(120, {"start": 0, "end": 3, "quote": "n ="})}},
            basis=basis,
        ),
        422,
        "invalid_extraction_quote",
    )
    resolved = ok(consensus(team, {"sample_size": {"adopt": "alice"}}, basis=basis))
    assert (resolved["revision"], resolved["resolver"]) == (1, "lead")
    assert resolved["values"]["sample_size"]["value"] == 120
    assert resolved["resolved_fields"] == ["sample_size"]
    failed(
        consensus(team, {"sample_size": {"adopt": "bob"}}, basis=basis),
        409,
        "extraction_consensus_revision_conflict",
    )
    again = ok(team.client.get(comparison))
    assert (again["consensus_status"], again["consensus"]["revision"]) == ("current", 1)
    table = ok(team.client.get(f"{team.base}/evidence-table", params={"collection_revision": 1}))
    row = table["rows"][0]
    assert (row["extraction_status"], row["value_source"], row["consensus_by"]) == (
        "resolved",
        "consensus",
        "lead",
    )
    assert row["values"]["sample_size"]["value"] == 120
    ok(team.record("bob", bob, expected=2))
    outdated = ok(team.client.get(f"{team.base}/overview", params={"collection_revision": 1}))
    assert outdated["papers"][0]["consensus_status"] == "outdated"
    assert outdated["papers"][0]["extraction_status"] == "draft"


def test_agreement_needs_no_consensus_and_versions_must_match(team: Team) -> None:
    ok(team.form())
    ok(team.record("alice", complete_values(), status="complete"))
    same = complete_values(reported(120.0, span(TEXT, "(n = 120)")))
    same["sample_size"]["value"] = 120
    ok(team.record("bob", same, status="complete"))
    result = ok(team.client.get(team.url("comparisons", 0)))
    assert (result["agreements"], result["disagreements"]) == (8, 0)
    failed(consensus(team, {"sample_size": {"adopt": "alice"}}), 409, "extraction_no_disagreement")
    fields = [*FORM["fields"], {"key": "funding", "label": "Funding", "type": "text"}]
    ok(team.form(expected=1, fields=fields))
    ok(team.record("carol", complete_values(), status="complete", version=2))
    failed(team.client.get(team.url("comparisons", 0)), 409, "extraction_form_versions_differ")


def csv_rows(response: httpx.Response) -> list[dict[str, str]]:
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    return list(csv.DictReader(io.StringIO(response.content.decode("utf-8"), newline="")))


def test_evidence_table_csv_is_injection_safe_and_scoped(team: Team) -> None:
    ok(team.form())
    injected = '=HYPERLINK("http://evil.invalid")'
    values = {
        "population": reported("@SUM(1+1) children", span(TEXTS[1], "Children (n = 40)")),
        "intervention": reported(injected, span(TEXTS[1], injected)),
        "sample_size": reported(40, span(TEXTS[1], "n = 40")),
    }
    ok(team.record("alice", values, index=1, status="complete"))
    ok(team.record("alice", complete_values(), status="complete"))
    url = f"{team.base}/evidence-table"
    response = team.client.get(url, params={"collection_revision": 1, "format": "csv"})
    assert response.status_code == 200
    assert response.headers["content-disposition"].endswith('-r1-f1.csv"')
    rows = csv_rows(response)
    assert [row["document_id"] for row in rows] == [f"'{IDS[0]}", f"'{IDS[1]}"]
    second = rows[1]
    assert second["title"] == "'=SUM(A1) synthetic trial 1"
    assert second["value__intervention"] == "'" + injected
    assert second["value__population"] == "'@SUM(1+1) children"
    assert second["quotes__intervention"].startswith("'[0:")
    assert second["value__sample_size"] == "40"
    assert second["status__comparator"] == "'missing"
    assert second["value_source"] == "'single_extraction"
    assert rows[0]["csv_text_encoding"] == "'apostrophe-prefix-v1"
    for line in response.content.decode("utf-8").splitlines()[1:]:
        assert all(not cell.startswith(("=", "+", "-", "@")) for cell in line.split('","'))
    everything = csv_rows(
        team.client.get(url, params={"collection_revision": 1, "format": "csv", "scope": "all"})
    )
    assert [row["included"] for row in everything] == ["true", "true", "false"]
    assert everything[2]["extraction_status"] == "'not_started"
    table = ok(team.client.get(url, params={"collection_revision": 1, "scope": "all"}))
    assert table["form"]["version"] == 1 and table["scope"] == "all"
    assert [row["screening_status"] for row in table["rows"]] == ["single_review"] * 3
    failed(
        team.client.get(url, params={"collection_revision": 2}), 409, "collection_revision_conflict"
    )


def test_blind_team_screening_hides_inclusion_from_exports(team: Team) -> None:
    ok(team.form())
    collection = team.collection.collection_id
    decision = team.client.put(
        f"/collections/{collection}/reviewer-screening/{url_quote(IDS[0], safe='')}",
        json={
            "reviewer": "r1",
            "collection_revision": 1,
            "expected_decision_revision": 0,
            "decision": "include",
            "reason": "PRIVATE reviewer reason",
        },
    )
    assert decision.status_code == 200, decision.text
    url = f"{team.base}/evidence-table"
    failed(team.client.get(url, params={"collection_revision": 1}), 409, "screening_blind_mode_on")
    overview = ok(team.client.get(f"{team.base}/overview", params={"collection_revision": 1}))
    assert overview["inclusion_visible"] is False
    assert {paper["included"] for paper in overview["papers"]} == {None}


def test_api_errors_events_and_python_entry_points(team: Team) -> None:
    failed(team.record("alice", {}), 404, "extraction_form_not_found")
    ok(team.form())
    failed(
        team.client.get(f"{team.base}/form", params={"version": "1", "x": "1"}),
        422,
        "invalid_extraction_request",
    )
    failed(
        team.client.get(f"{team.base}/form", params={"version": "01x"}),
        422,
        "invalid_extraction_request",
    )
    failed(team.client.delete(f"{team.base}/form"), 405, "extraction_method_not_allowed")
    failed(
        team.client.put(f"{team.base}/records/not-a-member", json={}),
        422,
        "invalid_extraction_request",
    )
    outsider = team.client.put(
        f"{team.base}/records/not-a-member",
        json={
            "extractor": "alice",
            "form_version": 1,
            "expected_revision": 0,
            "source_text_sha256": text_digest(TEXT),
            "status": "draft",
            "values": {},
        },
    )
    failed(outsider, 422, "extraction_document_not_member")
    failed(team.record("default", {}), 422, "invalid_extraction_request")
    failed(team.record("alice", {"population": "PRIVATE raw"}), 422, "invalid_extraction_request")
    missing = "/collections/col_" + "0" * 32 + "/extraction/form"
    failed(team.client.get(missing), 404, "collection_not_found")
    ok(team.record("alice", complete_values()))
    failed(team.record("alice", complete_values()), 409, "extraction_revision_conflict")
    for extractor in ("b1", "b2", "b3", "b4", "b5", "b6", "b7"):
        ok(team.record(extractor, {}))
    failed(team.record("b8", {}), 409, "extraction_extractor_limit")
    source = ok(team.client.get(team.url("sources", 0)))
    assert (source["text"], source["characters"]) == (TEXT, len(TEXT))
    assert source["text_sha256"] == text_digest(TEXT)
    events = ok(team.client.get(f"{team.base}/events", params={"limit": 2}))
    assert [event["event_type"] for event in events["events"]] == ["record_created"] * 2
    older = ok(
        team.client.get(
            f"{team.base}/events", params={"limit": 200, "cursor": events["next_cursor"]}
        )
    )
    assert older["events"][-1]["event_type"] == "form_version_created"
    assert older["events"][-1]["detail"]["fields"][0] == "population"
    assert "Adults" not in json.dumps(older)
    store = team.container.data_extraction
    view = store.record(team.collection.collection_id, IDS[0], extractor="alice")
    assert view.record.values["population"].quotes[0].quote == "Adults with type 2 diabetes"
    download = store.export_evidence_table(
        team.collection.collection_id, collection_revision=1, format="json", scope="all"
    )
    via_api = team.client.get(
        f"{team.base}/evidence-table", params={"collection_revision": 1, "scope": "all"}
    )
    assert download.content == via_api.content

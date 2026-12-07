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

    @property
    def base(self) -> str:
        return f"/collections/{self.collection.collection_id}/extraction"

    def url(self, kind: str, index: int) -> str:
        return f"{self.base}/{kind}/{url_quote(IDS[index], safe='')}"

    def form(self, expected: int = 0, **changes: Any) -> httpx.Response:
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
        yield Team(client, container, collection)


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

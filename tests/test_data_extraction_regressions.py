"""Regressions for review findings on data extraction (each failed before its fix)."""

import json
import sqlite3
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any
from urllib.parse import quote as url_quote

import httpx
import pytest

from agent.evidence import text_digest
from llm.schemas import LLMRequest, LLMResponse
from retrieval.models import Document
from storage.document_store import SQLiteDocumentStore
from tests.test_data_extraction import (
    FORM,
    IDS,
    INTERVENTION,
    POPULATION,
    TEXT,
    TEXTS,
    Team,
    answer,
    complete_values,
    consensus,
    failed,
    ok,
    reported,
    span,
    suggest,
    team,
)

__all__ = ["team"]
FIELDS_V2 = [*FORM["fields"], {"key": "funding", "label": "Funding", "type": "text"}]
TEXTS_1 = TEXTS[1]
SAMPLE_120 = reported(120, span(TEXT, "n = 120"))


def replace_text(team: Team, text: str, index: int = 0) -> None:
    SQLiteDocumentStore(team.path).add_documents(
        [Document(document_id=IDS[index], title=f"Trial {index}", text=text, source="s")], []
    )


def tamper(team: Team, table: str, change: Callable[[dict[str, Any]], None]) -> None:
    with sqlite3.connect(team.path) as connection:
        for rowid, record in connection.execute(f"SELECT rowid, record FROM {table}").fetchall():  # noqa: S608
            data = json.loads(record)
            change(data)
            connection.execute(
                f"UPDATE {table} SET record = ? WHERE rowid = ?",  # noqa: S608
                (json.dumps(data), rowid),
            )


def shift_sample_quote(data: dict[str, Any]) -> None:
    quote = data["values"]["sample_size"]["quotes"][0]
    quote["start"] += 1
    quote["end"] += 1


def disagreeing_records(team: Team) -> list[dict[str, Any]]:
    ok(team.record("alice", complete_values(), status="complete"))
    ok(team.record("bob", complete_values(reported(118, span(TEXT, "n = 120"))), status="complete"))
    return list(ok(team.client.get(team.url("comparisons", 0)))["basis"])


def test_large_numbers_that_differ_are_a_disagreement(team: Team) -> None:
    ok(team.form())
    big = 9007199254740992
    ok(
        team.record(
            "alice",
            {**complete_values(), "effect": reported(big, span(TEXT, "0.8%"))},
            status="complete",
        )
    )
    ok(
        team.record(
            "bob",
            {**complete_values(), "effect": reported(big + 1, span(TEXT, "0.8%"))},
            status="complete",
        )
    )
    result = ok(team.client.get(team.url("comparisons", 0)))
    assert result["disagreements"] == 1
    assert [item["field_key"] for item in result["fields"] if item["agreement"] == "disagree"] == [
        "effect"
    ]


def test_papers_with_empty_stored_text_can_be_read_and_answered(team: Team) -> None:
    ok(team.form())
    replace_text(team, "")
    source = ok(team.client.get(team.url("sources", 0)))
    assert (source["text"], source["characters"]) == ("", 0)
    values = {
        key: {"status": "not_reported"} for key in ("population", "intervention", "sample_size")
    }
    saved = ok(team.record("alice", values, status="complete", digest=text_digest("")))
    assert saved["record"]["status"] == "complete"


def test_records_pinned_to_different_texts_are_never_agreed(team: Team) -> None:
    ok(team.form())
    ok(team.record("alice", complete_values(), status="complete"))
    replace_text(team, TEXT + " ")
    ok(team.record("bob", complete_values(), status="complete", digest=text_digest(TEXT + " ")))
    failed(team.client.get(team.url("comparisons", 0)), 409, "extraction_sources_differ")
    overview = ok(team.client.get(f"{team.base}/overview", params={"collection_revision": 1}))
    assert overview["papers"][0]["extraction_status"] == "source_mismatch"
    row = ok(team.client.get(f"{team.base}/evidence-table", params={"collection_revision": 1}))[
        "rows"
    ][0]
    assert (row["extraction_status"], row["values"]) == ("source_mismatch", {})


def test_drop_report_is_utf8_safe_for_lone_surrogates(team: Team) -> None:
    ok(team.form())
    raw = (
        '{"values": {"bad\\ud800key": {"status": "not_reported"}, "population": '
        '{"status": "reported", "value": "x", "quotes": [{"quote": "fake\\udfff quote"}]}}}'
    )
    team.use(raw)
    response = suggest(team)
    assert response.status_code == 200, response.text
    dropped = response.json()["dropped"]
    assert {item["reason"] for item in dropped} == {
        "unknown_field",
        "quote_not_found",
        "no_verified_quote",
    }
    for item in dropped:
        for text in (item["field_key"], item["quote"] or ""):
            text.encode("utf-8")


def test_oversized_quote_lists_are_rejected_before_searching(team: Team) -> None:
    ok(team.form())
    quotes = [{"quote": "Adults"}] + [{"quote": f"missing {index}"} for index in range(5)]
    team.use(answer(population={"status": "reported", "value": "Adults", "quotes": quotes}))
    report = ok(suggest(team))
    assert report["suggested_fields"] == []
    assert [(item["field_key"], item["reason"]) for item in report["dropped"]] == [
        ("population", "invalid_value")
    ]


def test_long_model_names_are_truncated_not_fatal(team: Team) -> None:
    ok(team.form())
    adapter = team.use(answer(population=POPULATION))
    original = adapter.generate

    async def long_name(request: LLMRequest) -> LLMResponse:
        response = await original(request)
        return response.model_copy(update={"model_name": "m" * 300})

    adapter.generate = long_name  # type: ignore[method-assign]
    report = ok(suggest(team))
    assert report["model_name"] == "m" * 128
    assert report["record"]["record"]["suggestions"]["population"]["model_name"] == "m" * 128


@pytest.mark.parametrize("path", ["form", "records/paper-three"])
def test_method_errors_list_every_supported_method(team: Team, path: str) -> None:
    response = team.client.delete(f"{team.base}/{path}")
    failed(response, 405, "extraction_method_not_allowed")
    assert response.headers["allow"] == "GET, PUT"


def test_write_routes_reject_read_selectors(team: Team) -> None:
    body = {**FORM, "expected_version": 0}
    failed(
        team.client.put(f"{team.base}/form", params={"version": "3"}, json=body),
        422,
        "invalid_extraction_request",
    )
    ok(team.form())
    response = team.client.put(
        team.url("records", 0),
        params={"extractor": "bob"},
        json={
            "extractor": "alice",
            "form_version": 1,
            "expected_revision": 0,
            "source_text_sha256": text_digest(TEXT),
            "status": "draft",
            "values": {},
        },
    )
    failed(response, 422, "invalid_extraction_request")


def test_member_ids_with_nul_work_through_api_and_explorer(team: Team) -> None:
    identifier = "nul\x00id"
    SQLiteDocumentStore(team.path).add_documents(
        [Document(document_id=identifier, title="NUL paper", text=TEXT, source="s")], []
    )
    container = team.container
    collection = container.paper_collections.create(name="NUL review", document_ids=[identifier])
    base = f"/collections/{collection.collection_id}/extraction"
    form = team.client.put(f"{base}/form", json={**FORM, "expected_version": 0})
    assert form.status_code == 200, form.text
    path = f"{base}/sources/{url_quote(identifier, safe='')}"
    assert ok(team.client.get(path))["document_id"] == identifier
    saved = team.client.put(
        f"{base}/records/{url_quote(identifier, safe='')}",
        json={
            "extractor": "alice",
            "form_version": 1,
            "expected_revision": 0,
            "source_text_sha256": text_digest(TEXT),
            "status": "draft",
            "values": {"population": POPULATION},
        },
    )
    assert saved.status_code == 200, saved.text
    page = team.client.get(
        "/explore/collections/extraction",
        params={"collection_id": collection.collection_id, "collection_revision": 1},
    )
    assert page.status_code == 200, page.text
    assert "nul\\u0000id" in page.text


def test_paper_page_warns_when_the_source_text_changed(team: Team) -> None:
    ok(team.form())
    basis = disagreeing_records(team)
    ok(consensus(team, {"sample_size": {"adopt": "alice"}}, basis=basis))
    replace_text(team, "Changed " + TEXT)
    page = team.client.get(
        "/explore/collections/extraction/paper",
        params={
            "collection_id": team.collection.collection_id,
            "collection_revision": 1,
            "document_id": IDS[0],
        },
    )
    assert page.status_code == 200, page.text
    assert 'id="source-changed"' in page.text


def test_paper_page_reads_one_revision_checked_snapshot(
    team: Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok(team.form())
    disagreeing_records(team)
    collections = team.container.data_extraction.collections
    calls: list[object] = []
    original = collections.resolved_collection

    def counted(
        *args: object, **kwargs: object
    ) -> AbstractContextManager[tuple[sqlite3.Connection, object]]:
        calls.append(kwargs.get("expected_revision"))
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(collections, "resolved_collection", counted)
    page = team.client.get(
        "/explore/collections/extraction/paper",
        params={
            "collection_id": team.collection.collection_id,
            "collection_revision": 1,
            "document_id": IDS[0],
            "extractor": "alice",
        },
    )
    assert page.status_code == 200, page.text
    assert calls == [1]


def test_evidence_rows_name_the_pinned_source_digest(team: Team) -> None:
    ok(team.form())
    ok(team.record("alice", complete_values(), status="complete"))
    url = f"{team.base}/evidence-table"
    row = ok(team.client.get(url, params={"collection_revision": 1}))["rows"][0]
    assert row["source_text_sha256"] == text_digest(TEXT)
    response = team.client.get(url, params={"collection_revision": 1, "format": "csv"})
    header = response.content.decode("utf-8").splitlines()[0]
    assert '"source_text_sha256"' in header
    assert f'"\'{text_digest(TEXT)}"' in response.content.decode("utf-8")


def test_tampered_record_quotes_fail_closed_in_exports_and_consensus(team: Team) -> None:
    ok(team.form())
    basis = disagreeing_records(team)
    tamper(team, "data_extraction_records", shift_sample_quote)
    url = f"{team.base}/evidence-table"
    failed(
        team.client.get(url, params={"collection_revision": 1, "scope": "all"}),
        409,
        "invalid_extraction_record",
    )
    failed(
        consensus(team, {"sample_size": {"adopt": "alice"}}, basis=basis),
        409,
        "invalid_extraction_record",
    )


def test_tampered_consensus_quotes_fail_closed(team: Team) -> None:
    ok(team.form())
    basis = disagreeing_records(team)
    ok(consensus(team, {"sample_size": {"adopt": "alice"}}, basis=basis))
    tamper(team, "data_extraction_consensus", shift_sample_quote)
    failed(team.client.get(team.url("comparisons", 0)), 409, "invalid_extraction_record")
    url = f"{team.base}/evidence-table"
    failed(
        team.client.get(url, params={"collection_revision": 1}), 409, "invalid_extraction_record"
    )


def test_pending_suggestions_are_discarded_after_form_or_source_changes(team: Team) -> None:
    ok(team.form())
    team.use(answer(population=POPULATION, comparator={"status": "not_reported"}))
    ok(suggest(team))
    ok(team.form(expected=1, fields=FIELDS_V2))
    moved = ok(team.record("alice", {}, expected=1, version=2))["record"]
    assert moved["suggestions"] == {}
    ok(team.record("bob", {}, version=2))
    team.use(answer(comparator={"status": "not_reported"}))
    ok(
        team.client.post(
            team.url("suggestions", 0),
            json={"extractor": "bob", "form_version": 2, "expected_revision": 1},
        )
    )
    replace_text(team, "Changed " + TEXT)
    changed = ok(
        team.record("bob", {}, expected=2, version=2, digest=text_digest("Changed " + TEXT))
    )
    assert changed["record"]["suggestions"] == {}


def test_suggestions_require_a_record_on_the_current_form(team: Team) -> None:
    ok(team.form())
    ok(team.record("alice", {"population": POPULATION}))
    ok(team.form(expected=1, fields=FIELDS_V2))
    team.use(answer(intervention=INTERVENTION))
    response = team.client.post(
        team.url("suggestions", 0),
        json={"extractor": "alice", "form_version": 2, "expected_revision": 1},
    )
    failed(response, 409, "extraction_form_version_stale")


def test_reviewing_suggestions_requires_the_current_form(team: Team) -> None:
    ok(team.form())
    team.use(answer(population=POPULATION))
    ok(suggest(team))
    ok(team.form(expected=1, fields=FIELDS_V2))
    review = f"{team.base}/suggestion-reviews/{url_quote(IDS[0], safe='')}"
    response = team.client.post(
        review, json={"extractor": "alice", "expected_revision": 1, "accept": ["population"]}
    )
    failed(response, 409, "extraction_form_version_stale")


def test_consensus_requires_records_on_the_current_form(team: Team) -> None:
    ok(team.form())
    basis = disagreeing_records(team)
    ok(team.form(expected=1, fields=FIELDS_V2))
    response: httpx.Response = consensus(team, {"sample_size": {"adopt": "alice"}}, basis=basis)
    failed(response, 409, "extraction_form_version_stale")


# Review round 2.


def rewrite_value(key: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(data: dict[str, Any]) -> None:
        data["values"][key]["value"] = value

    return change


def test_saved_answers_are_checked_against_their_form_version(team: Team) -> None:
    ok(team.form())
    ok(team.record("alice", complete_values(), status="complete"))
    overview = f"{team.base}/overview"
    tamper(team, "data_extraction_records", rewrite_value("sample_size", "120"))
    failed(
        team.client.get(overview, params={"collection_revision": 1}),
        409,
        "invalid_extraction_record",
    )
    tamper(team, "data_extraction_records", rewrite_value("sample_size", 120))
    tamper(team, "data_extraction_records", lambda data: data["values"].pop("population"))
    failed(
        team.client.get(overview, params={"collection_revision": 1}),
        409,
        "invalid_extraction_record",
    )


def test_current_consensus_must_pin_the_records_digest(team: Team) -> None:
    ok(team.form())
    basis = disagreeing_records(team)
    ok(consensus(team, {"sample_size": {"adopt": "alice"}}, basis=basis))
    tamper(team, "data_extraction_consensus", lambda data: data.update(source_text_sha256="0" * 64))
    failed(team.client.get(team.url("comparisons", 0)), 409, "invalid_extraction_record")


def test_forms_requiring_two_extractors_withhold_single_extractions(team: Team) -> None:
    ok(team.form(required_extractors=2))
    ok(team.record("alice", complete_values(), status="complete"))
    url = f"{team.base}/evidence-table"
    row = ok(team.client.get(url, params={"collection_revision": 1}))["rows"][0]
    assert (row["extraction_status"], row["values"], row["value_source"]) == (
        "awaiting_extractors",
        {},
        None,
    )
    ok(team.record("bob", complete_values(), status="complete"))
    row = ok(team.client.get(url, params={"collection_revision": 1}))["rows"][0]
    assert (row["extraction_status"], row["value_source"]) == ("agreed", "agreement")


def test_suggestion_answer_maps_and_drop_reports_are_complete(team: Team) -> None:
    fields = [{"key": f"f{index}", "label": f"F{index}", "type": "text"} for index in range(40)]
    ok(team.form(fields=fields))
    many = {f"x{index}": {"status": "not_reported"} for index in range(41)}
    team.use(json.dumps({"values": many}))
    failed(suggest(team), 502, "extraction_suggestion_invalid_output")
    bad = [{"quote": f"absent {index}"} for index in range(5)]
    team.use(json.dumps({"values": {f"f{i}": reported("x", *bad) for i in range(40)}}))
    report = ok(suggest(team))
    assert len(report["dropped"]) == 240


def test_contradictory_not_reported_answers_are_dropped(team: Team) -> None:
    ok(team.form())
    team.use(answer(sample_size={"status": "not_reported", "value": 120}))
    report = ok(suggest(team))
    assert report["suggested_fields"] == []
    assert [(item["field_key"], item["reason"]) for item in report["dropped"]] == [
        ("sample_size", "invalid_value")
    ]


def test_absence_is_not_suggested_from_a_truncated_context(team: Team) -> None:
    ok(team.form())
    long_text = TEXT + " filler" * 10_000
    replace_text(team, long_text)
    team.use(answer(comparator={"status": "not_reported"}, population=POPULATION))
    report = ok(suggest(team))
    assert report["context_truncated"] is True
    assert report["suggested_fields"] == ["population"]
    assert [(item["field_key"], item["reason"]) for item in report["dropped"]] == [
        ("comparator", "context_truncated")
    ]


def test_loaded_records_have_an_aggregate_budget(
    team: Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok(team.form())
    ok(team.record("alice", complete_values()))
    ok(team.record("bob", complete_values()))
    monkeypatch.setattr("storage.data_extraction.MAX_LOADED_RECORD_CHARACTERS", 1500)
    failed(
        team.client.get(f"{team.base}/overview", params={"collection_revision": 1}),
        413,
        "extraction_records_too_large",
    )


def test_resaving_an_accepted_value_after_a_type_change_keeps_the_new_type(team: Team) -> None:
    numeric = [
        {**field, "type": "number"} if field["key"] == "sample_size" else field
        for field in FORM["fields"]
    ]
    ok(team.form(fields=numeric))
    team.use(answer(sample_size={**SAMPLE_120, "value": 120.0}))
    ok(suggest(team))
    review = f"{team.base}/suggestion-reviews/{url_quote(IDS[0], safe='')}"
    accept = {"extractor": "alice", "expected_revision": 1, "accept": ["sample_size"]}
    accepted = ok(team.client.post(review, json=accept))["record"]
    assert type(accepted["values"]["sample_size"]["value"]) is float
    ok(team.form(expected=1, fields=FORM["fields"]))
    saved = ok(team.record("alice", {"sample_size": SAMPLE_120}, expected=2, version=2))
    assert type(saved["record"]["values"]["sample_size"]["value"]) is int


def test_suggestion_writes_recheck_every_saved_quote(team: Team) -> None:
    ok(team.form())
    ok(team.record("alice", {"sample_size": SAMPLE_120}))
    tamper(team, "data_extraction_records", shift_sample_quote)
    team.use(answer(population=POPULATION))
    failed(suggest(team, expected=1), 409, "invalid_extraction_record")


def test_reviews_recheck_every_saved_quote(team: Team) -> None:
    ok(team.form())
    team.use(answer(population=POPULATION, sample_size=SAMPLE_120))
    ok(suggest(team))
    tamper(team, "data_extraction_records", lambda data: shift_suggested(data))
    review = f"{team.base}/suggestion-reviews/{url_quote(IDS[0], safe='')}"
    response = team.client.post(
        review, json={"extractor": "alice", "expected_revision": 1, "accept": ["population"]}
    )
    failed(response, 409, "invalid_extraction_record")


def shift_suggested(data: dict[str, Any]) -> None:
    quote = data["suggestions"]["sample_size"]["quotes"][0]
    quote["start"] += 1
    quote["end"] += 1


def test_paper_page_reads_only_the_selected_paper(
    team: Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    import storage.data_extraction as module

    ok(team.form())
    ok(team.record("alice", complete_values(), status="complete"))
    values = {"population": reported("Children", span(TEXTS_1, "Children (n = 40)"))}
    ok(team.record("alice", values, index=1))
    read: list[str] = []
    original = module._paper

    def counted(connection: sqlite3.Connection, document_id: str) -> object:
        read.append(document_id)
        return original(connection, document_id)

    monkeypatch.setattr(module, "_paper", counted)
    page = team.client.get(
        "/explore/collections/extraction/paper",
        params={
            "collection_id": team.collection.collection_id,
            "collection_revision": 1,
            "document_id": IDS[0],
        },
    )
    assert page.status_code == 200, page.text
    assert set(read) == {IDS[0]}


# Review round 3.


def test_explorer_preserves_whitespace_in_text_answers(team: Team) -> None:
    ok(team.form())
    quote = span(TEXT, "Adults with type 2 diabetes")
    alice = {**complete_values(), "population": reported("arm A\narm B", quote)}
    bob = {**complete_values(), "population": reported("arm A arm B", quote)}
    ok(team.record("alice", alice, status="complete"))
    ok(team.record("bob", bob, status="complete"))
    page = team.client.get(
        "/explore/collections/extraction/paper",
        params={
            "collection_id": team.collection.collection_id,
            "collection_revision": 1,
            "document_id": IDS[0],
        },
    )
    assert page.status_code == 200, page.text
    literal = '<pre class="literal extracted-value" dir="auto"><code translate="no">'
    assert literal + "arm A\narm B</code></pre>" in page.text
    assert literal + "arm A arm B</code></pre>" in page.text

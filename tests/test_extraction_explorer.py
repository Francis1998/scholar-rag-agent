"""Read-only data extraction pages escape every stored string and never write."""

import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from tests.test_data_extraction import (
    FORM,
    IDS,
    TEXT,
    Team,
    complete_values,
    failed,
    ok,
    reported,
    span,
    team,
)

PAGE = "/explore/collections/extraction"
SCRIPT = "<script>alert(1)</script>"
__all__ = ["team"]


def page(team: Team, path: str = PAGE, **params: object) -> httpx.Response:
    return team.client.get(
        path,
        params={"collection_id": team.collection.collection_id, "collection_revision": 1, **params},
    )


def counts(path: Path) -> list[int]:
    with sqlite3.connect(path) as connection:
        return [
            connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # noqa: S608
            for table in (
                "data_extraction_forms",
                "data_extraction_records",
                "data_extraction_consensus",
                "data_extraction_events",
            )
        ]


def test_pages_escape_stored_xss_and_stay_read_only(team: Team) -> None:
    fields = [{**FORM["fields"][0], "label": SCRIPT, "instructions": '"><img src=x onerror=1>'}]
    ok(team.form(fields=[*fields, *FORM["fields"][1:]], name=SCRIPT, changed_by="lead"))
    values = {**complete_values(), "comparator": reported(SCRIPT, span(TEXT, "placebo", 1))}
    ok(team.record("alice", values, status="complete"))
    bob = complete_values(reported(118, span(TEXT, "n = 120")))
    bob["comparator"] = reported("<b>placebo</b>", span(TEXT, "placebo", 1))
    ok(team.record("bob", bob, status="complete"))
    before = counts(team.path)
    overview = page(team)
    assert overview.status_code == 200, overview.text
    html = overview.text
    assert SCRIPT not in html and "<img" not in html and "&lt;script&gt;" in html
    assert "READ-ONLY / DATA EXTRACTION" in html
    assert overview.headers["content-security-policy"].startswith("default-src 'none'")
    assert 'id="count-conflict">1<' in html
    assert "evidence-table?collection_revision=1&amp;scope=included&amp;format=csv" in html
    detail = page(team, PAGE + "/paper", document_id=IDS[0], extractor="alice")
    assert detail.status_code == 200, detail.text
    assert SCRIPT not in detail.text and "<b>placebo" not in detail.text
    assert "&lt;b&gt;placebo&lt;/b&gt;" in detail.text and "(disagree)" in detail.text
    placebo = span(TEXT, "placebo", 1)
    assert f'<p class="quote-span">[{placebo["start"]}:{placebo["end"]}]</p>' in detail.text
    assert counts(team.path) == before
    collection = team.client.get(
        "/explore/collection",
        params={"collection_id": team.collection.collection_id, "collection_revision": 1},
    )
    assert 'id="data-extraction"' in collection.text


def test_blind_comparison_and_missing_form_are_explained(team: Team) -> None:
    empty = page(team)
    assert empty.status_code == 200 and 'id="no-form"' in empty.text
    ok(team.form())
    ok(team.record("alice", complete_values(), status="complete"))
    ok(team.record("bob", complete_values()))
    hidden = page(team, PAGE + "/paper", document_id=IDS[0], extractor="carol")
    assert hidden.status_code == 200
    assert 'id="comparison-hidden"' in hidden.text and 'id="no-record"' in hidden.text
    assert "Adults with type 2 diabetes" not in hidden.text
    own = page(team, PAGE + "/paper", document_id=IDS[0], extractor="alice")
    assert "Adults with type 2 diabetes" in own.text


@pytest.mark.parametrize(
    ("params", "status"),
    [
        ({"collection_revision": "2"}, 409),
        ({"collection_revision": "x"}, 422),
        ({"extractor": "alice"}, 422),
        ({"unknown": "1"}, 422),
        ({"collection_id": "col_" + "0" * 32}, 404),
    ],
)
def test_invalid_pages_fail_closed(team: Team, params: dict[str, str], status: int) -> None:
    response = page(team, **params)
    assert response.status_code == status, response.text
    assert "Data extraction unavailable" in response.text
    assert json.dumps(params) not in response.text


def test_paper_page_requires_member_and_get(team: Team) -> None:
    ok(team.form())
    missing = page(team, PAGE + "/paper", document_id="not-a-member")
    assert missing.status_code == 422
    assert page(team, PAGE + "/paper").status_code == 422
    posted = team.client.post(PAGE, params={"collection_id": team.collection.collection_id})
    assert posted.status_code == 405 and posted.headers["allow"] == "GET"
    failed(team.client.delete(f"{team.base}/events"), 405, "extraction_method_not_allowed")

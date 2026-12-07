"""Execute an offline data-extraction demo: PICO form -> quoted values -> consensus -> CSV.

Writes only a new temporary database and the requested output directory. Two synthetic
papers are screened in; a scripted offline provider routed through the real ModelRouter
suggests values, including one fabricated quote that verification drops. Two extractors
then disagree on the sample size, a named reviewer resolves it and the evidence table is
exported. Network, retrieval, the agent runner and run events are guarded and never called.
"""

import argparse
import csv
import hashlib
import io
import json
import socket
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch
from urllib.parse import quote

import httpx
from fastapi.testclient import TestClient

from agent.evidence import text_digest
from api.application import create_app
from api.dependencies import AppContainer
from llm.base import BaseLLMAdapter
from llm.router import ModelRouter, RoutingLLMAdapter
from llm.schemas import LLMRequest, LLMResponse
from retrieval.models import Document
from scripts.demo_evidence_export import offline_settings
from storage.document_store import SQLiteDocumentStore
from storage.paper_screening import ScreeningSubmission

PANEL_TITLES = (
    "1. A versioned PICO extraction form",
    "2. Quoted values; a fabricated model quote is dropped",
    "3. Blind double extraction, then a named consensus",
    "4. Spreadsheet-safe CSV evidence table",
)
OUTPUT_NAMES = (
    "form.json",
    "suggestions.json",
    "rejected-quote.json",
    "hidden-comparison.json",
    "comparison.json",
    "consensus.json",
    "evidence-table.csv",
    "evidence-table.json",
    "overview.html",
    "checks.json",
    "transcript.txt",
)
TRIAL = (
    "Methods: adults with type 2 diabetes (n = 120) were randomised 1:1.\n"
    "Intervention: metformin 500 mg twice daily; comparator: matching placebo.\n"
    "Results: HbA1c fell by 0.8 percentage points versus placebo at 24 weeks."
)
COHORT = (
    '=HYPERLINK("http://evil.invalid") A cohort of 85 older adults on metformin '
    "was followed for 2 years; no comparator group was reported."
)
EXCLUDED = "A narrative review of diabetes care pathways without original data."
FORM = {
    "name": "PICO for diabetes trials",
    "changed_by": "lead",
    "expected_version": 0,
    "fields": [
        {"key": "population", "label": "Population", "type": "text", "required": True},
        {"key": "intervention", "label": "Intervention", "type": "text", "required": True},
        {"key": "comparator", "label": "Comparator", "type": "text", "required": True},
        {
            "key": "sample_size",
            "label": "Randomised participants",
            "type": "integer",
            "required": True,
            "unit": "participants",
        },
        {"key": "hba1c_change", "label": "HbA1c change", "type": "number", "unit": "points"},
    ],
}


def span(text: str, fragment: str) -> dict[str, Any]:
    start = text.index(fragment)
    return {"start": start, "end": start + len(fragment), "quote": fragment}


def reported(value: object, text: str, fragment: str) -> dict[str, Any]:
    return {"status": "reported", "value": value, "quotes": [span(text, fragment)]}


class ScriptedExtractor(BaseLLMAdapter):
    """A deterministic offline provider whose answer contains one fabricated quote."""

    provider_name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        answer = {
            "values": {
                "population": {
                    "status": "reported",
                    "value": "Adults with type 2 diabetes",
                    "quotes": [{"quote": "adults with type 2 diabetes"}],
                },
                "sample_size": {
                    "status": "reported",
                    "value": 120,
                    "quotes": [{"quote": "n = 120", "start": 0, "end": 7}],
                },
                "intervention": {
                    "status": "reported",
                    "value": "Metformin 1000 mg once daily",
                    "quotes": [{"quote": "metformin 1000 mg once daily"}],
                },
            }
        }
        return LLMResponse(
            text="```json\n" + json.dumps(answer) + "\n```",
            raw_provider="fake",
            model_name="scripted-offline-extractor",
        )


def _no_work(*args: object, **kwargs: object) -> None:
    raise AssertionError("The data-extraction demo must not perform this work.")


def _guards(stack: ExitStack, container: AppContainer) -> dict[str, Mock]:
    targets: tuple[tuple[object, str], ...] = (
        (socket, "create_connection"),
        (socket.socket, "connect"),
        (httpx.HTTPTransport, "handle_request"),
        (httpx.AsyncHTTPTransport, "handle_async_request"),
        (container.runner, "run"),
        (container.runner, "preview"),
        (container.hybrid_retriever, "retrieve"),
        (container.event_log, "append_event"),
    )
    return {
        f"{getattr(target, '__name__', type(target).__name__)}.{method}": stack.enter_context(
            patch.object(target, method, side_effect=_no_work)
        )
        for target, method in targets
    }


def _seed(path: Path, container: AppContainer) -> str:
    papers = (
        ("pmid:90000001", "Metformin versus placebo in adults with type 2 diabetes", TRIAL),
        ("pmid:90000002", "=SUM(1) metformin cohort in older adults", COHORT),
        ("pmid:90000003", "Diabetes care pathways: a narrative review", EXCLUDED),
    )
    SQLiteDocumentStore(path).add_documents(
        [
            Document(document_id=key, title=title, text=text, source="synthetic:extraction-demo")
            for key, title, text in papers
        ],
        [],
    )
    collection = container.paper_collections.create(
        name="Metformin trials", document_ids=tuple(key for key, _, _ in papers)
    )
    for (key, _, _), decision in zip(papers, ("include", "include", "exclude"), strict=True):
        container.paper_screening.submit(
            collection.collection_id,
            key,
            ScreeningSubmission(
                collection_revision=1,
                expected_decision_revision=0,
                decision=decision,
                reason="Synthetic screening decision for the demo.",
            ),
        )
    return collection.collection_id


def run_demo(output_dir: Path) -> str:
    """Save real response bytes and measured checks; refuse to overwrite anything."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output_dir}; choose a new directory.")
    output_dir.mkdir(parents=True)
    artifacts: dict[str, bytes] = {}

    def save(name: str, content: bytes) -> None:
        with (output_dir / name).open("xb") as output:
            output.write(content)
        artifacts[name] = content

    with TemporaryDirectory(prefix="scholar-data-extraction-") as temporary, ExitStack() as stack:
        database = Path(temporary) / "synthetic.sqlite3"
        app = create_app(offline_settings(database))
        container: AppContainer = app.state.container
        collection_id = _seed(database, container)
        scripted = ScriptedExtractor()
        container.llm = RoutingLLMAdapter(
            ModelRouter(adapters={"fake": scripted}, default_provider="fake")
        )
        guards = _guards(stack, container)
        client = stack.enter_context(TestClient(app))
        base = f"/collections/{collection_id}/extraction"
        trial = quote("pmid:90000001", safe="")
        form = client.put(f"{base}/form", json=FORM)
        save("form.json", form.content)
        unchanged = client.put(f"{base}/form", json={**FORM, "expected_version": 1})
        suggestions = client.post(
            f"{base}/suggestions/{trial}",
            json={"extractor": "alice", "form_version": 1, "expected_revision": 0},
        )
        save("suggestions.json", suggestions.content)
        accepted = client.post(
            f"{base}/suggestion-reviews/{trial}",
            json={
                "extractor": "alice",
                "expected_revision": 1,
                "accept": ["population", "sample_size"],
            },
        ).json()["record"]
        digest = text_digest(TRIAL)

        def record(
            extractor: str, values: dict[str, Any], status: str, expected: int
        ) -> httpx.Response:
            return client.put(
                f"{base}/records/{trial}",
                json={
                    "extractor": extractor,
                    "form_version": 1,
                    "expected_revision": expected,
                    "source_text_sha256": digest,
                    "status": status,
                    "values": values,
                },
            )

        def kept(key: str) -> dict[str, Any]:
            value = dict(accepted["values"][key])
            value.pop("origin")
            value.pop("accepted_by")
            return value

        alice = {
            "population": kept("population"),
            "sample_size": kept("sample_size"),
            "intervention": reported("Metformin 500 mg twice daily", TRIAL, "metformin 500 mg"),
            "comparator": reported("Placebo", TRIAL, "matching placebo"),
            "hba1c_change": reported(-0.8, TRIAL, "HbA1c fell by 0.8 percentage points"),
        }
        shifted = {**alice["comparator"]["quotes"][0]}
        shifted["start"] += 1
        shifted["end"] += 1
        wrong = record(
            "alice",
            {**alice, "comparator": {**alice["comparator"], "quotes": [shifted]}},
            "complete",
            2,
        )
        save("rejected-quote.json", wrong.content)
        alice_saved = record("alice", alice, "complete", 2)
        bob = {**alice, "sample_size": reported(118, TRIAL, "n = 120")}
        bob["population"] = reported("Adults with type 2 diabetes", TRIAL, "adults")
        record("bob", bob, "draft", 0)
        hidden = client.get(f"{base}/comparisons/{trial}")
        save("hidden-comparison.json", hidden.content)
        record("bob", bob, "complete", 1)
        comparison = client.get(f"{base}/comparisons/{trial}")
        save("comparison.json", comparison.content)
        resolved = client.put(
            f"{base}/consensus/{trial}",
            json={
                "resolver": "lead",
                "expected_revision": 0,
                "basis": comparison.json()["basis"],
                "choices": {"sample_size": {"adopt": "alice"}},
                "rationale": "The methods report 120 randomised participants.",
            },
        )
        save("consensus.json", resolved.content)
        cohort = quote("pmid:90000002", safe="")
        client.put(
            f"{base}/records/{cohort}",
            json={
                "extractor": "alice",
                "form_version": 1,
                "expected_revision": 0,
                "source_text_sha256": text_digest(COHORT),
                "status": "complete",
                "values": {
                    "population": reported("Older adults on metformin", COHORT, "85 older adults"),
                    "intervention": reported(
                        '=HYPERLINK("http://evil.invalid")', COHORT, "=HYPERLINK"
                    ),
                    "comparator": {"status": "not_reported"},
                    "sample_size": reported(85, COHORT, "85 older adults"),
                },
            },
        )
        table_csv = client.get(
            f"{base}/evidence-table", params={"collection_revision": 1, "format": "csv"}
        )
        save("evidence-table.csv", table_csv.content)
        table_json = client.get(
            f"{base}/evidence-table", params={"collection_revision": 1, "scope": "all"}
        )
        save("evidence-table.json", table_json.content)
        overview = client.get(
            "/explore/collections/extraction",
            params={"collection_id": collection_id, "collection_revision": 1},
        )
        save("overview.html", overview.content)
        events = client.get(f"{base}/events", params={"limit": 200}).json()["events"]
        calls = {name: guard.call_count for name, guard in guards.items()}
    report = suggestions.json()
    rows = list(csv.DictReader(io.StringIO(table_csv.content.decode("utf-8"), newline="")))
    disagreement = next(
        item for item in comparison.json()["fields"] if item["agreement"] == "disagree"
    )
    checks: dict[str, Any] = {
        "form": [form.status_code, form.json()["version"], len(form.json()["fields"])],
        "form_unchanged": [unchanged.status_code, unchanged.json()["detail"]["code"]],
        "suggested": list(report["suggested_fields"]),
        "dropped": [
            [item["field_key"], item["reason"], item["quote"]] for item in report["dropped"]
        ],
        "located_quote": report["record"]["record"]["suggestions"]["sample_size"]["quotes"][0],
        "accepted_origin": accepted["values"]["population"]["origin"],
        "wrong_offsets": [wrong.status_code, wrong.json()["detail"]["code"]],
        "alice_complete": [alice_saved.status_code, alice_saved.json()["record"]["status"]],
        "hidden": [hidden.status_code, hidden.json()["detail"]["code"]],
        "comparison": [comparison.json()["agreements"], comparison.json()["disagreements"]],
        "disagreement": [
            disagreement["field_key"],
            disagreement["values"]["alice"]["value"],
            disagreement["values"]["bob"]["value"],
        ],
        "consensus": [
            resolved.status_code,
            resolved.json()["resolver"],
            resolved.json()["values"]["sample_size"]["value"],
        ],
        "csv_rows": [[row["document_id"], row["value_source"]] for row in rows],
        "csv_sample_size": [rows[0]["value__sample_size"], rows[0]["quotes__sample_size"]],
        "csv_injection": rows[1]["value__intervention"],
        "csv_not_reported": rows[1]["status__comparator"],
        "all_scope_included": [row["included"] for row in table_json.json()["rows"]],
        "overview_status": [overview.status_code, "READ-ONLY / DATA EXTRACTION" in overview.text],
        "events": [event["event_type"] for event in reversed(events)],
        "model_calls": scripted.calls,
        "forbidden_call_counts": calls,
        "database_removed": not database.exists(),
    }
    checks["output_bytes"] = {name: len(content) for name, content in artifacts.items()}
    checks["sha256"] = {
        name: hashlib.sha256(content).hexdigest() for name, content in artifacts.items()
    }
    save("checks.json", (json.dumps(checks, indent=2, sort_keys=True) + "\n").encode())
    transcript = _transcript(checks)
    save("transcript.txt", transcript.encode("utf-8"))
    return transcript


def _transcript(checks: dict[str, Any]) -> str:
    located = checks["located_quote"]
    calls = sum(checks["forbidden_call_counts"].values())
    fabricated = next(item for item in checks["dropped"] if item[1] == "quote_not_found")
    (trial_id, trial_source), (cohort_id, cohort_source) = checks["csv_rows"]
    panels = (
        (
            f"PUT /extraction/form -> {checks['form'][0]}: version {checks['form'][1]}, "
            f"{checks['form'][2]} fields (key, label, type, required, unit)",
            "population, intervention, comparator: text (required)",
            "sample_size: integer, unit participants (required); hba1c_change: number, points",
            "Same form again -> {} {}; an edit appends version 2 and".format(
                *checks["form_unchanged"]
            ),
            "saved records keep the version they used.",
            "3 synthetic papers: 2 screened in, 1 excluded (single-reviewer screening).",
        ),
        (
            f"Model suggested {', '.join(checks['suggested'])} as PENDING (never complete)",
            f"sample_size quote had wrong offsets; found once -> "
            f"[{located['start']}:{located['end']}] '{located['quote']}'",
            f"Dropped: {fabricated[0]} quote '{fabricated[2]}' -> {fabricated[1]}",
            f"alice accepted 2 suggestions (origin: {checks['accepted_origin']}) and typed the "
            "rest with quotes",
            "A human quote shifted by one code point -> "
            f"{checks['wrong_offsets'][0]} {checks['wrong_offsets'][1]}",
            f"Record saved: {checks['alice_complete'][1]} (HTTP {checks['alice_complete'][0]})",
        ),
        (
            f"bob still drafting -> comparison {checks['hidden'][0]} {checks['hidden'][1]} (blind)",
            f"Both complete: {checks['comparison'][0]} fields agree, "
            f"{checks['comparison'][1]} disagrees",
            f"{checks['disagreement'][0]}: alice {checks['disagreement'][1]} vs bob "
            f"{checks['disagreement'][2]} (same quote 'n = 120', different values)",
            f"PUT /extraction/consensus -> {checks['consensus'][0]}: {checks['consensus'][1]} "
            f"adopted alice's {checks['consensus'][2]} with a rationale",
            f"Audit log: {len(checks['events'])} extraction events (who and what, never values)",
        ),
        (
            f"GET /extraction/evidence-table?format=csv -> {len(checks['csv_rows'])} rows, "
            "included papers only",
            f"{trial_id[1:]}: sample_size {checks['csv_sample_size'][0]} from "
            f"{trial_source[1:]}, quote {checks['csv_sample_size'][1][1:]}",
            f"{cohort_id[1:]}: {cohort_source[1:].replace('_', ' ')}; comparator "
            f"{checks['csv_not_reported'][1:]}",
            "Text cells carry an apostrophe prefix (apostrophe-prefix-v1), so a formula-like",
            f"value stays inert text: {checks['csv_injection']}",
            "scope=all adds the excluded paper with included="
            f"{str(checks['all_scope_included'][2]).lower()}",
            f"Offline: 1 scripted model call; network, retrieval and run guards: {calls} calls.",
        ),
    )
    return (
        "\n\n".join(
            "\n".join((title, *lines)) for title, lines in zip(PANEL_TITLES, panels, strict=True)
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(run_demo(args.output_dir), end="")


if __name__ == "__main__":
    main()

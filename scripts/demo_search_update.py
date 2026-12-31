"""Execute an offline search update: import, screen, re-run the search, compare, apply.

Writes only a new temporary database and the requested output directory. The three search
exports are synthetic and saved next to the outputs. Everything runs through the real JSON
API. Network, models, retrieval and agent events are guarded and must never be called.
"""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
from fastapi.testclient import TestClient

from api.application import create_app
from api.dependencies import AppContainer
from scripts.demo_evidence_export import offline_settings
from scripts.demo_reference_import import _guards

COLLECTION_NAME = "Sleep and caffeine review"
PANEL_TITLES = (
    "1. January: import the first search and screen it",
    "2. December: compare the re-run search, read-only",
    "3. What a reviewer must see first",
    "4. Apply: add only the new records",
)
OUTPUT_NAMES = (
    "january.nbib",
    "december.nbib",
    "december.ris",
    "report.json",
    "report.md",
    "report.csv",
    "import-record.json",
    "checks.json",
    "transcript.txt",
)
JANUARY = """PMID- 90000001
TI  - Caffeine timing and sleep onset in adolescents: a randomised crossover trial.
AB  - Evening caffeine delayed sleep onset in a synthetic crossover cohort.
DP  - 2023 Mar
LID - 10.5555/sleep.2023.001 [doi]
PT  - Journal Article
PT  - Randomized Controlled Trial

PMID- 90000002
TI  - Caffeine withdrawal and sleep quality in night shift nurses.
AB  - A synthetic cohort reported better sleep after two weeks without caffeine.
DP  - 2024
LID - 10.5555/sleep.2024.017 [doi]
PT  - Journal Article

PMID- 90000003
TI  - Decaffeinated coffee and total sleep time in older adults.
AB  - Synthetic older adults slept longer after switching to decaffeinated coffee.
DP  - 2025 Nov
LID - 10.5555/sleep.2025.102 [doi]
PT  - Journal Article

PMID- 90000004
TI  - Blue light exposure and melatonin suppression in shift workers.
AB  - A synthetic abstract about evening light and melatonin.
DP  - 2022
PT  - Journal Article

PMID- 90000005
TI  - Energy drinks and daytime sleepiness in university students.
AB  - A synthetic survey about energy drinks.
DP  - 2021
PT  - Journal Article
"""
DECEMBER_NBIB = """PMID- 90000006
TI  - Caffeine dose and slow wave sleep: a dose response trial.
AB  - Three synthetic caffeine doses reduced slow wave sleep.
DP  - 2026 Jun
LID - 10.5555/sleep.2026.044 [doi]
PT  - Journal Article

PMID- 90000001
TI  - Caffeine timing and sleep onset in adolescents: a randomised crossover trial.
AB  - Evening caffeine delayed sleep onset in a synthetic crossover cohort.
DP  - 2023 Mar
LID - 10.5555/sleep.2023.001 [doi]
RIN - J Synth Sleep. 2026 May;15(5):301. PMID: 90000090
PT  - Journal Article
PT  - Randomized Controlled Trial
PT  - Retracted Publication

PMID- 90000002
TI  - Caffeine withdrawal and sleep quality in night shift nurses.
AB  - A synthetic cohort reported better sleep after two weeks without caffeine.
DP  - 2024
LID - 10.5555/sleep.2024.017 [doi]
ECI - J Synth Sleep. 2026 Aug;15(8):410. PMID: 90000091
PT  - Journal Article

PMID- 90000003
TI  - Decaffeinated coffee and total sleep time in older adults.
AB  - Synthetic older adults slept longer after switching to decaffeinated coffee.
DP  - 2026 Feb
LID - 10.5555/sleep.2025.102 [doi]
PT  - Journal Article

PMID- 90000005
TI  - Energy drinks and daytime sleepiness in university students.
AB  - A synthetic survey about energy drinks.
DP  - 2021
PT  - Journal Article
"""
DECEMBER_RIS = """TY  - JOUR
TI  - Caffeine dose and slow wave sleep: a dose response trial
PY  - 2026
DO  - https://doi.org/10.5555/SLEEP.2026.044
AB  - Three synthetic caffeine doses reduced slow wave sleep.
ER  - 

TY  - JOUR
TI  - Tea consumption and sleep latency in a synthetic cohort
PY  - 2026
DO  - 10.5555/sleep.2026.071
AB  - Evening tea did not change sleep latency in this synthetic cohort.
ER  - 
"""
DECISIONS = (
    ("include", "Randomised, measures sleep onset"),
    ("include", "Caffeine exposure and sleep quality reported"),
    ("include", "Sleep time measured"),
    ("exclude", "Exposure is light, not caffeine"),
    ("exclude", "No sleep outcome"),
)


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

    for name, text in zip(OUTPUT_NAMES[:3], (JANUARY, DECEMBER_NBIB, DECEMBER_RIS), strict=True):
        save(name, text.encode("utf-8"))
    rerun = [("files", (name, artifacts[name])) for name in ("december.nbib", "december.ris")]
    with TemporaryDirectory(prefix="scholar-search-update-") as temporary, ExitStack() as stack:
        database = Path(temporary) / "synthetic.sqlite3"
        app = create_app(offline_settings(database))
        container: AppContainer = app.state.container
        guards = _guards(stack, container)
        client = stack.enter_context(TestClient(app))

        def ok(response: httpx.Response, status: int = 200) -> httpx.Response:
            if response.status_code != status:
                raise RuntimeError(f"Unexpected {response.status_code}: {response.text}")
            return response

        first = ok(
            client.post(
                "/collections/imports/preview",
                files=[("files", ("january.nbib", artifacts["january.nbib"]))],
                data={"new_collection_name": COLLECTION_NAME},
            )
        ).json()
        collection = ok(
            client.post("/collections/imports", json={"draft_id": first["draft_id"]}), 201
        ).json()["collection"]
        base = f"/collections/{collection['collection_id']}"
        for document_id, (decision, reason) in zip(
            collection["document_ids"], DECISIONS, strict=True
        ):
            ok(
                client.put(
                    f"{base}/screening/{document_id}",
                    json={
                        "collection_revision": collection["revision"],
                        "expected_decision_revision": 0,
                        "decision": decision,
                        "reason": reason,
                    },
                )
            )

        def saved_decisions() -> list[tuple[str, int, str]]:
            with container.paper_collections.resolved_collection(collection["collection_id"]) as (
                connection,
                _,
            ):
                return [
                    tuple(row)
                    for row in connection.execute(
                        "SELECT document_id, revision, record FROM paper_screening_history "
                        "ORDER BY document_id, revision"
                    )
                ]

        target = {
            "collection_id": collection["collection_id"],
            "collection_revision": str(collection["revision"]),
        }
        before = hashlib.sha256(database.read_bytes()).hexdigest()
        for output, name in (
            ("json", "report.json"),
            ("markdown", "report.md"),
            ("csv", "report.csv"),
        ):
            response = ok(
                client.post(
                    "/collections/search-updates/preview",
                    params={"output": output},
                    files=rerun,
                    data=target,
                )
            )
            save(name, response.content)
        unchanged = hashlib.sha256(database.read_bytes()).hexdigest() == before
        decisions = saved_decisions()
        preview = ok(
            client.post(
                "/collections/imports/preview",
                files=rerun,
                data={**target, "search_update": "true"},
            )
        ).json()
        applied = ok(
            client.post("/collections/imports", json={"draft_id": preview["draft_id"]}), 201
        )
        save("import-record.json", applied.content)
        after = applied.json()["collection"]
        queue = ok(
            client.get(f"{base}/screening", params={"collection_revision": after["revision"]})
        ).json()
        calls = {name: guard.call_count for name, guard in guards.items()}
        kept = saved_decisions() == decisions
    report = json.loads(artifacts["report.json"])
    papers = report["papers"]
    checks: dict[str, Any] = {
        "first_import": first["totals"]["papers_to_add"],
        "totals": report["totals"],
        "prisma": report["prisma_updated_review"],
        "database_unchanged_by_comparison": unchanged,
        "new_titles": [item["title"] for item in report["new_records"]],
        "notices": [
            [paper["title"], paper["status"], notice["kind"], notice["field"], notice["text"]]
            for paper in papers
            for notice in paper["notices"]
        ],
        "changes": [
            [paper["title"], change["field"], change["before"], change["after"]]
            for paper in papers
            for change in paper["changes"]
        ],
        "not_returned": [
            [paper["title"], paper["status"], paper["import_file"]]
            for paper in papers
            if paper["outcome"] == "not_returned"
        ],
        "applied": [
            applied.json()["record"]["kind"],
            len(after["document_ids"]) - len(collection["document_ids"]),
            collection["revision"],
            after["revision"],
        ],
        "members_kept_in_order": after["document_ids"][: len(collection["document_ids"])]
        == collection["document_ids"],
        "decisions_kept": kept,
        "queue": queue["counts"],
        "forbidden_call_counts": calls,
        "database_removed": not database.exists(),
        "sha256": {name: hashlib.sha256(artifacts[name]).hexdigest() for name in OUTPUT_NAMES[:3]},
    }
    save("checks.json", (json.dumps(checks, indent=2, sort_keys=True) + "\n").encode())
    transcript = _transcript(checks)
    save("transcript.txt", transcript.encode("utf-8"))
    return transcript


def _short(title: str) -> str:
    return " ".join(title.split()[:4]).rstrip(":.") + " ..."


def _transcript(checks: dict[str, Any]) -> str:
    totals, prisma, queue = checks["totals"], checks["prisma"], checks["queue"]
    previous = prisma["previous_version"]
    kind, added, old_revision, new_revision = checks["applied"]
    calls = sum(checks["forbidden_call_counts"].values())
    ((missing, missing_status, missing_file),) = checks["not_returned"]
    panels = (
        (
            f"january.nbib: {checks['first_import']} papers imported into '{COLLECTION_NAME}'",
            f"Screened: {previous['included']} include, {previous['excluded']} exclude",
            "The same search is run again in December, now in two databases:",
            "december.nbib (PubMed) and december.ris (Embase)",
            f"Offline: network, model, retrieval and event guards were called {calls} times.",
        ),
        (
            "POST /collections/search-updates/preview",
            f"Records read {totals['records_read']} | already in the collection "
            f"{totals['records_already_in_collection']} | duplicates in the export "
            f"{totals['duplicates_in_export']}",
            f"New records to screen: {totals['new_records']}",
            *(f"  + {_short(title)}" for title in checks["new_titles"]),
            f"Not returned: {_short(missing)} ({missing_status}, from {missing_file})",
            "Database bytes unchanged by the comparison: "
            + str(checks["database_unchanged_by_comparison"]).lower(),
        ),
        (
            f"Included papers with a new notice: {totals['included_papers_with_new_notices']}",
            *(
                f"[{status}] {_short(title)} {kind_.replace('_', ' ')} ({field})"
                for title, status, kind_, field, _ in checks["notices"]
            ),
            *(
                f"Changed {field.replace('_', ' ')}: {_short(title)} {before} -> {after}"
                for title, field, before, after in checks["changes"]
                if field != "publication_type"
            ),
            f"PRISMA: {previous['included']} studies in the previous version, "
            f"{prisma['records_identified']} records identified,",
            f"{prisma['records_to_screen']} to screen",
        ),
        (
            "POST /collections/imports/preview with search_update=true, then /collections/imports",
            f"Import record kind: {kind}; {added} papers added; revision {old_revision} -> "
            f"{new_revision}",
            f"Earlier decisions and history unchanged: {str(checks['decisions_kept']).lower()}",
            f"Screening queue: {queue['unscreened']} unscreened (the new papers), "
            f"{queue['stale']} stale",
            "Stale = decided at the earlier revision; the decision and reason stay visible.",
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

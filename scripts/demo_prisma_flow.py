"""Execute an offline PRISMA 2020 flow: RIS + CSL-JSON import -> screening -> diagram.

Writes only a new temporary database and the requested output directory. Both input files
are synthetic and saved next to the outputs. The real JSON API imports the files, records
human screening decisions with reasons and downloads the PRISMA flow in every format; the
browser page is read too. Network, models, retrieval and agent events are guarded and must
never be called. Collection/import IDs and the import clock are deterministic, so the
example SVG committed under docs/assets is byte-for-byte reproducible.
"""

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
from urllib.parse import quote
from uuid import UUID
from xml.etree import ElementTree

from fastapi.testclient import TestClient

from api.application import create_app
from api.dependencies import AppContainer
from scripts.demo_evidence_export import offline_settings
from scripts.demo_reference_import import _guards

COLLECTION_NAME = "Sleep and caffeine review"
IMPORTED_AT = datetime(2026, 12, 6, 17, 0, tzinfo=UTC)
PANEL_TITLES = (
    "1. Import two exports with an overlapping paper",
    "2. Screen every member with a recorded reason",
    "3. GET /collections/{id}/prisma-flow: counts from records",
    "4. Supplied full-text counts are labelled; bad ones fail",
)
OUTPUT_NAMES = (
    "pubmed-search.ris",
    "zotero-library.json",
    "prisma-flow.json",
    "prisma-flow.md",
    "prisma-flow.svg",
    "prisma-flow.mmd",
    "prisma-flow.csv",
    "prisma-flow-overrides.svg",
    "prisma-flow-overrides.json",
    "explorer.html",
    "checks.json",
    "transcript.txt",
)
FORMATS = (("json", "json"), ("markdown", "md"), ("svg", "svg"), ("mermaid", "mmd"), ("csv", "csv"))
RIS = """TY  - JOUR
TI  - Caffeine timing and sleep onset in adolescents: a randomised crossover trial
AU  - Garcia, Maria Jose
PY  - 2021
DO  - 10.5555/SLEEP.2021.001
AB  - Evening caffeine delayed sleep onset in a synthetic crossover cohort.
ER  - 

TY  - JOUR
AB  - An exported record that lost its title.
ER  - 

TY  - JOUR
TI  - Blue light exposure and melatonin suppression in shift workers
AU  - Chen, Wei
PY  - 2019
DO  - 10.5555/LIGHT.2019.042
ER  - 

TY  - JOUR
TI  - Napping and declarative memory consolidation in older adults
AU  - Okafor, Ada
PY  - 2020
DO  - 10.5555/NAP.2020.007
ER  - 
"""
CSL = [
    {
        "id": "zotero-1",
        "type": "article-journal",
        "title": "Caffeine Timing and Sleep Onset in Adolescents: A Randomised Crossover Trial",
        "DOI": "10.5555/sleep.2021.001",
        "issued": {"date-parts": [[2021, 3]]},
    },
    {
        "id": "zotero-2",
        "type": "article-journal",
        "title": "Exercise timing and subjective sleep quality in university students",
        "DOI": "10.5555/EXERCISE.2022.010",
        "issued": {"date-parts": [[2022]]},
    },
    {
        "id": "zotero-3",
        "type": "article-journal",
        "title": "Melatonin for jet lag in long-haul airline crews",
        "DOI": "10.5555/JETLAG.2018.003",
        "issued": {"date-parts": [[2018]]},
    },
    {
        "id": "zotero-4",
        "type": "article-journal",
        "title": "Screen time and academic grades in adolescents",
        "DOI": "10.5555/SCREEN.2023.077",
        "issued": {"date-parts": [[2023]]},
    },
]
WRONG_POPULATION = "Wrong population: shift or flight crews"
DECISIONS = {
    "Caffeine timing": ("include", "Adolescents; caffeine timing; sleep onset"),
    "Blue light": ("exclude", WRONG_POPULATION),
    "Napping": ("include", "Older adults; napping; sleep-dependent memory"),
    "Exercise timing": ("include", "Students; exercise timing; sleep quality"),
    "Melatonin for jet lag": ("exclude", WRONG_POPULATION),
    "Screen time": ("exclude", "Not a sleep outcome"),
}


def _ids(prefix: str) -> Callable[[], UUID]:
    """Deterministic, realistic-looking UUIDs so the committed example is reproducible."""
    numbers = count(1)
    return lambda: UUID(bytes=hashlib.sha256(f"{prefix}-{next(numbers)}".encode()).digest()[:16])


_SVG = "{http://www.w3.org/2000/svg}"


def _svg(content: bytes) -> ElementTree.Element:
    # The renderer's own output; parsing proves it is well-formed XML.
    return ElementTree.fromstring(content)  # noqa: S314


def _user_lines(content: bytes) -> int:
    """Box lines (not the 11px legend) that carry the user-supplied double dagger."""
    return sum(
        "\u2021" in (text.text or "") and text.attrib.get("font-size") != "11"
        for text in _svg(content).iter(f"{_SVG}text")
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

    ris = RIS.encode("utf-8")
    csl = (json.dumps(CSL, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    save("pubmed-search.ris", ris)
    save("zotero-library.json", csl)
    with TemporaryDirectory(prefix="scholar-prisma-flow-") as temporary, ExitStack() as stack:
        database = Path(temporary) / "synthetic.sqlite3"
        stack.enter_context(patch("storage.paper_collections.uuid4", _ids("collection")))
        stack.enter_context(patch("ingestion.reference_import.uuid4", _ids("import")))
        app = create_app(offline_settings(database))
        container: AppContainer = app.state.container
        container.reference_imports._clock = lambda: IMPORTED_AT
        guards = _guards(stack, container)
        client = stack.enter_context(TestClient(app))
        preview = client.post(
            "/collections/imports/preview",
            files=[
                ("files", ("pubmed-search.ris", ris, "application/x-research-info-systems")),
                ("files", ("zotero-library.json", csl, "application/json")),
            ],
            data={"new_collection_name": COLLECTION_NAME},
        )
        committed = client.post(
            "/collections/imports", json={"draft_id": preview.json()["draft_id"]}
        )
        result = committed.json()
        collection = result["collection"]
        collection_id, revision = collection["collection_id"], collection["revision"]
        titles = {
            item["document_id"]: item["title"]
            for item in preview.json()["candidates"]
            if item["status"] == "new"
        }
        statuses = []
        for document_id in collection["document_ids"]:
            decision, reason = next(
                value
                for prefix, value in DECISIONS.items()
                if titles[document_id].startswith(prefix)
            )
            response = client.put(
                f"/collections/{collection_id}/screening/{quote(document_id, safe='')}",
                json={
                    "collection_revision": revision,
                    "expected_decision_revision": 0,
                    "decision": decision,
                    "reason": reason,
                },
            )
            statuses.append(response.status_code)
        base = f"/collections/{collection_id}/prisma-flow"
        downloads = {}
        for format, extension in FORMATS:
            response = client.get(base, params={"collection_revision": revision, "format": format})
            downloads[format] = response
            save(f"prisma-flow.{extension}", response.content)
        flow = json.loads(downloads["json"].content)
        sources = {source["file_name"]: source["key"] for source in flow["sources"]}
        overrides = {
            "sources": {
                sources["pubmed-search.ris"]: {"label": "PubMed (pubmed-search.ris)"},
                sources["zotero-library.json"]: {"label": "Zotero group library"},
            },
            "reports_not_retrieved": 1,
            "reports_excluded": [{"reason": "No objective sleep measure", "count": 1}],
        }
        labelled = {
            format: client.get(
                base,
                params={
                    "collection_revision": revision,
                    "format": format,
                    "overrides": json.dumps(overrides),
                },
            )
            for format in ("svg", "json")
        }
        save("prisma-flow-overrides.svg", labelled["svg"].content)
        save("prisma-flow-overrides.json", labelled["json"].content)
        inconsistent = client.get(
            base,
            params={"collection_revision": revision, "overrides": '{"reports_not_retrieved": 9}'},
        )
        page = client.get(
            "/explore/collection",
            params={"collection_id": collection_id, "collection_revision": revision},
        )
        link = re.search(r'id="prisma-flow" href="([^"]+)"', page.text)
        explorer = client.get(link.group(1).replace("&amp;", "&")) if link else page
        save("explorer.html", explorer.content)
        queue = container.paper_screening.list_queue(
            collection_id, collection_revision=revision, limit=100
        )
        calls = {name: guard.call_count for name, guard in guards.items()}
    labelled_flow = json.loads(labelled["json"].content)
    checks: dict[str, Any] = {
        "preview_status": preview.status_code,
        "commit_status": committed.status_code,
        "collection": [collection_name(result), revision, len(collection["document_ids"])],
        "files": [
            [file["file_name"], file["format"], file["records_read"], file["papers_to_add"]]
            for file in result["record"]["files"]
        ],
        "import_totals": {
            name: result["record"]["totals"][name]
            for name in ("records_read", "records_skipped", "duplicates_in_import", "papers_to_add")
        },
        "screening_statuses": statuses,
        "queue": [queue.counts.unscreened, queue.counts.include, queue.counts.exclude],
        "download_statuses": {
            format: response.status_code for format, response in downloads.items()
        },
        "counts": {
            name: flow[name]["count"]
            for name in (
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
        },
        "sources": [[source["label"], source["records"]] for source in flow["sources"]],
        "exclusion_reasons": [
            [group["reason"], group["count"]] for group in flow["records_excluded_reasons"]
        ],
        "checks": [
            [check["name"], check["left"], check["right"], check["holds"]]
            for check in flow["checks"]
        ],
        "complete": flow["complete"],
        "svg_parses": _svg(downloads["svg"].content).tag == f"{_SVG}svg",
        "flow_sha256_in_svg": flow["flow_sha256"].encode() in downloads["svg"].content,
        "overrides": {
            name: [labelled_flow[name]["count"], labelled_flow[name]["basis"]]
            for name in (
                "reports_not_retrieved",
                "reports_assessed",
                "reports_excluded",
                "reports_included",
                "studies_included",
            )
        },
        "user_lines_in_svg": _user_lines(labelled["svg"].content),
        "inconsistent": [inconsistent.status_code, inconsistent.json()["detail"]["code"]],
        "explorer": [
            explorer.status_code,
            '<figure id="prisma-diagram"><svg' in explorer.text,
            bool(link),
        ],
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


def collection_name(result: dict[str, Any]) -> str:
    return str(result["collection"]["name"])


def _transcript(checks: dict[str, Any]) -> str:
    (ris_name, _, ris_read, _), (csl_name, _, csl_read, _) = checks["files"]
    name, revision, members = checks["collection"]
    totals = checks["import_totals"]
    counts = checks["counts"]
    unscreened, include, exclude = checks["queue"]
    reasons = ", ".join(f"'{reason}' {count}" for reason, count in checks["exclusion_reasons"])
    removed = counts["duplicates_removed"] + counts["automation_excluded"] + counts["other_removed"]
    overrides = checks["overrides"]
    statuses = sorted(set(checks["screening_statuses"]))
    downloads = sorted(set(checks["download_statuses"].values()))
    explorer_status, inline, linked = checks["explorer"]
    panels = (
        (
            f"{ris_name}   RIS        {ris_read} records (record 2 has no title)",
            f"{csl_name} CSL-JSON   {csl_read} records (record 1 = RIS record 1 by DOI)",
            f"POST /collections/imports -> {checks['commit_status']}: '{name}', revision "
            f"{revision}, {members} members",
            f"Import record: {totals['records_read']} read, {totals['records_skipped']} skipped, "
            f"{totals['duplicates_in_import']} duplicate, {totals['papers_to_add']} new papers",
            "Offline: network, model, retrieval and event guards were called "
            f"{sum(checks['forbidden_call_counts'].values())} times.",
        ),
        (
            f"PUT /collections/{{id}}/screening/{{paper}} x{len(checks['screening_statuses'])}"
            f" -> {', '.join(str(status) for status in statuses)}",
            f"Include {include}; exclude {exclude}: {reasons}",
            f"Screening queue: {unscreened} unscreened, {include} include, {exclude} exclude",
            "Imported labels and the priority order never decide; each reason is saved.",
        ),
        (
            f"Identified {counts['identified']}: "
            + ", ".join(f"{label} {records}" for label, records in checks["sources"]),
            f"Removed before screening: duplicates {counts['duplicates_removed']}, automation "
            f"{counts['automation_excluded']}, other reasons {counts['other_removed']}",
            f"Screened {counts['records_screened']} -> excluded {counts['records_excluded']}; "
            f"sought {counts['reports_sought']}, assessed {counts['reports_assessed']} and "
            f"included {counts['studies_included']} (derived)",
            f"Checks hold: {counts['identified']} - {removed} = {members} members; "
            f"{counts['records_screened']} - {counts['records_excluded']} = "
            f"{counts['reports_sought']} sought; {len(checks['checks'])} of "
            f"{len(checks['checks'])}",
            f"json, markdown, svg, mermaid, csv -> {', '.join(str(code) for code in downloads)}; "
            f"SVG parses as XML: {str(checks['svg_parses']).lower()}",
        ),
        (
            "Overrides: 1 report not retrieved, 1 excluded 'No objective sleep measure'",
            f"Not retrieved {overrides['reports_not_retrieved'][0]} (user-supplied), assessed "
            f"{overrides['reports_assessed'][0]}, excluded {overrides['reports_excluded'][0]} "
            f"(user-supplied), included {overrides['studies_included'][0]}",
            f"The SVG marks {checks['user_lines_in_svg']} lines as user-supplied; JSON keeps the "
            "values they replaced",
            '{"reports_not_retrieved": 9} -> '
            f"{checks['inconsistent'][0]} {checks['inconsistent'][1]}",
            f"/explore/prisma-flow -> {explorer_status}; inline SVG: {str(inline).lower()}; "
            f"linked from the collection page: {str(linked).lower()}",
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

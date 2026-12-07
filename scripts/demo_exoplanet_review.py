"""Compare two original astronomy notes through the local API and save the evidence."""

import argparse
import asyncio
from pathlib import Path

import httpx

from api.application import create_app
from scripts.demo_evidence_export import offline_settings

QUESTION = "How does transit photometry differ from radial velocity?"
NOTES = (
    {
        "title": "Transit photometry",
        "source": "fixture:astronomy",
        "text": (
            "Transit photometry follows a star's brightness over time. A planet passing "
            "in front of the star can produce a repeating dip in the light curve."
        ),
    },
    {
        "title": "Radial velocity",
        "source": "fixture:astronomy",
        "text": (
            "Radial velocity follows shifts in a star's spectral lines over time. A star "
            "moving toward or away from the observer changes the wavelengths we measure."
        ),
    },
)


async def _review(client: httpx.AsyncClient) -> tuple[str, dict[str, bytes]]:
    document_ids = []
    for note in NOTES:
        ingested = await client.post("/ingest/text", json=note)
        document_ids.append(ingested.raise_for_status().json()["document_id"])
    request = {"query": QUESTION, "document_ids": document_ids, "min_evidence_documents": 2}
    preview = await client.post("/retrieve", json=request)
    prepared = preview.raise_for_status().json()

    one_note = {**request, "document_ids": document_ids[:1]}
    blocked = (await client.post("/query", json=one_note)).raise_for_status().json()["result"]
    events = await client.get(f"/runs/{blocked['run_id']}/events")
    history = events.raise_for_status().json()
    diagnostic = history[-1]["payload"]["payload"]
    generations = sum(event["event_type"] == "generation_record" for event in history)
    if (
        blocked["state"] != "ERROR"
        or blocked["answer"] is not None
        or diagnostic.get("code") != "insufficient_evidence_documents"
        or generations
    ):
        raise RuntimeError("The one-note control did not stop at the evidence gate.")

    result = (await client.post("/query", json=request)).raise_for_status().json()["result"]
    if result["state"] != "DONE":
        raise RuntimeError(f"Two-note query failed: {result['error']}")
    export_path = f"/runs/{result['run_id']}/export"
    export = await client.get(export_path)
    reader = (await client.get(export_path, params={"format": "html"})).raise_for_status()
    bundle = export.raise_for_status().json()
    if (
        bundle["generation"]["provider"] != "fake"
        or bundle["snapshot"]["sources"] != prepared["sources"]
        or bundle["snapshot"]["context_sha256"] != prepared["context_sha256"]
    ):
        raise RuntimeError("The fake generation did not use the previewed evidence.")

    plan = prepared["plan"]
    tasks = ", ".join(task["task_id"] for task in plan["tasks"])
    gate = diagnostic["evidence_assessment"]
    transitions = [e["payload"] for e in bundle["events"] if e["event_type"] == "state_transition"]
    states = [transitions[0]["from_state"], *(event["to_state"] for event in transitions)]
    transcript = "\n".join(
        [
            f"Question: {bundle['query']}",
            f"Plan: {plan['observation']['intent']} ({tasks})",
            "Retrieved from the two original teaching notes:",
            *(
                f"  {source['rank']}. [{source['chunk']['chunk_id']}] {source['chunk']['text']}"
                for source in prepared["sources"]
            ),
            f"One-note control: {blocked['state']} ({diagnostic['code']}; "
            f"{gate['observed_documents']}/{gate['required_documents']} documents; "
            f"{generations} generation records)",
            f"Two-note run: {' -> '.join(states)}",
            f"Placeholder ({bundle['generation']['provider']}): {bundle['answer']['answer']}",
            f"Preview and frozen context SHA-256: {prepared['context_sha256']}",
        ]
    )
    return transcript, {
        "preview.json": preview.content,
        "one-note-events.json": events.content,
        "evidence.json": export.content,
        "reader.html": reader.content,
    }


def run_demo(output_dir: Path) -> str:
    """Use a fresh directory, local SQLite and explicit settings, never an ambient corpus."""
    output_dir.mkdir(parents=True, exist_ok=False)
    app = create_app(offline_settings(output_dir / "corpus.sqlite3"))

    async def capture() -> tuple[str, dict[str, bytes]]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://demo.local", trust_env=False
        ) as client:
            return await _review(client)

    transcript, artifacts = asyncio.run(capture())
    for name, content in artifacts.items():
        (output_dir / name).write_bytes(content)
    return transcript


def main() -> None:
    """Run the showcase without starting a service or consulting ambient credentials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("exoplanet-demo"))
    args = parser.parse_args()
    try:
        print(run_demo(args.output_dir))
    except FileExistsError:
        parser.exit(2, "Choose a new --output-dir; the demo will not reuse a directory.\n")


if __name__ == "__main__":
    main()

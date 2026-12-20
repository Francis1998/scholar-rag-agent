"""Run a synthetic second look through the real collection, comparison and decision pages."""

import argparse
import json
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.application import create_app
from api.dependencies import AppContainer
from retrieval.models import Document
from scripts.create_evidence_gif import render_panels
from scripts.demo_corpus_explorer import _no_work, browsing_guards
from scripts.demo_evidence_export import offline_settings
from scripts.demo_passage_search import SearchPage
from storage.screening_recheck import ExclusionRecheck, recheck_exclusions

PAPERS = (
    ("clay", "Mapping Martian clay", "Infrared mineral spectra", "exclude"),
    ("transits", "Planet transit catalog", "Light curves and transit timing", "include"),
    ("timing", "Transit timing survey", "Planet light curves and orbital periods", "exclude"),
    ("pending", "Stellar rotation", "Star spot survey", "unsure"),
)


def run_demo(output_dir: Path) -> str:
    """Write a measured transcript and its GIF to a fresh directory, never a user database."""
    output_dir.mkdir(parents=True, exist_ok=False)
    with (
        TemporaryDirectory(prefix="scholar-recheck-") as temporary,
        patch.object(socket, "create_connection", side_effect=_no_work),
        patch.object(socket.socket, "connect", side_effect=_no_work),
    ):
        database = Path(temporary) / "synthetic.sqlite3"
        app = create_app(offline_settings(database))
        container: AppContainer = app.state.container
        container.document_store.add_documents(
            [
                Document(document_id=key, title=title, text=text, source="synthetic:recheck")
                for key, title, text, _ in PAPERS
            ],
            [],
        )
        collection = container.paper_collections.create(
            name="Synthetic transit survey", document_ids=[row[0] for row in PAPERS]
        )
        identifier = collection.collection_id
        with TestClient(app) as client, browsing_guards(container):
            for key, _, _, decision in PAPERS:
                client.put(
                    f"/collections/{identifier}/screening/{key}",
                    json={
                        "collection_revision": 1,
                        "expected_decision_revision": 0,
                        "decision": decision,
                        "reason": "First pass by the synthetic reviewer.",
                    },
                ).raise_for_status()

            def page(url: str) -> SearchPage:
                response = client.get(url)
                response.raise_for_status()
                return SearchPage(response.text)

            before = database.read_bytes()
            detail = page(f"/explore/collection?collection_id={identifier}&collection_revision=1")
            html = client.get(detail.links["recheck-exclusions"])
            html.raise_for_status()
            queue = SearchPage(html.text)
            response = client.get(queue.links["exclusions-json"])
            response.raise_for_status()
            result = ExclusionRecheck.model_validate_json(response.content)
            top, other = result.items
            form = page(queue.links["review-exclusion-1"])
            comparison = page(queue.links["read-inclusion-1"])
            selected = json.loads(form.form_values["selection"])["document_id"]
            if (
                top.match is None
                or top.similarity is None
                or comparison.documents != [top.match.document_id]
                or queue.documents != [top.document_id, other.document_id]
                or selected != top.document_id
                or form.form_values["decision"] != ""
                or result
                != recheck_exclusions(container.paper_screening, identifier, collection_revision=1)
                or database.read_bytes() != before
            ):
                raise RuntimeError("The comparison, form handoff or read-only check failed.")
            (output_dir / "recheck.json").write_bytes(response.content)
            (output_dir / "recheck.html").write_bytes(html.content)

            # The simulated reviewer chooses a new label explicitly, independently of the score.
            saved = client.post(
                form.form_action,
                headers={"origin": "http://testserver"},
                data={
                    **form.form_values,
                    "decision": "unsure",
                    "reason": "Synthetic reviewer requests a second reading of the timing survey.",
                },
                follow_redirects=False,
            )
            if saved.status_code != 303:
                raise RuntimeError(f"Unexpected screening submission status: {saved.status_code}")
            confirmed = page(saved.headers["location"])
            remaining = page(confirmed.links["recheck-exclusions"])
            history = container.paper_screening.list_history(
                identifier, selected, collection_revision=1
            )
            if remaining.documents != [other.document_id] or history.current_status != "unsure":
                raise RuntimeError("The refreshed queue disagrees with decision history.")

    panels = [
        "1. Start with existing human decisions\n"
        f"{collection.name}: {len(detail.documents)} papers, revision {collection.revision}.\n"
        f"Saved order: {', '.join(detail.documents)}\n"
        f"Include: {result.counts.include}    Exclude: {result.counts.exclude}    "
        f"Unsure: {result.counts.unsure}\n"
        "Open Recheck exclusions against included papers.\n"
        "The existing labels are synthetic, not predictions.",
        "2. Compare excluded papers with current inclusions\n"
        f"GET .../screening-priority/exclusions -> HTTP {response.status_code}\n"
        f"First: {top.title} ({top.document_id})\n"
        f"Closest inclusion: {top.match.title} ({top.match.document_id})\n"
        f"Cosine similarity: {top.similarity:.4f}    Shared: {', '.join(top.shared_terms)}\n"
        f"Next: {other.title} ({other.document_id}), similarity {other.similarity}\n"
        "Shared words do not establish eligibility.",
        "3. Read the pair before revising a label\n"
        f"Browser order: {', '.join(queue.documents)}. JSON and Python agree.\n"
        f"Opened inclusion: {comparison.documents[0]}. Review form: {selected}.\n"
        f"Decision revision: {form.form_values['expected_decision_revision']}. "
        f"Blank decision: {form.form_values['decision'] == ''}.\n"
        "Database bytes unchanged by the reads. No decision made.",
        "4. Only the explicit human form changes history\n"
        f"Simulated review: POST {form.form_action} -> HTTP {saved.status_code}\n"
        f"{selected}, oldest first: "
        + " -> ".join(f"v{r.revision} {r.decision}" for r in reversed(history.items))
        + f"\nExclusions after refresh: {', '.join(remaining.documents)}\n"
        "A paper marked unsure still needs human review.",
    ]
    transcript = "\n\n".join(panels) + "\n"
    (output_dir / "screening-recheck.txt").write_text(transcript, encoding="utf-8")
    render_panels(panels, output_dir / "screening-recheck.gif", banner="SCHOLAR RAG / SECOND LOOK")
    return transcript


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    print(run_demo(parser.parse_args().output_dir), end="")

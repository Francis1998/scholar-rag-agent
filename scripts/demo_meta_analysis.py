"""Pool the 13 BCG vaccine trials offline: quoted counts -> meta-analysis -> forest plot.

The counts are the published ``dat.bcg`` table (Colditz et al. 1994), distributed with the R
packages metadat and metafor. Each paper in the temporary database is one synthetic sentence
that states its trial's published counts, so the extraction step has something to quote. The
pooled numbers are compared with metafor's own documented output. No network or model is used.

    PYTHONPATH=src:. python scripts/demo_meta_analysis.py --output-dir meta-analysis-demo
"""

import argparse
import json
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
from urllib.parse import quote

import httpx
from fastapi.testclient import TestClient

from agent.evidence import text_digest
from api.application import create_app
from api.dependencies import AppContainer
from retrieval.models import Document
from scripts.demo_evidence_export import offline_settings
from storage.paper_screening import ScreeningSubmission

PANEL_TITLES = (
    "1. Counts extracted with verified quotes",
    "2. Pooled result, compared with metafor's documentation",
    "3. The same data under other methods",
    "4. What it refuses or leaves out",
)
# trial, author, year, tpos, tneg, cpos, cneg: https://wviechtb.github.io/metadat/reference/dat.bcg.html
BCG = (
    (1, "Aronson", 1948, 4, 119, 11, 128),
    (2, "Ferguson & Simes", 1949, 6, 300, 29, 274),
    (3, "Rosenthal et al", 1960, 3, 228, 11, 209),
    (4, "Hart & Sutherland", 1977, 62, 13536, 248, 12619),
    (5, "Frimodt-Moller et al", 1973, 33, 5036, 47, 5761),
    (6, "Stein & Aronson", 1953, 180, 1361, 372, 1079),
    (7, "Vandiviere et al", 1973, 8, 2537, 10, 619),
    (8, "TPT Madras", 1980, 505, 87886, 499, 87892),
    (9, "Coetzee & Berjak", 1968, 29, 7470, 45, 7232),
    (10, "Rosenthal et al", 1961, 17, 1699, 65, 1600),
    (11, "Comstock et al", 1974, 186, 50448, 141, 27197),
    (12, "Comstock & Webster", 1969, 5, 2493, 3, 2338),
    (13, "Comstock et al", 1976, 27, 16886, 29, 17825),
)
# metafor's printed REML output for these data, on the page above.
METAFOR = {"rr": "0.4894 [0.3441, 0.6962]", "tau2": "0.3132", "q": "152.2330"}
FIELDS = {
    "events_treatment": "tb_vaccinated",
    "total_treatment": "n_vaccinated",
    "events_control": "tb_control",
    "total_control": "n_control",
}
FORM = {
    "name": "BCG trial counts",
    "changed_by": "lead",
    "expected_version": 0,
    "fields": [
        {"key": key, "label": label, "type": "integer", "required": True, "unit": "participants"}
        for key, label in (
            ("tb_vaccinated", "Tuberculosis cases, vaccinated"),
            ("n_vaccinated", "Participants, vaccinated"),
            ("tb_control", "Tuberculosis cases, not vaccinated"),
            ("n_control", "Participants, not vaccinated"),
        )
    ],
}
OPTIONS = {
    "title": "BCG vaccine against tuberculosis (13 trials)",
    "measure": "risk_ratio",
    "treatment_label": "BCG",
    "control_label": "No BCG",
    "left_label": "Fewer cases with BCG",
    "right_label": "More cases with BCG",
}


def _no_work(*args: object, **kwargs: object) -> None:
    raise AssertionError("The meta-analysis demo must stay offline.")


def _sentence(row: tuple[int, str, int, int, int, int, int]) -> str:
    _, _, _, tpos, tneg, cpos, cneg = row
    return (
        f"Tuberculosis occurred in {tpos} of {tpos + tneg} vaccinated participants "
        f"and in {cpos} of {cpos + cneg} unvaccinated participants."
    )


def _values(row: tuple[int, str, int, int, int, int, int], text: str) -> dict[str, Any]:
    _, _, _, tpos, tneg, cpos, cneg = row
    treated = f"{tpos} of {tpos + tneg} vaccinated"
    control = f"{cpos} of {cpos + cneg} unvaccinated"

    def value(number: int, fragment: str) -> dict[str, Any]:
        start = text.index(fragment)
        span = {"start": start, "end": start + len(fragment), "quote": fragment}
        return {"status": "reported", "value": number, "quotes": [span]}

    return {
        "tb_vaccinated": value(tpos, treated),
        "n_vaccinated": value(tpos + tneg, treated),
        "tb_control": value(cpos, control),
        "n_control": value(cpos + cneg, control),
    }


def _ok(response: httpx.Response) -> httpx.Response:
    response.raise_for_status()
    return response


def _seed(client: TestClient, container: AppContainer) -> str:
    texts = {f"bcg-{row[0]:02d}": (row, _sentence(row)) for row in BCG}
    container.document_store.add_documents(
        [
            Document(document_id=key, title=f"{row[1]} {row[2]}", text=text, source="demo:dat.bcg")
            for key, (row, text) in texts.items()
        ],
        [],
    )
    collection = container.paper_collections.create(name="BCG trials", document_ids=list(texts))
    base = f"/collections/{collection.collection_id}/extraction"
    _ok(client.put(f"{base}/form", json=FORM))
    for key, (row, text) in texts.items():
        container.paper_screening.submit(
            collection.collection_id,
            key,
            ScreeningSubmission(
                collection_revision=1,
                expected_decision_revision=0,
                decision="include",
                reason="Randomised or controlled BCG trial.",
            ),
        )
        _ok(
            client.put(
                f"{base}/records/{quote(key, safe='')}",
                json={
                    "extractor": "alice",
                    "form_version": 1,
                    "expected_revision": 0,
                    "source_text_sha256": text_digest(text),
                    "status": "complete",
                    "values": _values(row, text),
                },
            )
        )
    return collection.collection_id


def _shown(result: dict[str, Any], key: str = "pooled") -> str:
    item = result[key]
    return f"{item['estimate']:.4f} [{item['ci_low']:.4f}, {item['ci_high']:.4f}]"


def run_demo(output_dir: Path) -> str:
    """Save the real responses and a transcript in a new directory."""
    output_dir.mkdir(parents=True, exist_ok=False)
    with (
        TemporaryDirectory(prefix="scholar-meta-analysis-") as temporary,
        patch.object(socket, "create_connection", side_effect=_no_work),
        patch.object(socket.socket, "connect", side_effect=_no_work),
    ):
        app = create_app(offline_settings(Path(temporary) / "demo.sqlite3"))
        with TestClient(app) as client:
            collection_id = _seed(client, app.state.container)
            url = f"/collections/{collection_id}/meta-analysis"
            body = {**OPTIONS, "collection_revision": 1, "fields": FIELDS}
            response = _ok(client.post(url, json=body))
            result = response.json()
            (output_dir / "result.json").write_bytes(response.content)
            svg = _ok(client.post(url, params={"format": "svg"}, json=body))
            (output_dir / "forest-plot.svg").write_bytes(svg.content)
            table = _ok(client.post(url, params={"format": "csv"}, json=body))
            (output_dir / "result.csv").write_bytes(table.content)

            studies = [
                {
                    "label": f"{author} {year}",
                    "counts": {
                        "events_treatment": tpos,
                        "total_treatment": tpos + tneg,
                        "events_control": cpos,
                        "total_control": cpos + cneg,
                    },
                }
                for _, author, year, tpos, tneg, cpos, cneg in BCG
            ]
            supplied = {**OPTIONS, "studies": studies}
            request_text = json.dumps(supplied, indent=2) + "\n"
            (output_dir / "request.json").write_text(request_text, encoding="utf-8")

            def pooled(**changes: object) -> dict[str, Any]:
                answer = _ok(client.post("/meta-analysis", json={**supplied, **changes}))
                value: dict[str, Any] = answer.json()
                return value

            direct = pooled()
            fixed = pooled(model="fixed")
            moment = pooled(tau2_method="DL")
            hksj = pooled(interval_method="hksj")
            rare = {
                "events_treatment": 0,
                "total_treatment": 50,
                "events_control": 0,
                "total_control": 48,
            }
            double_zero = pooled(studies=[*studies, {"label": "No events", "counts": rare}])
            single = pooled(studies=studies[:1])
            wrong = {**studies[0]["counts"], "events_treatment": 124}  # type: ignore[dict-item]
            impossible = client.post(
                "/meta-analysis",
                json={**supplied, "studies": [{"label": "Typing error", "counts": wrong}]},
            )
            ratio = {"measure": "odds_ratio", "estimate": 0.5, "standard_error": 0.2}
            mixed = client.post(
                "/meta-analysis",
                json={**supplied, "studies": [*studies, {"label": "OR only", "effect": ratio}]},
            )
    if direct["pooled"] != result["pooled"]:
        raise RuntimeError("Extracted and supplied counts must pool identically.")
    first = result["studies"][0]
    evidence = first["evidence"]["inputs"]["events_treatment"]
    spread, limits = result["heterogeneity"], result["prediction_interval"]
    panels = [
        [
            PANEL_TITLES[0],
            "Data: dat.bcg, 13 published trials (Colditz et al. 1994), "
            "one synthetic sentence each.",
            f"POST /collections/.../meta-analysis -> HTTP {response.status_code}, "
            f"{len(result['studies'])} studies, {len(result['excluded'])} excluded",
            f"{first['label']}: events_treatment = {evidence['value']:g}",
            f"  quote [{evidence['quotes'][0]['start']}:{evidence['quotes'][0]['end']}] "
            f'"{evidence["quotes"][0]["quote"]}"',
            f"  RR {first['estimate']:.2f} [{first['ci_low']:.2f}, {first['ci_high']:.2f}], "
            f"weight {first['weight_percent']:.1f}%",
        ],
        [
            PANEL_TITLES[1],
            "Random effects, REML, Wald interval:",
            f"  this run  RR {_shown(result)}   tau2 {spread['tau_squared']:.4f}   "
            f"Q {spread['q']:.4f}",
            f"  metafor   RR {METAFOR['rr']}   tau2 {METAFOR['tau2']}   Q {METAFOR['q']}",
            f"I2 = {spread['i_squared_percent']:.1f}% (from Q), df = {spread['df']}",
            f"95% prediction interval {limits['low']:.2f} to {limits['high']:.2f}: "
            "it includes no effect.",
        ],
        [
            PANEL_TITLES[2],
            f"  random, REML, Wald   RR {_shown(result)}",
            f"  random, DL, Wald     RR {_shown(moment)}",
            f"  random, REML, HKSJ   RR {_shown(hksj)}",
            f"  fixed effect         RR {_shown(fixed)}",
            "The result names the method used. Choosing it is the reviewer's decision.",
        ],
        [
            PANEL_TITLES[3],
            f"0/50 versus 0/48 -> excluded: {double_zero['excluded'][0]['code']}",
            f"One study -> pooled = {json.dumps(single['pooled'])}",
            f"124 events among 123 people -> HTTP {impossible.status_code} "
            f"{impossible.json()['detail']['code']}",
            f"Risk ratios plus an odds ratio -> HTTP {mixed.status_code} "
            f"{mixed.json()['detail']['code']}",
            "Every result repeats that pooling needs comparable studies.",
        ],
    ]
    transcript = "\n\n".join("\n".join(panel) for panel in panels) + "\n"
    (output_dir / "transcript.txt").write_text(transcript, encoding="utf-8")
    return transcript


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(run_demo(args.output_dir), end="")


if __name__ == "__main__":
    main()

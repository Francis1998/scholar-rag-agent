"""Rebuild a Cochrane Handbook Summary of Findings example, then rate the BCG trials, offline.

The first request holds two rows of Handbook Figure 14.1.a (compression stockings on long
flights). The second pools the 13 BCG vaccine trials; its judgements are illustrations, not an
appraisal of those trials. The table is written by the ``scholar-rag-grade`` command.

    PYTHONPATH=src:. python scripts/demo_grade_summary.py --output-dir grade-demo
"""

import argparse
import contextlib
import io
import json
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.application import create_app
from scripts.demo_evidence_export import offline_settings
from scripts.demo_meta_analysis import BCG, OPTIONS, _no_work, _ok
from scripts.grade_summary import main as run_command

PANEL_TITLES = (
    "1. Two rows of Cochrane Handbook Figure 14.1.a",
    "2. The Handbook's worked examples for absolute effects",
    "3. BCG trials: the data disagree, the reviewer decides",
    "4. What it refuses",
)
DOMAINS = ("risk_of_bias", "inconsistency", "indirectness", "imprecision", "publication_bias")
NO_CONCERNS: dict[str, Any] = {domain: {"levels": 0} for domain in DOMAINS}
STOCKINGS: dict[str, Any] = {
    "title": "Compression stockings on long flights",
    "population": "Anyone taking a flight of more than six hours",
    "setting": "International air travel",
    "intervention": "stockings",
    "comparison": "no stockings",
    "outcomes": [
        {
            "name": "Symptomless deep vein thrombosis",
            "study_design": "randomised",
            "downgrades": NO_CONCERNS,
            "effect": {
                "measure": "risk_ratio",
                "estimate": 0.10,
                "ci_low": 0.04,
                "ci_high": 0.26,
                "source": "Cochrane Handbook, Figure 14.1.a",
            },
            "studies": 9,
            "participants": 2637,
            "baseline_risks": [
                {
                    "label": "Low risk population",
                    "risk": 0.010,
                    "source": "Handbook Figure 14.1.a, low risk population",
                }
            ],
        },
        {
            "name": "Superficial vein thrombosis",
            "study_design": "randomised",
            "downgrades": {
                **NO_CONCERNS,
                "imprecision": {
                    "levels": -1,
                    "reason": "The interval includes no difference and a small increase.",
                },
            },
            "effect": {
                "measure": "risk_ratio",
                "estimate": 0.45,
                "ci_low": 0.18,
                "ci_high": 1.13,
                "source": "Cochrane Handbook, Figure 14.1.a",
            },
            "studies": 8,
            "participants": 1804,
            "baseline_risks": [{"risk": 0.013, "source": "Handbook Figure 14.1.a"}],
        },
    ],
}
URL = "/grade/summary-of-findings"


def _example(measure: str, estimate: float) -> dict[str, Any]:
    """A Handbook example without an interval; the limits here only satisfy the schema."""
    outcome = {
        **STOCKINGS["outcomes"][0],
        "effect": {
            "measure": measure,
            "estimate": estimate,
            "ci_low": estimate / 2,
            "ci_high": estimate * 2,
            "source": "Cochrane Handbook 15.4.4",
        },
        "baseline_risks": [{"risk": 0.3, "source": "Cochrane Handbook 15.4.4"}],
    }
    return {**STOCKINGS, "outcomes": [outcome]}


def _bcg(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": "BCG vaccine against tuberculosis",
        "population": "People at risk of tuberculosis",
        "intervention": "BCG",
        "comparison": "no BCG",
        "outcomes": [
            {
                "name": "Tuberculosis",
                "study_design": "randomised",
                "downgrades": NO_CONCERNS,
                "meta_analysis": analysis,
                "baseline_risks": [{"derive": "median_comparator_risk"}],
            }
        ],
    }


def _change(item: dict[str, Any], digits: int = 0) -> str:
    value = item["absolute_effects"][0]["difference_per_1000"]["estimate"]
    return f"{abs(value):.{digits}f} {'fewer' if value < 0 else 'more'} per 1000"


def _command(request: Path, format: str) -> str:
    output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    with contextlib.redirect_stdout(output):
        run_command([str(request), "--format", format])
    output.flush()
    output.buffer.seek(0)
    return output.buffer.read().decode("utf-8")


def run_demo(output_dir: Path) -> str:
    """Save the real outputs and a transcript in a new directory."""
    output_dir.mkdir(parents=True, exist_ok=False)
    request = output_dir / "request.json"
    request.write_text(json.dumps(STOCKINGS, indent=2) + "\n", encoding="utf-8")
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
    with (
        TemporaryDirectory(prefix="scholar-grade-") as temporary,
        patch.object(socket, "create_connection", side_effect=_no_work),
        patch.object(socket.socket, "connect", side_effect=_no_work),
    ):
        for format, name in (
            ("html", "table.html"),
            ("markdown", "table.md"),
            ("csv", "table.csv"),
        ):
            (output_dir / name).write_bytes(_command(request, format).encode("utf-8"))
        table = json.loads(_command(request, "json"))
        app = create_app(offline_settings(Path(temporary) / "demo.sqlite3"))
        with TestClient(app) as client:

            def outcome(body: dict[str, Any]) -> dict[str, Any]:
                value: dict[str, Any] = _ok(client.post(URL, json=body)).json()["outcomes"][0]
                return value

            def refusal(body: dict[str, Any]) -> str:
                answer = client.post(URL, json=body)
                return f"HTTP {answer.status_code} {answer.json()['detail']['code']}"

            ratio = outcome(_example("risk_ratio", 0.92))
            odds = outcome(_example("odds_ratio", 0.73))
            pooled = _ok(client.post("/meta-analysis", json={**OPTIONS, "studies": studies})).json()
            bcg = outcome(_bcg(pooled))
            row = STOCKINGS["outcomes"][1]
            silent = {**row, "downgrades": {**NO_CONCERNS, "imprecision": {"levels": -1}}}
            no_reason = refusal({**STOCKINGS, "outcomes": [silent]})
            typed = refusal({**STOCKINGS, "outcomes": [{**row, "certainty": "high"}]})
            edited = {**pooled, "pooled": {**pooled["pooled"], "ci_high": 0.5}}
            altered = refusal(_bcg(edited))
            doubled = _example("risk_ratio", 2.5)
            doubled["outcomes"][0]["baseline_risks"][0]["risk"] = 0.5
            impossible = outcome(doubled)["absolute_effects"][0]
    if impossible["intervention_per_1000"] is not None:
        raise RuntimeError("A risk above 1000 per 1000 must not be reported.")

    def shown(item: dict[str, Any]) -> str:
        risk = item["absolute_effects"][0]["intervention_per_1000"]
        return (
            f"{risk['estimate']:.0f} per 1000 ({risk['ci_low']:.0f} to {risk['ci_high']:.0f}), "
            f"{item['certainty']}"
        )

    first, second = table["outcomes"]
    prompts = [item for item in bcg["suggestions"] if item["differs"]]
    panels = [
        [
            PANEL_TITLES[0],
            "$ scholar-rag-grade request.json --format html > table.html",
            "Symptomless DVT, RR 0.10 (0.04 to 0.26), baseline 10 per 1000",
            f"  this run  {shown(first)}",
            "  Handbook  1 per 1000 (0 to 3), high",
            "Superficial vein thrombosis, RR 0.45 (0.18 to 1.13), baseline 13 per 1000",
            f"  this run  {shown(second)}",
            "  Handbook  6 per 1000 (2 to 15), moderate",
        ],
        [
            PANEL_TITLES[1],
            "Section 15.4.4.2: risk ratio 0.92, baseline 300 per 1000",
            f"  this run  {_change(ratio)}     Handbook  24 fewer per 1000",
            "Section 15.4.4.3: odds ratio 0.73, baseline 300 per 1000",
            f"  this run  {_change(odds)}     Handbook  62 fewer per 1000",
            "Unrounded values are in the JSON and CSV output.",
        ],
        [
            PANEL_TITLES[2],
            "The reviewer's (illustrative) judgements: no concern in any domain.",
            *(f"  {item['observation']}".replace("\u00b2", "2") for item in prompts),
            f"  Both differ from the judgement for {prompts[0]['domain']}.",
            f"Certainty stays {bcg['certainty']}: the tool shows this and changes nothing.",
            f"Median baseline risk {bcg['absolute_effects'][0]['comparator_per_1000']:.0f} per "
            f"1000 -> {_change(bcg)} with BCG",
        ],
        [
            PANEL_TITLES[3],
            f"Imprecision -1 without a reason -> {no_reason}",
            f'"certainty": "high" typed in -> {typed}',
            f"Pooled interval edited by hand -> {altered}",
            "Risk ratio 2.5 at a baseline of 500 per 1000 -> no absolute effect, with a note",
            "Every table states that the ratings are not an automatic GRADE assessment.",
        ],
    ]
    if len(prompts) != 2 or {item["domain"] for item in prompts} != {"inconsistency"}:
        raise RuntimeError("The transcript describes two prompts about inconsistency.")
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

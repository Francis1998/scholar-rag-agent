"""Ask how fragile a pooled result is, offline, with two published data sets.

The magnesium trials (Egger, Davey Smith and Altman 2001, ``dat.egger2001``) and the BCG vaccine
trials (Colditz et al. 1994, ``dat.bcg``) are distributed with the R packages metadat and
metafor. The numbers are compared with output printed in metafor's documentation. No network or
model is used.

    PYTHONPATH=src:. python scripts/demo_meta_sensitivity.py --output-dir meta-sensitivity-demo
"""

import argparse
import json
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.application import create_app
from scripts.demo_evidence_export import offline_settings
from scripts.demo_meta_analysis import BCG, _no_work, _ok

PANEL_TITLES = (
    "1. One trial decides this result",
    "2. Leave-one-out, compared with metafor's documentation",
    "3. Egger's test, compared with metafor's documentation",
    "4. What it refuses or warns about",
)
# trial, year, deaths and patients with magnesium, deaths and patients with control:
# https://wviechtb.github.io/metadat/reference/dat.egger2001.html
MAGNESIUM = (
    ("Morton", 1984, 1, 40, 2, 36),
    ("Rasmussen", 1986, 9, 135, 23, 135),
    ("Smith", 1986, 2, 200, 7, 200),
    ("Abraham", 1987, 1, 48, 1, 46),
    ("Feldstedt", 1988, 10, 150, 8, 148),
    ("Shechter", 1989, 1, 59, 9, 56),
    ("Ceremuzynski", 1989, 1, 25, 3, 23),
    ("Bertschat", 1989, 0, 22, 1, 21),
    ("Singh", 1990, 6, 76, 11, 75),
    ("Pereira", 1990, 1, 27, 7, 27),
    ("Shechter", 1991, 2, 89, 12, 80),
    ("Golf", 1991, 5, 23, 13, 33),
    ("Thogersen", 1991, 4, 130, 8, 122),
    ("LIMIT-2", 1992, 90, 1159, 118, 1157),
    ("Shechter", 1995, 4, 107, 17, 108),
    ("ISIS-4", 1995, 2216, 29011, 2103, 29039),
)
# leave1out(res, transf=exp): https://wviechtb.github.io/metafor/reference/leave1out.html
METAFOR_WITHOUT = {
    "Hart & Sutherland 1977": "0.5334 [0.3774, 0.7541]  tau2 0.2628  Q  96.5626",
    "TPT Madras 1980": "0.4517 [0.3175, 0.6426]  tau2 0.2732  Q  67.9858",
}
# regtest(res, model="lm"): https://wviechtb.github.io/metafor/reference/regtest.html (magnesium)
# and https://cran.r-project.org/web/packages/metafor/vignettes/metafor.pdf, page 30 (BCG).
METAFOR_EGGER = {
    "magnesium": "t = -3.1783, df = 13, p = 0.0073",
    "bcg": "t = -1.4013, df = 11, p = 0.1887",
}

_EQUAL = {"measure": "odds_ratio", "standard_error": 0.2}


def _study(label: str, a: int, n1: int, c: int, n2: int) -> dict[str, Any]:
    return {
        "label": label,
        "counts": {
            "events_treatment": a,
            "total_treatment": n1,
            "events_control": c,
            "total_control": n2,
        },
    }


def _ratio(pooled: dict[str, Any], digits: int = 2) -> str:
    return (
        f"{pooled['estimate']:.{digits}f} "
        f"[{pooled['ci_low']:.{digits}f}, {pooled['ci_high']:.{digits}f}]"
    )


def _egger(result: dict[str, Any]) -> str:
    test = result["sensitivity"]["egger_test"]
    return f"t = {test['statistic']:.4f}, df = {test['df']}, p = {test['p_value']:.4f}"


def _changes(row: dict[str, Any]) -> bool:
    return bool(row["changes_interval_conclusion"] or row["changes_direction"])


def run_demo(output_dir: Path) -> str:
    """Save the real responses and a transcript in a new directory."""
    output_dir.mkdir(parents=True, exist_ok=False)
    magnesium = [_study(f"{name} {year}", *numbers) for name, year, *numbers in MAGNESIUM]
    bcg = [
        _study(f"{name} {year}", tpos, tpos + tneg, cpos, cpos + cneg)
        for _, name, year, tpos, tneg, cpos, cneg in BCG
    ]
    request = {
        "title": "Intravenous magnesium after a heart attack: deaths in 16 trials",
        "measure": "odds_ratio",
        "model": "fixed",
        "treatment_label": "Magnesium",
        "control_label": "Control",
        "sensitivity": True,
        "studies": magnesium,
    }
    (output_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    with (
        TemporaryDirectory(prefix="scholar-meta-sensitivity-") as temporary,
        patch.object(socket, "create_connection", side_effect=_no_work),
        patch.object(socket.socket, "connect", side_effect=_no_work),
        TestClient(create_app(offline_settings(Path(temporary) / "demo.sqlite3"))) as client,
    ):
        response = _ok(client.post("/meta-analysis", json=request))
        (output_dir / "result.json").write_bytes(response.content)
        for name, filename in (("funnel", "funnel-plot.svg"), ("csv", "result.csv")):
            answer = _ok(client.post("/meta-analysis", params={"format": name}, json=request))
            (output_dir / filename).write_bytes(answer.content)

        def ask(**changes: object) -> dict[str, Any]:
            value: dict[str, Any] = _ok(
                client.post("/meta-analysis", json={**request, **changes})
            ).json()
            return value

        vaccine = ask(studies=bcg, measure="risk_ratio", model="random")
        mixed = ask(model="random")
        small = ask(studies=magnesium[:15], model="random")
        two = ask(studies=magnesium[:2])
        few = ask(studies=magnesium[:5])
        equal = [
            {"label": f"Study {n}", "effect": {**_EQUAL, "estimate": estimate}}
            for n, estimate in enumerate((0.8, 0.9, 1.1), start=1)
        ]
        same_size = ask(studies=equal)
        lone = client.post(
            "/meta-analysis",
            params={"format": "funnel"},
            json={**request, "studies": magnesium[:1]},
        )
    result = response.json()
    rows = result["sensitivity"]["leave_one_out"]
    last = rows[-1]
    if [row["label"] for row in rows if _changes(row)] != ["ISIS-4 1995"]:
        raise RuntimeError("Only ISIS-4 may change the conclusion of the fixed-effect analysis.")
    without = {row["label"]: row for row in vaccine["sensitivity"]["leave_one_out"]}
    comparison = []
    for label, printed in METAFOR_WITHOUT.items():
        spread = without[label]["heterogeneity"]
        comparison += [
            f"without {label}",
            f"  this run  RR {_ratio(without[label]['pooled'], 4)}  "
            f"tau2 {spread['tau_squared']:.4f}  Q {spread['q']:8.4f}",
            f"  metafor   RR {printed}",
        ]
    cautions = few["sensitivity"]["cautions"]
    panels = [
        [
            PANEL_TITLES[0],
            f'POST /meta-analysis with "sensitivity": true -> HTTP {response.status_code}, '
            f"{len(result['studies'])} trials",
            f"fixed effect, all 16 trials: OR {_ratio(result['pooled'])}",
            f"fixed effect, without {last['label']}: OR {_ratio(last['pooled'])}",
            f"  changes_interval_conclusion = {json.dumps(last['changes_interval_conclusion'])}, "
            f"changes_direction = {json.dumps(last['changes_direction'])}",
            f"fixed effect, without any other single trial: no change ({len(rows) - 1} re-fits)",
            f"random effects, all 16 trials: OR {_ratio(mixed['pooled'])}, "
            f"{sum(_changes(row) for row in mixed['sensitivity']['leave_one_out'])} trials "
            "change it",
        ],
        [PANEL_TITLES[1], "BCG vaccine, 13 trials, random effects, REML:", *comparison],
        [
            PANEL_TITLES[2],
            "15 magnesium trials without ISIS-4:",
            f"  this run  {_egger(small)}",
            f"  metafor   {METAFOR_EGGER['magnesium']}",
            "13 BCG trials:",
            f"  this run  {_egger(vaccine)}",
            f"  metafor   {METAFOR_EGGER['bcg']}",
            "The result lists the possible causes of asymmetry; it does not choose one.",
        ],
        [
            PANEL_TITLES[3],
            f"2 trials: leave_one_out = {json.dumps(two['sensitivity']['leave_one_out'])}, "
            f"egger_test = {json.dumps(two['sensitivity']['egger_test'])}, with a reason",
            f"5 trials: {next(text for text in cautions if text.startswith('Fewer'))}",
            f"Equal standard errors: {same_size['sensitivity']['egger_note']}",
            f"Funnel plot of 1 trial -> HTTP {lone.status_code} {lone.json()['detail']['code']}",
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

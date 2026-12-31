"""Meta-analysis requests: validation, exclusions, extracted values, SVG and CSV output."""

import csv
import io
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from agent.evidence import text_digest
from api.application import create_app
from config import Settings
from retrieval.models import Document
from storage import meta_analysis
from storage.meta_analysis import (
    COMPARABILITY_CAUTION,
    MetaAnalysisRequest,
    MetaAnalysisResult,
    analyze_studies,
)
from storage.meta_render import format_interval, render_csv, render_svg
from storage.paper_collections import CollectionError
from storage.paper_screening import ScreeningSubmission

SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(Settings(_env_file=None, database_path=str(tmp_path / "test.db")))
    with TestClient(app) as test_client:
        yield test_client


def counts(label: str, a: int, n1: int, c: int, n2: int) -> dict[str, Any]:
    return {
        "label": label,
        "counts": {
            "events_treatment": a,
            "total_treatment": n1,
            "events_control": c,
            "total_control": n2,
        },
    }


def means(label: str, *numbers: float) -> dict[str, Any]:
    names = ("mean_treatment", "sd_treatment", "total_treatment")
    names += ("mean_control", "sd_control", "total_control")
    return {"label": label, "continuous": dict(zip(names, numbers, strict=True))}


def effect(label: str, estimate: float, measure: str = "risk_ratio", **rest: float) -> dict:
    return {"label": label, "effect": {"measure": measure, "estimate": estimate, **rest}}


def analyze(studies: list[dict[str, Any]], **options: object) -> MetaAnalysisResult:
    payload = {"measure": "risk_ratio", **options, "studies": studies}
    return analyze_studies(MetaAnalysisRequest.model_validate_json(json.dumps(payload)))


def _parse(picture: str) -> ElementTree.Element:
    return ElementTree.fromstring(picture)  # noqa: S314


TWO = [counts("A", 4, 123, 11, 139), counts("B", 6, 306, 29, 303)]


def test_zero_cells_match_metafor_with_double_zero_study_dropped() -> None:
    # https://wviechtb.github.io/metadat/reference/dat.nielweise2007.html:
    # rma(measure="OR", ..., drop00=TRUE), k = 17, REML; predict(res, transf=exp).
    rows = (
        ("Bach", 0, 116, 3, 117),
        ("George", 1, 44, 3, 35),
        ("Maki", 2, 208, 9, 195),
        ("Raad", 0, 130, 7, 136),
        ("Heard", 5, 151, 6, 157),
        ("Collin", 1, 98, 4, 139),
        ("Hannan", 1, 174, 3, 177),
        ("Marik", 1, 74, 2, 39),
        ("Pierce", 1, 97, 19, 103),
        ("Sheng", 1, 113, 2, 122),
        ("Chatzinikolaou", 0, 66, 7, 64),
        ("Corral", 0, 70, 1, 58),
        ("Brun-Buisson", 3, 188, 5, 175),
        ("Leon", 6, 187, 11, 180),
        ("Yucel", 0, 118, 0, 105),
        ("Moretti", 0, 252, 1, 262),
        ("Rupp", 1, 345, 3, 362),
        ("Osma", 4, 64, 1, 69),
    )
    result = analyze([counts(*row) for row in rows], measure="odds_ratio")
    assert [(item.label, item.code) for item in result.excluded] == [
        ("Yucel", "no_events_in_either_arm")
    ]
    assert len(result.studies) == 17
    corrected = {study.label for study in result.studies if study.continuity_corrected}
    assert corrected == {"Bach", "Raad", "Chatzinikolaou", "Corral", "Moretti"}
    assert result.pooled is not None and result.heterogeneity is not None
    pooled, spread = result.pooled, result.heterogeneity
    assert pooled.analysis_effect == pytest.approx(-0.980, abs=5.1e-4)
    assert pooled.standard_error == pytest.approx(0.243, abs=5.1e-4)
    assert (pooled.estimate, pooled.ci_low, pooled.ci_high) == pytest.approx(
        (0.38, 0.23, 0.60), abs=5.1e-3
    )
    assert spread.tau_squared == pytest.approx(0.036, abs=5.1e-4)
    assert (spread.q, spread.p_value) == pytest.approx((15.812, 0.466), abs=5.1e-4)
    assert any("events are rare" in caution for caution in result.cautions)
    assert any("1 of 18 studies" in caution for caution in result.cautions)


@pytest.mark.parametrize("measure", ["risk_ratio", "odds_ratio"])
def test_uninformative_tables_are_excluded_with_a_reason(measure: str) -> None:
    result = analyze(
        [*TWO, counts("None", 0, 50, 0, 48), counts("All", 20, 20, 31, 31)], measure=measure
    )
    assert [item.code for item in result.excluded] == [
        "no_events_in_either_arm",
        "all_events_in_both_arms",
    ]
    assert all(item.reason and item.data is not None for item in result.excluded)
    assert result.pooled == analyze(TWO, measure=measure).pooled


def test_risk_difference_keeps_double_zero_studies_and_its_raw_estimate() -> None:
    result = analyze(
        [*TWO, counts("None", 0, 50, 0, 48), counts("One zero", 0, 50, 5, 48)],
        measure="risk_difference",
    )
    none, one = result.studies[2:]
    assert not result.excluded
    assert none.estimate == 0.0 and none.standard_error > 0 and none.continuity_corrected
    assert one.estimate == pytest.approx(-5 / 48) and not one.continuity_corrected


def test_one_or_no_estimable_study_is_never_presented_as_pooled() -> None:
    single = analyze([TWO[0], counts("None", 0, 5, 0, 5)])
    assert single.pooled is single.heterogeneity is single.prediction_interval is None
    assert single.pooling_note is not None and "nothing was pooled" in single.pooling_note
    assert single.studies[0].weight_percent is None
    empty = analyze([counts("None", 0, 5, 0, 5)])
    assert empty.pooled is None and not empty.studies
    for result in (single, empty):
        picture = render_svg(result)
        _parse(picture)
        assert 'class="pooled"' not in picture and result.pooling_note in picture
        assert "'not_pooled" in render_csv(result) and "'pooled" not in render_csv(result)


def test_prediction_interval_needs_random_effects_and_three_studies() -> None:
    three = [*TWO, counts("C", 62, 13598, 248, 12867)]
    assert analyze(TWO).prediction_interval is None
    fixed = analyze(three, model="fixed")
    assert fixed.prediction_interval is None and fixed.prediction_note
    assert fixed.heterogeneity is not None and fixed.heterogeneity.tau_squared is None
    result = analyze(three)
    assert result.prediction_interval is not None and result.pooled is not None
    assert result.prediction_interval.df == 2
    assert result.prediction_interval.low < result.pooled.ci_low


def test_supplied_interval_and_standard_error_agree_on_the_log_scale() -> None:
    # The fourth BCG trial: log RR -1.4416, variance 0.0200 (metadat dat.bcg page).
    raw = analyze([counts("Hart", 62, 13598, 248, 12867)]).studies[0]
    by_error = analyze([effect("Hart", raw.estimate, standard_error=raw.standard_error)])
    by_limits = analyze([effect("Hart", raw.estimate, ci_low=raw.ci_low, ci_high=raw.ci_high)])
    for result in (by_error, by_limits):
        assert result.studies[0].analysis_effect == pytest.approx(-1.4416, abs=5e-5)
        assert result.studies[0].standard_error == pytest.approx(raw.standard_error, rel=1e-9)
    lopsided = analyze([effect("Typo", 0.9, ci_low=0.2, ci_high=1.0)]).studies[0]
    assert any("not near the middle" in note for note in lopsided.notes)
    half = {"ci_low": 0.5, "ci_high": 2.0, "confidence_level": 0.5}
    narrow = analyze([effect("50%", 1.0, **half)]).studies[0]
    assert narrow.ci_low < 0.2 and narrow.ci_high > 5


def test_cautions_name_duplicate_labels_mixed_sources_and_probable_standard_errors() -> None:
    result = analyze([TWO[0], effect("A", 0.5, standard_error=0.2)])
    assert result.cautions[0] == COMPARABILITY_CAUTION
    text = " ".join(result.cautions)
    assert "labels repeat" in text and "adjusted versus unadjusted" in text
    large = analyze([means("SE?", 10, 1, 50, 5, 1, 50)], measure="standardized_mean_difference")
    assert "SDs, not standard errors" in large.studies[0].notes[0]


@pytest.mark.parametrize(
    "study",
    [
        counts("Bad", 124, 123, 11, 139),
        counts("Bad", -1, 123, 11, 139),
        counts("Bad", 0, 0, 1, 10),
        {**counts("Bad", 1, 10, 1, 10), "effect": effect("x", 1.0, standard_error=1.0)["effect"]},
        {"label": "Bad"},
        means("Bad", 1.0, -2.0, 10, 1.0, 2.0, 10),
        means("Bad", 1.0, 0.0, 10, 1.0, 2.0, 10),
        means("Bad", 1.0, 2.0, 1, 1.0, 2.0, 10),
        means("Bad", float("nan"), 2.0, 10, 1.0, 2.0, 10),
        effect("Bad", float("inf"), standard_error=0.1),
        effect("Bad", 0.5, standard_error=0.0),
        effect("Bad", 0.5),
        effect("Bad", 0.5, ci_low=0.4),
        effect("Bad", 0.5, standard_error=0.1, ci_low=0.4, ci_high=0.6),
        effect("Bad", 0.5, ci_low=0.6, ci_high=0.9),
        effect("Bad", 0.5, ci_low=-0.6, ci_high=0.9),
        effect("Bad", -0.5, standard_error=0.1),
        counts("two\nlines", 1, 10, 1, 10),
        effect("Percent", 20.0, "risk_difference", standard_error=1.0),
        effect("Percent", -1.01, "risk_difference", ci_low=-1.2, ci_high=0.1),
    ],
)
def test_impossible_numbers_are_rejected_without_echoing_them(
    client: TestClient, study: dict[str, Any]
) -> None:
    body = json.dumps({"measure": "risk_ratio", "studies": [TWO[0], study]})
    response = client.post(
        "/meta-analysis", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_meta_analysis_request"
    assert detail["errors"][0]["loc"][:3] == ["body", "studies", "1"]
    assert "input" not in detail["errors"][0]


@pytest.mark.parametrize(
    "other",
    [
        effect("OR", 0.5, "odds_ratio", standard_error=0.2),
        means("MD", 1.0, 2.0, 10, 1.0, 2.0, 10),
    ],
)
def test_mixed_effect_measures_are_rejected(client: TestClient, other: dict[str, Any]) -> None:
    response = client.post(
        "/meta-analysis", json={"measure": "risk_ratio", "studies": [*TWO, other]}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mixed_effect_measures"


def test_hksj_options_and_undefined_width_are_explained() -> None:
    result = analyze(TWO, interval_method="hksj")
    assert result.pooled is not None and (result.pooled.test, result.pooled.df) == ("t", 1)
    same = [effect("A", 0.5, standard_error=0.1), effect("B", 0.5, standard_error=0.2)]
    with pytest.raises(CollectionError, match="no width"):
        analyze(same, interval_method="hksj")
    with pytest.raises(ValueError, match="random-effects"):
        analyze(TWO, model="fixed", interval_method="hksj")


def _numbers(text: str) -> list[float]:
    return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?", text)]


def test_svg_escapes_labels_and_encodes_weight_log_axis_and_diamond() -> None:
    hostile = '<script>alert("x")</script> & \u202e\u8a66\u9a13' + "\u6f22" * 60
    studies = [
        effect("Half", 0.5, standard_error=0.1),
        effect("Double", 2.0, standard_error=0.2),
        effect("Far away", 1.0, standard_error=3.0),
    ]
    with pytest.raises(ValueError, match="control characters"):
        analyze([effect(hostile, 1.0, standard_error=0.4)])
    safe = hostile.replace("\u202e", "")
    result = analyze(
        [*studies, effect(safe, 1.0, standard_error=0.4)], title="A < B & C", model="fixed"
    )
    picture = render_svg(result)
    root = _parse(picture)
    assert "<script" not in picture and "&lt;script&gt;" in picture
    assert root.get("role") == "img"
    ids = {root.find(f"{SVG}title").get("id"), root.find(f"{SVG}desc").get("id")}
    assert ids == set(root.get("aria-labelledby").split())
    description = root.find(f"{SVG}desc").text
    assert safe in description and COMPARABILITY_CAUTION in description
    squares = [item for item in root.iter(f"{SVG}rect") if item.get("class") == "weight"]
    centers = [float(item.get("x")) + float(item.get("width")) / 2 for item in squares]
    null_line = next(item for item in root.iter(f"{SVG}line") if item.get("class") == "no-effect")
    null = float(null_line.get("x1"))
    # A halving and a doubling sit at equal distances from 1 only on a logarithmic axis.
    assert null - centers[0] == pytest.approx(centers[1] - null, abs=0.3)
    # Fixed weights are 1/SE^2, so a doubled SE quarters the area: half the side.
    assert float(squares[1].get("width")) == pytest.approx(
        float(squares[0].get("width")) / 2, abs=0.1
    )
    diamond = next(item for item in root.iter(f"{SVG}path") if item.get("class") == "pooled")
    left, _, middle, _, right, *_ = _numbers(diamond.get("d"))
    assert left < middle < right and centers[0] < middle < null
    # The third interval (0.003 to 358) leaves the axis and is marked with two arrowheads.
    row = list(root.iter(f"{SVG}g"))[2]
    assert len(row.findall(f"{SVG}path")) == 2


def test_an_interval_too_narrow_for_its_estimate_is_refused() -> None:
    # Near 1e12 neighbouring floating-point numbers are 1.2e-4 apart, so 1e12 +/- 2e-9 is 1e12.
    precise = effect("A", 1e12, "mean_difference", standard_error=1e-9)
    ordinary = effect("B", 1e12, "mean_difference", standard_error=1e3)
    for studies in ([precise], [precise, precise], [ordinary, precise]):
        with pytest.raises(CollectionError, match="too precise"):
            analyze(studies, measure="mean_difference", model="fixed")
    kept = analyze([ordinary, ordinary], measure="mean_difference").pooled
    assert kept is not None and kept.ci_low < kept.estimate < kept.ci_high


def test_a_very_wide_ratio_axis_has_few_ticks() -> None:
    result = analyze(
        [effect("A", 1.0, standard_error=100.0), effect("B", 1.0, standard_error=100.0)],
        model="fixed",
    )
    texts = [item.text or "" for item in _parse(render_svg(result)).iter(f"{SVG}text")]
    ticks = [text for text in texts if re.fullmatch(r"1(e[+-]\d+)?", text)]
    assert 3 <= len(ticks) <= 8 and "1" in ticks


def test_a_ratio_axis_beyond_the_float_range_still_renders() -> None:
    many = 10**9
    result = analyze(
        [counts("All", many, many, 0, many), counts("None", 0, many, many, many)],
        measure="odds_ratio",
        interval_method="hksj",
        continuity_correction=0.001,
    )
    texts = [item.text or "" for item in _parse(render_svg(result)).iter(f"{SVG}text")]
    assert {"1e-256", "1e-128", "1", "1e+128", "1e+256"} <= set(texts)


def test_tiny_weights_and_narrow_pooled_intervals_keep_their_shape() -> None:
    result = analyze(
        [
            effect("Precise", 0.5, standard_error=1e-4),
            effect("Also precise", 0.5, standard_error=1e-4),
            effect("Vague", 1.0, standard_error=1.0),
        ],
        model="fixed",
    )
    root = _parse(render_svg(result))
    squares = [item for item in root.iter(f"{SVG}rect") if item.get("class") == "weight"]
    # Weights of 1/SE^2 differ by a factor of 1e8, so the sides differ by 1e4.
    ratio = float(squares[2].get("width")) / float(squares[0].get("width"))
    assert ratio == pytest.approx(1e-4, rel=1e-3)
    ticks = [item for item in root.iter(f"{SVG}line") if item.get("class") == "tiny-weight"]
    assert len(ticks) == 1
    diamond = next(item for item in root.iter(f"{SVG}path") if item.get("class") == "pooled")
    left, _, middle, _, right, *_ = _numbers(diamond.get("d"))
    assert left < middle < right and diamond.get("stroke")


def test_linear_axis_labels_and_side_labels_render_for_differences() -> None:
    result = analyze(
        [means("One", 55, 47, 155, 75, 64, 156), means("Two", 27, 7, 31, 29, 4, 32)],
        measure="mean_difference",
        left_label="Shorter stay",
        right_label="Longer stay",
    )
    texts = [item.text for item in _parse(render_svg(result)).iter(f"{SVG}text")]
    assert {"0", "55 (47), 155", "\u2190 Shorter stay", "Longer stay \u2192"} <= set(texts)
    assert "Mean difference: Treatment versus Control" in texts
    description = _parse(render_svg(result)).find(f"{SVG}desc").text  # type: ignore[union-attr]
    assert "Left of no effect: Shorter stay. Right of no effect: Longer stay." in description


def test_csv_prefixes_text_and_reports_every_row_type() -> None:
    result = analyze(
        [
            *TWO,
            counts("=HYPERLINK(1)", 62, 13598, 248, 12867),
            counts("None", 0, 50, 0, 48),
        ]
    )
    rows = list(csv.DictReader(io.StringIO(render_csv(result), newline="")))
    assert [row["row_type"] for row in rows] == [
        *["'study"] * 3,
        "'excluded",
        "'pooled",
        "'prediction_interval",
    ]
    assert rows[2]["label"] == "'=HYPERLINK(1)" and rows[2]["events_control"] == "248"
    assert rows[3]["exclusion_code"] == "'no_events_in_either_arm" and rows[3]["estimate"] == ""
    assert result.pooled is not None
    assert float(rows[4]["estimate"]) == result.pooled.estimate
    assert sum(float(row["weight_percent"]) for row in rows[:3]) == pytest.approx(100)


@pytest.mark.parametrize(
    ("values", "measure", "shown"),
    [
        ((1.003, 1.002, 1.004), "risk_ratio", "1.003 [1.002, 1.004]"),
        ((0.62, 0.39, 0.9962), "risk_ratio", "0.620 [0.390, 0.996]"),
        ((0.41, 0.13, 1.26), "risk_ratio", "0.41 [0.13, 1.26]"),
        ((0.00721, 0.00719, 0.5), "odds_ratio", "0.00721 [0.00719, 0.50000]"),
        ((-0.02, -0.04, 0.0), "risk_difference", "\u22120.020 [\u22120.040, 0.000]"),
        ((2.31, -0.0004, 4.62), "mean_difference", "2.3100 [\u22120.0004, 4.6200]"),
        ((0.5, 0.25, 1.0000000000000002), "hazard_ratio", "0.50 [0.25, 1.00]"),
        ((1.5, 2e-9, 1e9), "odds_ratio", "1.5 [2e\u221209, 1e+09]"),
    ],
)
def test_printed_intervals_keep_their_width_and_side_of_no_effect(
    values: tuple[float, float, float], measure: str, shown: str
) -> None:
    assert format_interval(*values, measure) == shown  # type: ignore[arg-type]


def test_svg_and_csv_carry_notes_arm_data_and_cautions() -> None:
    result = analyze(
        [
            counts("Zero", 0, 20, 3, 21),
            effect("Typo", 0.9, ci_low=0.2, ci_high=1.0),
            effect("Other", 0.5, ci_low=0.25, ci_high=1.0),
        ]
    )
    root = _parse(render_svg(result))
    visible = " ".join(item.text or "" for item in root.iter(f"{SVG}text"))
    description = root.find(f"{SVG}desc").text  # type: ignore[union-attr]
    for text in (visible, description):
        assert text is not None
        assert "0/20" in text and "3/21" in text
        assert "Zero cell: 0.5 added" in text and "not near the middle" in text
    single = list(csv.DictReader(io.StringIO(render_csv(analyze(TWO[:1])), newline="")))[-1]
    assert single["row_type"] == "'not_pooled" and COMPARABILITY_CAUTION in single["note"]


def test_api_downloads_match_python_and_nothing_is_stored(
    client: TestClient, tmp_path: Path
) -> None:
    payload = {"measure": "risk_ratio", "title": "Two trials", "studies": TWO}
    before = (tmp_path / "test.db").read_bytes()
    result = analyze(TWO, title="Two trials")
    response = client.post("/meta-analysis", json=payload)
    assert MetaAnalysisResult.model_validate_json(response.content) == result
    for name, media, text in (
        ("svg", "image/svg+xml", render_svg(result)),
        ("csv", "text/csv", render_csv(result)),
    ):
        download = client.post("/meta-analysis", params={"format": name}, json=payload)
        assert download.content.decode() == text
        assert download.headers["content-type"].startswith(media)
        assert download.headers["content-disposition"].startswith(
            'attachment; filename="Two-trials-'
        )
        assert "sandbox" in download.headers["content-security-policy"]
    assert client.post("/meta-analysis?format=pdf", json=payload).status_code == 422
    assert (tmp_path / "test.db").read_bytes() == before


FIELDS = {
    "events_treatment": "cases_t",
    "total_treatment": "n_t",
    "events_control": "cases_c",
    "total_control": "n_c",
}
PAPERS = {
    "p1": "Relapse in 4 of 123 treated and 11 of 139 control patients.",
    "p2": "Relapse in 6 of 306 treated and 29 of 303 control patients.",
    "p3": "Relapse in 9 of 100 treated patients; control events were not given.",
    "p4": "Relapse in 1 of 10 treated and 2 of 10 control patients.",
    "p5": "Screened out: 5 of 10 treated and 5 of 10 control patients.",
}


def _extract(client: TestClient, base: str, key: str, values: dict[str, int | None]) -> None:
    text = PAPERS[key]

    def value(number: int | None) -> dict[str, Any]:
        if number is None:
            return {"status": "not_reported"}
        start = text.index(str(number))
        end = start + len(str(number))
        quote = {"start": start, "end": end, "quote": text[start:end]}
        return {"status": "reported", "value": number, "quotes": [quote]}

    response = client.put(
        f"{base}/records/{key}",
        json={
            "extractor": "alice",
            "form_version": 1,
            "expected_revision": 0,
            "source_text_sha256": text_digest(text),
            "status": "complete",
            "values": {name: value(number) for name, number in values.items()},
        },
    )
    assert response.status_code == 200, response.text


@pytest.fixture
def review(client: TestClient) -> str:
    container = client.app.state.container  # type: ignore[attr-defined]
    container.document_store.add_documents(
        [
            Document(document_id=key, title=f"Trial {key}", text=text, source="test")
            for key, text in PAPERS.items()
        ],
        [],
    )
    collection = container.paper_collections.create(name="Relapse", document_ids=list(PAPERS))
    base = f"/collections/{collection.collection_id}/extraction"
    names = [*FIELDS.values(), "note"]
    fields = [
        {"key": key, "label": key, "type": "text" if key == "note" else "integer"} for key in names
    ]
    form = {"name": "Counts", "changed_by": "lead", "expected_version": 0, "fields": fields}
    assert client.put(f"{base}/form", json=form).status_code == 200
    for key in PAPERS:
        container.paper_screening.submit(
            collection.collection_id,
            key,
            ScreeningSubmission(
                collection_revision=1,
                expected_decision_revision=0,
                decision="exclude" if key == "p5" else "include",
                reason="Test decision.",
            ),
        )
    _extract(client, base, "p1", {"cases_t": 4, "n_t": 123, "cases_c": 11, "n_c": 139})
    _extract(client, base, "p2", {"cases_t": 6, "n_t": 306, "cases_c": 29, "n_c": 303})
    _extract(client, base, "p3", {"cases_t": 9, "n_t": 100, "cases_c": None, "n_c": None})
    return collection.collection_id


def _pool(client: TestClient, collection: str, **changes: object) -> Response:
    body = {"measure": "risk_ratio", "collection_revision": 1, "fields": FIELDS, **changes}
    return client.post(f"/collections/{collection}/meta-analysis", json=body)


def test_extracted_values_pool_with_quotes_and_explained_exclusions(
    client: TestClient, review: str
) -> None:
    result = MetaAnalysisResult.model_validate_json(_pool(client, review).content)
    assert result.pooled == analyze(TWO).pooled
    assert result.source is not None and result.source.collection_id == review
    first = result.studies[0]
    assert first.label == "Trial p1" and first.evidence is not None
    assert first.evidence.source_text_sha256 == text_digest(PAPERS["p1"])
    quote = first.evidence.inputs["events_control"].quotes[0]
    assert PAPERS["p1"][quote.start : quote.end] == quote.quote == "11"
    # The screened-out paper never appears; unusable included papers are listed with a reason.
    assert [(item.document_id, item.code) for item in result.excluded] == [
        ("p3", "missing_value"),
        ("p4", "not_extracted"),
    ]
    assert "cases_c, n_c" in result.excluded[0].reason


def test_extracted_studies_keep_their_document_id_in_the_leave_one_out_rows(
    client: TestClient, review: str
) -> None:
    base = f"/collections/{review}/extraction"
    _extract(client, base, "p4", {"cases_t": 1, "n_t": 10, "cases_c": 2, "n_c": 10})
    plain = _pool(client, review).json()
    result = _pool(client, review, sensitivity=True).json()
    rows = result.pop("sensitivity")["leave_one_out"]
    assert [row["document_id"] for row in rows] == ["p1", "p2", "p4"]
    assert "sensitivity" not in plain
    assert result == {**plain, "request_sha256": result["request_sha256"]}


def test_changed_source_text_excludes_the_study(client: TestClient, review: str) -> None:
    store = client.app.state.container.document_store  # type: ignore[attr-defined]
    changed = Document(document_id="p2", title="Trial p2", text="Retracted.", source="test")
    store.add_documents([changed], [])
    result = _pool(client, review).json()
    codes = {item["document_id"]: item["code"] for item in result["excluded"]}
    assert codes["p2"] == "source_changed"
    assert result["pooled"] is None and len(result["studies"]) == 1


@pytest.mark.parametrize(
    ("changes", "status", "code"),
    [
        ({"collection_revision": 2}, 409, "collection_revision_conflict"),
        ({"fields": {**FIELDS, "total_control": "absent"}}, 422, "invalid_study_data"),
        ({"fields": {**FIELDS, "total_control": "note"}}, 422, "invalid_study_data"),
        ({"fields": {"estimate": "n_t"}}, 422, "invalid_meta_analysis_request"),
        (
            {"fields": {**FIELDS, "events_control": "cases_t"}},
            422,
            "invalid_meta_analysis_request",
        ),
        (
            {"fields": {**FIELDS, "total_treatment": "cases_t"}},
            422,
            "invalid_meta_analysis_request",
        ),
        ({"confidence_level": 0.9}, 422, "invalid_meta_analysis_request"),
        # Swapped columns make 123 events among 4 participants: name the paper, pool nothing.
        (
            {"fields": {**FIELDS, "events_treatment": "n_t", "total_treatment": "cases_t"}},
            422,
            "invalid_study_data",
        ),
        ({"measure": "mean_difference"}, 422, "mixed_effect_measures"),
    ],
)
def test_unusable_mappings_fail_closed(
    client: TestClient, review: str, changes: dict[str, Any], status: int, code: str
) -> None:
    response = _pool(client, review, **changes)
    assert (response.status_code, response.json()["detail"]["code"]) == (status, code)


def _numeric_form(client: TestClient, review: str, units: dict[str, str | None]) -> None:
    fields = [
        {"key": key, "label": key, "type": "number", **({"unit": unit} if unit else {})}
        for key, unit in units.items()
    ]
    form = {"name": "Numbers", "changed_by": "lead", "expected_version": 1, "fields": fields}
    response = client.put(f"/collections/{review}/extraction/form", json=form)
    assert response.status_code == 200


def test_fields_with_different_units_are_not_combined(client: TestClient, review: str) -> None:
    _numeric_form(
        client,
        review,
        {"m_t": "mg", "sd_t": "mg", "m_c": "mg", "sd_c": "g", "n": None, "se": "g"},
    )
    means_mapping = {
        "mean_treatment": "m_t",
        "sd_treatment": "sd_t",
        "mean_control": "m_c",
        "sd_control": "sd_c",
        "total_treatment": "n",
        "total_control": "n",
    }
    error_mapping = {"estimate": "m_t", "standard_error": "se"}
    for mapping in (means_mapping, error_mapping):
        response = _pool(client, review, measure="mean_difference", fields=mapping)
        assert response.status_code == 422
        assert "same unit" in response.json()["detail"]["message"]
    # The standard error of a log ratio has no unit in common with the ratio.
    assert _pool(client, review, fields=error_mapping).status_code == 200


def test_fields_in_percent_are_not_read_as_counts_or_proportions(
    client: TestClient, review: str
) -> None:
    _numeric_form(client, review, {"pct": "%", "se": "%", "c": "% of patients", "n": None})
    rates = {"events_treatment": "pct", "events_control": "c"}
    rates |= {"total_treatment": "n", "total_control": "n"}
    supplied = {"estimate": "pct", "standard_error": "se"}
    for measure, mapping in (
        ("risk_ratio", rates),
        ("risk_difference", supplied),
        ("odds_ratio", supplied),
    ):
        response = _pool(client, review, measure=measure, fields=mapping)
        assert response.status_code == 422
        assert "percent" in response.json()["detail"]["message"]
    for unit in ("per cent", "Per\u00a0Cent of patients", "\uff05", "pct.", "percentage points"):
        assert meta_analysis._in_percent(unit)
    for unit in (None, "participants", "per centimetre", "ppm"):
        assert not meta_analysis._in_percent(unit)
    # An outcome can itself be measured in percent, for example HbA1c.
    assert _pool(client, review, measure="mean_difference", fields=supplied).status_code == 200


def test_extracted_interval_uses_its_stated_confidence_level(
    client: TestClient, review: str
) -> None:
    _numeric_form(client, review, {"rr": None, "low": None, "high": None})
    text = PAPERS["p1"]
    quote = [{"start": 0, "end": 7, "quote": text[:7]}]
    numbers = {"rr": 0.5, "low": 0.25, "high": 1.0}
    response = client.put(
        f"/collections/{review}/extraction/records/p1",
        json={
            "extractor": "alice",
            "form_version": 2,
            "expected_revision": 1,
            "source_text_sha256": text_digest(text),
            "status": "complete",
            "values": {
                key: {"status": "reported", "value": value, "quotes": quote}
                for key, value in numbers.items()
            },
        },
    )
    assert response.status_code == 200, response.text
    mapping = {"estimate": "rr", "ci_low": "low", "ci_high": "high"}
    result = _pool(client, review, fields=mapping, confidence_level=0.9).json()
    # ln(1.0 / 0.25) / (2 * 1.644854), with the 0.95 normal quantile from standard tables.
    assert result["studies"][0]["standard_error"] == pytest.approx(0.421403, abs=1e-6)


def test_excluded_extracted_study_keeps_its_quotes(client: TestClient, review: str) -> None:
    text = PAPERS["p4"]
    quote = [{"start": 0, "end": 7, "quote": text[:7]}]
    numbers = {"cases_t": 0, "n_t": 10, "cases_c": 0, "n_c": 10}
    response = client.put(
        f"/collections/{review}/extraction/records/p4",
        json={
            "extractor": "alice",
            "form_version": 1,
            "expected_revision": 0,
            "source_text_sha256": text_digest(text),
            "status": "complete",
            "values": {
                key: {"status": "reported", "value": value, "quotes": quote}
                for key, value in numbers.items()
            },
        },
    )
    assert response.status_code == 200, response.text
    excluded = {item["document_id"]: item for item in _pool(client, review).json()["excluded"]}
    assert excluded["p4"]["code"] == "no_events_in_either_arm"
    evidence = excluded["p4"]["evidence"]
    assert evidence["source_text_sha256"] == text_digest(text)
    assert evidence["inputs"]["events_treatment"]["quotes"] == quote
    # A paper without control counts keeps the numbers it does report.
    partial = excluded["p3"]["evidence"]
    assert excluded["p3"]["code"] == "missing_value" and excluded["p3"]["data"] is None
    assert partial["source_text_sha256"] == text_digest(PAPERS["p3"])
    assert set(partial["inputs"]) == {"events_treatment", "total_treatment"}
    assert partial["inputs"]["events_treatment"]["quotes"][0]["quote"] == "9"

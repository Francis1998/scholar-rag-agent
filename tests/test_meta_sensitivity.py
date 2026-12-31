"""Leave-one-out, Egger's test and the funnel plot of the meta-analysis.

Published values were copied from the page named next to them (opened 2026-12-31). Where no
published value exists, the check is an independent calculation in 60-digit arithmetic that
starts from Egger's original regression instead of the weighted form used by the code.
"""

import csv
import io
import json
import math
import re
from collections.abc import Iterator
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient

import storage.meta_analysis as meta_analysis
import storage.meta_statistics as meta_statistics
from api.application import create_app
from config import Settings
from storage.meta_analysis import (
    ASYMMETRY_CAUTION,
    FEW_STUDIES_CAUTION,
    MAX_REFIT_WORK,
    MetaAnalysisRequest,
    MetaAnalysisResult,
    analyze_studies,
)
from storage.meta_render import export_meta_analysis, render_csv, render_funnel_svg, render_svg
from storage.meta_statistics import Effect, egger_regression, normal_quantile
from storage.paper_collections import CollectionError

SVG = "{http://www.w3.org/2000/svg}"

# https://wviechtb.github.io/metadat/reference/dat.bcg.html: tpos, tneg, cpos, cneg, followed by
# leave1out(res) from https://wviechtb.github.io/metafor/reference/leave1out.html:
# estimate, se, zval, pval, ci.lb, ci.ub, Q, tau2.
BCG = (
    (4, 119, 11, 128, "-0.7071 0.1900 -3.7223 0.0002 -1.0794 -0.3348 151.5826 0.3362"),
    (6, 300, 29, 274, "-0.6540 0.1807 -3.6195 0.0003 -1.0082 -0.2999 145.3176 0.2926"),
    (3, 228, 11, 209, "-0.6856 0.1857 -3.6916 0.0002 -1.0495 -0.3216 150.1970 0.3207"),
    (62, 13536, 248, 12619, "-0.6284 0.1766 -3.5580 0.0004 -0.9746 -0.2822 96.5626 0.2628"),
    (33, 5036, 47, 5761, "-0.7642 0.1918 -3.9845 0.0001 -1.1401 -0.3883 151.3200 0.3278"),
    (180, 1361, 372, 1079, "-0.7109 0.2003 -3.5499 0.0004 -1.1034 -0.3184 128.1867 0.3596"),
    (8, 2537, 10, 619, "-0.6552 0.1805 -3.6307 0.0003 -1.0090 -0.3015 145.8296 0.2930"),
    (505, 87886, 499, 87892, "-0.7948 0.1799 -4.4184 0.0000 -1.1473 -0.4422 67.9858 0.2732"),
    (29, 7470, 45, 7232, "-0.7412 0.1967 -3.7686 0.0002 -1.1267 -0.3557 152.2051 0.3495"),
    (17, 1699, 65, 1600, "-0.6530 0.1843 -3.5439 0.0004 -1.0142 -0.2919 139.8271 0.2987"),
    (186, 50448, 141, 27197, "-0.7579 0.1958 -3.8708 0.0001 -1.1416 -0.3741 151.4655 0.3405"),
    (5, 2493, 3, 2338, "-0.7598 0.1821 -4.1727 0.0000 -1.1167 -0.4029 150.7868 0.3082"),
    (27, 16886, 29, 17825, "-0.7775 0.1855 -4.1908 0.0000 -1.1412 -0.4139 149.7884 0.3037"),
)
# https://wviechtb.github.io/metadat/reference/dat.egger2001.html: deaths and patients with
# intravenous magnesium and with control in 16 trials; the last one is ISIS-4.
MAGNESIUM = (
    (1, 40, 2, 36),
    (9, 135, 23, 135),
    (2, 200, 7, 200),
    (1, 48, 1, 46),
    (10, 150, 8, 148),
    (1, 59, 9, 56),
    (1, 25, 3, 23),
    (0, 22, 1, 21),
    (6, 76, 11, 75),
    (1, 27, 7, 27),
    (2, 89, 12, 80),
    (5, 23, 13, 33),
    (4, 130, 8, 122),
    (90, 1159, 118, 1157),
    (4, 107, 17, 108),
    (2216, 29011, 2103, 29039),
)
# request_sha256 of these 13 trials with title "BCG" before the sensitivity option existed.
BCG_DIGEST = "6d54e5a379cc555c7cb95f81e90bd3185cbff904e8e8ebd212d00aec4db50713"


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


def effects(*pairs: tuple[float, float], measure: str = "mean_difference") -> list[dict[str, Any]]:
    return [
        {
            "label": f"Study {index}",
            "effect": {"measure": measure, "estimate": estimate, "standard_error": error},
        }
        for index, (estimate, error) in enumerate(pairs)
    ]


def analyze(studies: list[dict[str, Any]], **options: object) -> MetaAnalysisResult:
    values = {"measure": "mean_difference", "sensitivity": True, **options, "studies": studies}
    return analyze_studies(MetaAnalysisRequest.model_validate_json(json.dumps(values)))


def bcg() -> list[dict[str, Any]]:
    return [
        counts(f"Trial {number}", a, a + b, c, c + d)
        for number, (a, b, c, d, _) in enumerate(BCG, start=1)
    ]


def magnesium() -> list[dict[str, Any]]:
    return [counts(f"Trial {number}", *row) for number, row in enumerate(MAGNESIUM, start=1)]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(Settings(database_path=tmp_path / "test.db"))) as test_client:
        yield test_client


def test_leave_one_out_matches_every_digit_metafor_prints_for_bcg() -> None:
    result = analyze(bcg(), measure="risk_ratio").sensitivity
    assert result is not None and result.leave_one_out is not None
    for index, (row, reference) in enumerate(zip(result.leave_one_out, BCG, strict=True)):
        pooled, spread = row.pooled, row.heterogeneity
        assert pooled is not None and spread is not None and spread.tau_squared is not None
        values = (
            pooled.analysis_effect,
            pooled.standard_error,
            pooled.statistic,
            pooled.p_value,
            math.log(pooled.ci_low),
            math.log(pooled.ci_high),
            spread.q,
            spread.tau_squared,
        )
        assert " ".join(f"{value:.4f}" for value in values) == reference[4]
        assert (row.study_index, row.label, spread.df) == (index, f"Trial {index + 1}", 11)
        assert (row.changes_interval_conclusion, row.changes_direction) == (False, False)


def test_egger_test_matches_metafor_for_both_published_data_sets() -> None:
    # regtest(res, model="lm") prints t = -1.4013, df = 11, p = 0.1887 for dat.bcg in
    # https://cran.r-project.org/web/packages/metafor/vignettes/metafor.pdf (page 30), and
    # t = -3.1783, df = 13, p = 0.0073 for the magnesium trials without ISIS-4 in
    # https://wviechtb.github.io/metafor/reference/regtest.html
    for studies, measure, printed in (
        (bcg(), "risk_ratio", ("-1.4013", 11, "0.1887")),
        (magnesium()[:15], "odds_ratio", ("-3.1783", 13, "0.0073")),
    ):
        result = analyze(studies, measure=measure).sensitivity
        assert result is not None and result.egger_test is not None
        test = result.egger_test
        assert (f"{test.statistic:.4f}", test.df, f"{test.p_value:.4f}") == printed
        assert test.studies == test.df + 2


def _egger_original(sample: list[Effect]) -> tuple[Decimal, Decimal]:
    """Intercept and standard error of ordinary least squares of estimate/SE on 1/SE."""
    k = len(sample)
    x = [1 / Decimal(item.variance).sqrt() for item in sample]
    y = [Decimal(item.estimate) * value for item, value in zip(sample, x, strict=True)]
    sums = (sum(x), sum(y), sum(v * v for v in x), sum(v * w for v, w in zip(x, y, strict=True)))
    determinant = k * sums[2] - sums[0] ** 2
    slope = (k * sums[3] - sums[0] * sums[1]) / determinant
    intercept = (sums[2] * sums[1] - sums[0] * sums[3]) / determinant
    left = sum((w - intercept - slope * v) ** 2 for v, w in zip(x, y, strict=True))
    return intercept, (left / (k - 2) * sums[2] / determinant).sqrt()


def _t_two_sided(t: float, df: int) -> float:
    """Student's t for odd ``df`` as a finite sum (Abramowitz and Stegun, 26.7.3)."""
    angle = math.atan(abs(t) / math.sqrt(df))
    term, total = math.cos(angle), 0.0
    for index in range(1, df - 1, 2):
        total += term
        term *= math.cos(angle) ** 2 * (index + 1) / (index + 2)
    return 1 - 2 / math.pi * (angle + math.sin(angle) * total)


@pytest.mark.parametrize(
    "sample",
    [
        [Effect(0.3, 0.01), Effect(0.8, 0.2), Effect(0.1, 0.09)],
        [Effect(-0.8, 0.3), Effect(0.2, 0.02), Effect(-0.4, 0.1), Effect(0.1, 0.4), Effect(1, 1)],
        # One study a billion times more precise than the others.
        [Effect(5.0, 1e-18), Effect(7.0, 1.0), Effect(3.0, 1.1), Effect(6.0, 2.0), Effect(4, 3)],
        # Almost, but not exactly, on the line 2 * SE.
        [Effect(0.2, 0.1**2), Effect(0.4, 0.2**2), Effect(0.6000001, 0.3**2)],
        # Differences that are small beside the standard errors but large beside rounding.
        [Effect(0.0, 1.0), Effect(1e-7, 4.0), Effect(0.0, 9.0)],
        # Large, nearly equal estimates whose standard errors differ in the fifth digit.
        [Effect(1e6 + d, (1 + e) ** 2) for d, e in ((0.1, 0.0), (0.5, 1e-5), (0.2, 3e-5))],
    ],
)
def test_egger_regression_agrees_with_the_original_form_in_exact_arithmetic(
    sample: list[Effect],
) -> None:
    fit = egger_regression(sample)
    with localcontext() as context:
        context.prec = 60
        intercept, error = _egger_original(sample)
    assert fit.intercept == pytest.approx(float(intercept), rel=1e-9)
    assert fit.standard_error == pytest.approx(float(error), rel=1e-9)
    assert fit.p_value == pytest.approx(_t_two_sided(float(intercept / error), fit.df), rel=1e-7)


def test_egger_regression_refuses_what_it_cannot_calculate() -> None:
    usable = [Effect(0.1, 0.01), Effect(0.4, 0.04)]
    with pytest.raises(ValueError, match="at least three"):
        egger_regression(usable)
    for broken in (Effect(0.2, 0.0), Effect(0.2, math.inf), Effect(math.nan, 0.1)):
        with pytest.raises(ValueError, match="positive, finite"):
            egger_regression([*usable, broken])
    # 0.1 * 3 and 0.3 differ in the last binary digit; that is not a real difference.
    same = [Effect(value, error**2) for value, error in ((0, 0.3), (1, 0.1 * 3), (5, 0.3))]
    with pytest.raises(ZeroDivisionError, match="practically equal"):
        egger_regression(same)
    # Exact lines: only rounding separates the estimates from them, however small the errors are.
    for line in (
        [Effect(1 + 2 * error, error**2) for error in (0.1, 0.2, 0.4)],
        [Effect(100.0 * n, (n * 2.0**-29) ** 2) for n in range(1, 11)],
        [Effect(-7e9 + n / 3, (n / 7) ** 2) for n in range(1, 40)],
        [Effect(0.3, error**2) for error in (0.1, 0.2, 0.4)],
    ):
        with pytest.raises(ZeroDivisionError, match="on the regression line"):
            egger_regression(line)


@pytest.mark.parametrize(
    "options",
    [
        {"model": "fixed"},
        {"tau2_method": "DL"},
        {"tau2_method": "PM", "interval_method": "hksj"},
        {"tau2_method": "REML", "interval_method": "hksj"},
    ],
)
def test_each_refit_equals_a_request_without_that_study(options: dict[str, str]) -> None:
    studies = magnesium()[8:]
    whole = analyze(studies, measure="odds_ratio", **options)
    assert whole.sensitivity is not None and whole.sensitivity.leave_one_out is not None
    for index, row in enumerate(whole.sensitivity.leave_one_out):
        rest = [*studies[:index], *studies[index + 1 :]]
        alone = analyze(rest, measure="odds_ratio", sensitivity=False, **options)
        assert (row.pooled, row.heterogeneity) == (alone.pooled, alone.heterogeneity)


def test_only_isis_4_changes_the_fixed_effect_conclusion_about_magnesium() -> None:
    result = analyze(magnesium(), measure="odds_ratio", model="fixed")
    assert result.sensitivity is not None and result.sensitivity.leave_one_out is not None
    flagged = [
        row.study_index
        for row in result.sensitivity.leave_one_out
        if row.changes_interval_conclusion or row.changes_direction
    ]
    last = result.sensitivity.leave_one_out[15]
    assert flagged == [15] and last.changes_interval_conclusion and last.changes_direction
    # The other 15 trials under REML: tau^2, Q, estimate and se on the regtest page above.
    random = analyze(magnesium(), measure="odds_ratio").sensitivity
    assert random is not None and random.leave_one_out is not None
    pooled, spread = random.leave_one_out[15].pooled, random.leave_one_out[15].heterogeneity
    assert pooled is not None and spread is not None and spread.tau_squared is not None
    values = (spread.tau_squared, spread.q, pooled.analysis_effect, pooled.standard_error)
    assert " ".join(f"{value:.4f}" for value in values) == "0.1911 20.9184 -0.8745 0.2080"


def test_the_two_changes_are_flagged_separately_and_in_both_directions() -> None:
    # Fixed effect, SE 1: the mean of n studies has SE 1/sqrt(n) and limits 1.96 of those away.
    def flags(*estimates: float) -> list[tuple[bool | None, bool | None]]:
        result = analyze(effects(*((value, 1.0) for value in estimates)), model="fixed")
        assert result.sensitivity is not None and result.sensitivity.leave_one_out is not None
        return [
            (row.changes_interval_conclusion, row.changes_direction)
            for row in result.sensitivity.leave_one_out
        ]

    # 1.33 [0.20, 2.46] includes no effect without either study of 2: 1.0 [-0.39, 2.39].
    assert flags(2.0, 2.0, 0.0) == [(True, False), (True, False), (False, False)]
    # 1.0 [-0.13, 2.13] excludes it without the study of -1: 2.0 [0.61, 3.39].
    assert flags(2.0, 2.0, -1.0) == [(False, False), (False, False), (True, False)]
    # 0.33 changes sides without the study of 3: -1.0 [-2.39, 0.39].
    assert flags(3.0, -1.0, -1.0) == [(False, True), (False, False), (False, False)]
    # A mean of exactly 0 has no side that could change.
    assert flags(1.0, -1.0, 0.0) == [(False, False)] * 3


def test_flags_ignore_rounding_and_nothing_else() -> None:
    def flags(studies: list[dict[str, Any]], **options: object) -> list[tuple[Any, Any]]:
        result = analyze(studies, model="fixed", **options)
        assert result.sensitivity is not None and result.sensitivity.leave_one_out is not None
        return [
            (row.changes_interval_conclusion, row.changes_direction)
            for row in result.sensitivity.leave_one_out
        ]

    ratio = {"measure": "risk_ratio"}
    # Without the third study the upper limit is exactly 1, and p is 0.05: it includes no effect.
    error = 0.044646246464556796
    touching = effects((0.94, error), (0.94, error), (1.0, error), **ratio)
    assert flags(touching, **ratio)[2] == (False, False)
    # 0.8 and 1.25 average to exactly 1, which has no side, however precise they are.
    balanced = effects((0.8, 1e-9), (1.25, 1e-9), (0.95, 1e-9), **ratio)
    assert flags(balanced, **ratio)[2] == (True, False)
    # 0.1 + 0.2 - 0.3 is not 0 in binary; neither is 100.1 - 100 - 0.1.
    assert flags(effects((0.1, 1), (0.2, 1), (-0.3, 1), (5, 1)))[3] == (True, False)
    arm = {"sd_treatment": 1.0, "total_treatment": 50, "sd_control": 1.0, "total_control": 50}
    means = [
        {"label": "M", "continuous": {"mean_treatment": a, "mean_control": b, **arm}}
        for a, b in ((100.1, 100.0), (0.0, 0.1), (3.0, 0.0))
    ]
    assert flags(means)[2] == (True, False)
    # A tiny or very uncertain estimate that is not rounding does have a side.
    assert flags(effects((3, 1e12), (-1, 1e12), (-1, 1e12)))[0] == (False, True)
    assert flags(effects((1, 1), (-1e-10, 1), (-1e-10, 1)))[0] == (False, True)


def test_fewer_than_three_estimable_studies_get_a_reason_instead_of_numbers() -> None:
    none = {"measure": "risk_ratio", "model": "fixed"}
    for studies in (
        [counts("No events", 0, 10, 0, 10)],
        [counts("One", 1, 10, 2, 10), counts("No events", 0, 10, 0, 10)],
        [counts("One", 1, 10, 2, 10), counts("Two", 3, 10, 2, 10)],
    ):
        result = analyze(studies, **none).sensitivity
        assert result is not None
        assert result.leave_one_out is None and result.egger_test is None
        assert "at least three" in (result.leave_one_out_note or "")
        assert "at least three" in (result.egger_note or "")
    three = analyze(effects((1, 1), (2, 2), (4, 3))).sensitivity
    assert three is not None and three.leave_one_out is not None and three.egger_test is not None
    assert [row.heterogeneity.df for row in three.leave_one_out if row.heterogeneity] == [1, 1, 1]
    assert three.egger_test.df == 1


def test_a_refit_that_is_undefined_is_reported_without_losing_the_others() -> None:
    result = analyze(effects((1, 1), (1, 1), (3, 1)), interval_method="hksj")
    assert result.pooled is not None and result.sensitivity is not None
    rows = result.sensitivity.leave_one_out
    assert rows is not None and [row.pooled is None for row in rows] == [False, False, True]
    assert rows[2].changes_direction is None and "practically no width" in (rows[2].note or "")
    # Equal standard errors leave Egger's regression without a slope.
    assert result.sensitivity.egger_test is None
    assert "practically equal" in (result.sensitivity.egger_note or "")
    assert not any("Egger" in text for text in result.sensitivity.methods)
    for text in (render_svg(result), render_funnel_svg(result), render_csv(result)):
        assert "alculated without" in text and "Study 2" in text


def test_refits_stop_at_a_shared_limit_of_actual_work(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = 0

    def counted(sample: list[Effect], tau2: float, limit: object = None) -> float:
        nonlocal steps
        slope = original(sample, tau2, limit)
        steps += len(sample)
        return slope

    original = meta_statistics._restricted_slope
    monkeypatch.setattr(meta_statistics, "_restricted_slope", counted)
    ordinary = effects(*((math.sin(n), 0.07 + (n % 7) / 10) for n in range(200)))
    complete = analyze(ordinary).sensitivity
    assert complete is not None and len(complete.leave_one_out or ()) == 200
    assert 0 < steps < MAX_REFIT_WORK / 2
    # The real limit is ten times higher, which would only make this test slower.
    monkeypatch.setattr(meta_analysis, "MAX_REFIT_WORK", MAX_REFIT_WORK // 10)
    # The widest accepted range beside the smallest standard error, and a likelihood so flat that
    # the search for its maxima looks everywhere.
    wide = effects((0.0, 1e-9), *(((-1) ** n * 1e12, 1.0) for n in range(199)))
    flat = effects((0.0, 1e-3), *[(1.0, 1e10)] * 199)
    for studies in (wide, flat):
        steps = 0
        analyze(studies, sensitivity=False)
        alone, steps = steps, 0
        refused = analyze(studies).sensitivity
        assert steps - alone <= MAX_REFIT_WORK // 10
        assert refused is not None and refused.leave_one_out is None
        # The 199 equal studies and the other one are two points, which are always on a line.
        assert (refused.egger_test is None) == (studies is flat)
        assert "tau2_method DL or PM" in (refused.leave_one_out_note or "")
        assert not any("Leave-one-out" in text for text in (*refused.methods, *refused.cautions))
    allowed = analyze(wide, tau2_method="DL").sensitivity
    assert allowed is not None and len(allowed.leave_one_out or ()) == 200


@pytest.mark.parametrize(
    ("measure", "tied"),
    [
        ("odds_ratio", "does not recommend it for odds ratios"),
        ("standardized_mean_difference", "does not recommend it for this measure"),
        ("risk_ratio", "same event counts"),
        ("risk_difference", "same risks"),
        ("mean_difference", None),
        ("hazard_ratio", None),
    ],
)
def test_cautions_depend_on_the_measure_and_the_number_of_studies(
    measure: str, tied: str | None
) -> None:
    pairs = [(0.5 + n / 40, 0.1 + n / 50) for n in range(9)] + [(0.4, 0.5)]
    for studies in (effects(*pairs[1:], measure=measure), effects(*pairs, measure=measure)):
        result = analyze(studies, measure=measure)
        assert result.sensitivity is not None and result.sensitivity.egger_test is not None
        cautions = result.sensitivity.cautions
        assert ASYMMETRY_CAUTION in cautions
        assert (FEW_STUDIES_CAUTION in cautions) == (len(studies) < 10)
        assert any("artefact" in text for text in cautions if text != ASYMMETRY_CAUTION) == bool(
            tied
        )
        assert tied is None or any(tied in text for text in cautions)
        for name in ("json", "svg", "funnel", "csv"):
            content = export_meta_analysis(result, name).content  # type: ignore[arg-type]
            assert "publication bias" not in content.casefold()


def _root(picture: str) -> ElementTree.Element:
    return ElementTree.fromstring(picture)  # noqa: S314


def _line(root: ElementTree.Element, name: str) -> list[tuple[float, ...]]:
    return [
        tuple(float(item.get(key) or "nan") for key in ("x1", "y1", "x2", "y2"))
        for item in root.iter(f"{SVG}line")
        if item.get("class") == name
    ]


def test_funnel_plot_geometry_on_a_log_axis_and_its_description() -> None:
    hostile = '<script>alert("x")</script> & \u8a66\u9a13'
    studies = effects((0.5, 0.2), (2.0, 0.4), (1.0, 0.8), (0.9, 0.3), measure="odds_ratio")
    studies[2]["label"] = hostile
    result = analyze(
        studies, measure="odds_ratio", model="fixed", title="A < B & C", sensitivity=False
    )
    assert result.pooled is not None
    picture = render_funnel_svg(result)
    root = _root(picture)
    assert "<script" not in picture and root.get("role") == "img"
    ids = {root.find(f"{SVG}title").get("id"), root.find(f"{SVG}desc").get("id")}  # type: ignore[union-attr]
    assert ids == set((root.get("aria-labelledby") or "").split())
    description = root.find(f"{SVG}desc").text or ""  # type: ignore[union-attr]
    assert hostile in description and ASYMMETRY_CAUTION in description
    assert "OR 0.50 [0.34, 0.74], standard error 0.2" in description
    points = [
        (float(item.get("cx") or "nan"), float(item.get("cy") or "nan"))
        for group in root.iter(f"{SVG}g")
        if group.get("class") == "study"
        for item in group.iter(f"{SVG}circle")
    ]
    (null, *_), ((center, top, _, bottom),) = _line(root, "no-effect")[0], _line(root, "pooled")
    left, right = _line(root, "limit")
    # A halving and a doubling are equally far from 1, and a doubled SE is twice as far down.
    assert null - points[0][0] == pytest.approx(points[1][0] - null, abs=0.01)
    assert [y - top for _, y in points] == pytest.approx(
        [(points[0][1] - top) * factor for factor in (1, 2, 4, 1.5)], abs=0.01
    )
    # Both limits start at the pooled effect and are 1.96 standard errors away at any depth.
    pixels = (points[1][0] - null) / math.log(2)
    largest = 0.8 * (bottom - top) / (points[2][1] - top)
    assert left[2:] == right[:2] == (center, top) and left[1] == right[3] == bottom
    assert (center - null) / pixels == pytest.approx(math.log(result.pooled.estimate), abs=1e-3)
    half = normal_quantile(0.975) * largest * pixels
    assert (center - left[0], right[2] - center) == pytest.approx((half, half), abs=0.1)


def test_a_study_that_changes_the_conclusion_has_its_own_mark() -> None:
    studies = magnesium()
    for sensitivity in (False, True):
        result = analyze(studies, measure="odds_ratio", model="fixed", sensitivity=sensitivity)
        root = _root(render_funnel_svg(result))
        groups = [item for item in root.iter(f"{SVG}g") if item.get("class") == "study"]
        marked = [n for n, group in enumerate(groups) if group.find(f"{SVG}path") is not None]
        assert len(groups) == 16 and marked == ([15] if sensitivity else [])
        texts = " ".join(item.text or "" for item in root.iter(f"{SVG}text"))
        assert ("Its removal changes the conclusion" in texts) == sensitivity
        assert ("Egger's test for funnel plot asymmetry: intercept" in texts) == sensitivity
        assert "10 studies, the shape" not in texts


def test_studies_with_the_same_label_can_be_told_apart_everywhere() -> None:
    studies = magnesium()
    for study in studies[13:]:
        study["label"] = "Same name"
    result = analyze(studies, measure="odds_ratio", model="fixed")
    root = _root(render_funnel_svg(result))
    description = root.find(f"{SVG}desc").text or ""  # type: ignore[union-attr]
    titles = [
        item.find(f"{SVG}title").text or ""  # type: ignore[union-attr]
        for item in root.iter(f"{SVG}g")
        if item.get("class") == "study"
    ]
    assert titles[13].startswith("Study 14 of 16, Same name: OR 0.74")
    assert titles[15].startswith("Study 16 of 16, Same name: OR 1.059")
    assert [n for n, title in enumerate(titles) if "removal changes" in title] == [15]
    assert all(title in description for title in titles)
    for picture in (description, _root(render_svg(result)).find(f"{SVG}desc").text or ""):  # type: ignore[union-attr]
        assert (
            "(without Same name (study 16))" in picture
            and "(without Same name (study 14))" in picture
        )
        assert "includes no effect: Same name (study 16)." in picture
        assert "Trial 1 (study" not in picture
    rows = list(csv.DictReader(io.StringIO(render_csv(result))))
    notes = [row["note"] for row in rows if row["row_type"] == "'leave_one_out"]
    assert "(study 14 of 16)" in notes[13] and "(study 16 of 16)" in notes[15]


def test_funnel_axes_stay_readable_at_the_extremes() -> None:
    # Far from zero: neighbouring ticks need more than six digits, and no effect is off the plot.
    far = analyze(effects((2e9, 1.0), (2e9 + 3, 2.0), (2e9 - 4, 3.0)))
    root = _root(render_funnel_svg(far))
    ticks = [
        item.text or ""
        for item in root.iter(f"{SVG}text")
        if (item.text or "").startswith(("19", "20"))
    ]
    assert len(ticks) >= 3 and len(set(ticks)) == len(ticks)
    assert not _line(root, "no-effect")
    assert "is off this axis" in " ".join(item.text or "" for item in root.iter(f"{SVG}text"))
    # The widest accepted ratios: the ends of the axis are beyond the largest float as ratios.
    many = 10**9
    wide = analyze(
        [
            counts("All", many, many, 0, many),
            counts("None", 0, many, many, many),
            *effects((1.0, 100.0), measure="odds_ratio"),
        ],
        measure="odds_ratio",
        continuity_correction=0.001,
    )
    texts = [item.text or "" for item in _root(render_funnel_svg(wide)).iter(f"{SVG}text")]
    powers = [text for text in texts if re.fullmatch(r"1(e[+-]\d+)?", text)]
    assert 3 <= len(powers) <= 8
    # The smallest accepted spread around zero.
    tiny = analyze(effects((0, 1e-9), (1e-9, 1e-9), (0, 2e-9)), model="fixed")
    assert _line(_root(render_funnel_svg(tiny)), "pooled")


def test_a_funnel_plot_needs_a_pooled_result(client: TestClient) -> None:
    lone = [counts("One", 1, 10, 2, 10), counts("No events", 0, 10, 0, 10)]
    with pytest.raises(CollectionError, match="Only one study"):
        render_funnel_svg(analyze(lone, measure="risk_ratio"))
    answer = client.post(
        "/meta-analysis?format=funnel", json={"measure": "risk_ratio", "studies": lone[1:]}
    )
    assert answer.status_code == 422
    assert answer.json()["detail"]["code"] == "funnel_plot_unavailable"


def test_http_exports_are_opt_in_and_match_python(client: TestClient) -> None:
    payload = {"measure": "risk_ratio", "title": "BCG", "studies": bcg()}
    plain = client.post("/meta-analysis", json=payload)
    assert plain.json()["request_sha256"] == BCG_DIGEST
    assert "sensitivity" not in plain.json()
    off = client.post("/meta-analysis", json={**payload, "sensitivity": False})
    assert off.content == plain.content

    asked = client.post("/meta-analysis", json={**payload, "sensitivity": True})
    result = analyze(bcg(), measure="risk_ratio", title="BCG")
    assert MetaAnalysisResult.model_validate_json(asked.content) == result
    changed = {"sensitivity", "request_sha256"}
    assert {key: value for key, value in asked.json().items() if key not in changed} == {
        key: value for key, value in plain.json().items() if key not in changed
    }
    assert asked.json()["request_sha256"] != BCG_DIGEST
    funnel = client.post("/meta-analysis?format=funnel", json={**payload, "sensitivity": True})
    assert funnel.content.decode() == render_funnel_svg(result)
    assert funnel.headers["content-type"].startswith("image/svg+xml")
    assert funnel.headers["content-disposition"].endswith('-funnel.svg"')
    assert client.post("/meta-analysis", json={**payload, "sensitivity": "yes"}).status_code == 422


def test_csv_adds_a_row_per_omitted_study_and_one_for_the_test() -> None:
    studies = magnesium()
    studies[15]["label"] = "=ISIS-4"
    plain, asked = (
        render_csv(analyze(studies, measure="odds_ratio", model="fixed", sensitivity=flag))
        for flag in (False, True)
    )
    before, rows = (list(csv.DictReader(io.StringIO(text))) for text in (plain, asked))
    assert "leave_one_out" not in plain and "egger" not in plain.casefold()
    kinds = [row["row_type"] for row in rows[len(before) :]]
    assert kinds == ["'leave_one_out"] * 16 + ["'egger_test"]
    last, test = rows[-2], rows[-1]
    assert last["label"] == "'=ISIS-4" and float(last["estimate"]) == pytest.approx(0.575, abs=5e-4)
    assert "Changes whether the interval includes no effect." in last["note"]
    assert "Moves the estimate to the other side" in last["note"]
    assert test["estimate"] == "" and "df 14." in test["note"] and float(test["p_value"]) < 1e-3

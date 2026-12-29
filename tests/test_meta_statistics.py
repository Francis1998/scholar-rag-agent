"""Numerical checks of the meta-analysis arithmetic against published reference output.

Every expected value below was copied from the page named next to it (opened 2026-12-24),
never computed with this code. The tolerance is half a unit in the last printed digit,
plus a hair for binary rounding.
"""

import math
from itertools import permutations
from pathlib import Path

import pytest

from storage.meta_statistics import (
    TAU2_ESTIMATORS,
    Effect,
    chi_square_sf,
    hedges_g,
    heterogeneity,
    log_odds_ratio,
    log_risk_ratio,
    mean_difference,
    normal_quantile,
    normal_two_sided_p,
    pool,
    prediction_interval,
    risk_difference,
    t_critical,
    t_two_sided_p,
    tau2_dersimonian_laird,
    tau2_paule_mandel,
    tau2_reml,
)

GUIDE = Path(__file__).resolve().parents[1] / "docs/guides/META_ANALYSIS_GUIDE.md"


def printed(value: float, digits: int) -> object:
    return pytest.approx(value, abs=0.5 * 10**-digits + 1e-9, rel=0)


# https://wviechtb.github.io/metadat/reference/dat.bcg.html: tpos, tneg, cpos, cneg, yi, vi.
BCG = (
    (4, 119, 11, 128, -0.8893, 0.3256),
    (6, 300, 29, 274, -1.5854, 0.1946),
    (3, 228, 11, 209, -1.3481, 0.4154),
    (62, 13536, 248, 12619, -1.4416, 0.0200),
    (33, 5036, 47, 5761, -0.2175, 0.0512),
    (180, 1361, 372, 1079, -0.7861, 0.0069),
    (8, 2537, 10, 619, -1.6209, 0.2230),
    (505, 87886, 499, 87892, 0.0120, 0.0040),
    (29, 7470, 45, 7232, -0.4694, 0.0564),
    (17, 1699, 65, 1600, -1.3713, 0.0730),
    (186, 50448, 141, 27197, -0.3394, 0.0124),
    (5, 2493, 3, 2338, 0.4459, 0.5325),
    (27, 16886, 29, 17825, -0.0173, 0.0714),
)
# https://wviechtb.github.io/metadat/reference/dat.normand1999.html:
# n1, m1, sd1, n2, m2, sd2, yi, vi.
STROKE = (
    (155, 55, 47, 156, 75, 64, -20.0, 40.5080),
    (31, 27, 7, 32, 29, 4, -2.0, 2.0806),
    (75, 64, 17, 71, 119, 29, -55.0, 15.6984),
    (18, 66, 20, 18, 137, 48, -71.0, 150.2222),
    (8, 14, 8, 13, 18, 11, -4.0, 17.3077),
    (57, 19, 7, 52, 18, 4, 1.0, 1.1673),
    (34, 52, 45, 33, 41, 34, 11.0, 94.5891),
    (110, 21, 16, 183, 31, 27, -10.0, 6.3109),
    (60, 30, 27, 52, 23, 20, 7.0, 19.8423),
)

# https://www.metafor-project.org/doku.php/analyses:raudenbush2009, dat.raudenbush1985:
# standardized mean differences (yi) and variances (vi) of 19 teacher-expectancy studies.
TEACHERS = (
    (0.03, 0.0156),
    (0.12, 0.0216),
    (-0.14, 0.0279),
    (1.18, 0.1391),
    (0.26, 0.1362),
    (-0.06, 0.0106),
    (-0.02, 0.0106),
    (-0.32, 0.0484),
    (0.27, 0.0269),
    (0.80, 0.0630),
    (0.54, 0.0912),
    (0.18, 0.0497),
    (-0.02, 0.0835),
    (0.23, 0.0841),
    (-0.18, 0.0253),
    (-0.06, 0.0279),
    (0.30, 0.0193),
    (0.07, 0.0088),
    (-0.07, 0.0303),
)


def _bcg() -> list[Effect]:
    return [log_risk_ratio(a, a + b, c, c + d) for a, b, c, d, _, _ in BCG]


@pytest.mark.parametrize(
    ("df", "t_975", "t_995", "chi_95", "chi_99"),
    [
        # NIST/SEMATECH e-Handbook 1.3.6.7.2 (t) and 1.3.6.7.4 (chi-square):
        # https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm and eda3674.htm
        (1, 12.706, 63.657, 3.841, 6.635),
        (2, 4.303, 9.925, 5.991, 9.210),
        (5, 2.571, 4.032, 11.070, 15.086),
        (12, 2.179, 3.055, 21.026, 26.217),
        (100, 1.984, 2.626, 124.342, 135.807),
    ],
)
def test_distributions_match_nist_critical_values(
    df: int, t_975: float, t_995: float, chi_95: float, chi_99: float
) -> None:
    assert t_critical(df) == printed(t_975, 3)
    assert t_critical(df, 0.99) == printed(t_995, 3)
    for critical, tail in ((chi_95, 0.05), (chi_99, 0.01)):
        assert chi_square_sf(critical - 5e-4, df) >= tail >= chi_square_sf(critical + 5e-4, df)


def test_distributions_match_closed_forms_in_both_tails() -> None:
    for x in (1e-6, 0.3, 1.0, 2.9, 3.1, 40.0, 900.0):
        assert chi_square_sf(x, 2) == pytest.approx(math.exp(-x / 2), rel=1e-12)
        terms = [(x / 2) ** power / math.factorial(power) for power in range(6)]
        assert chi_square_sf(x, 12) == pytest.approx(math.exp(-x / 2) * sum(terms), rel=1e-11)
        assert chi_square_sf(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)), rel=1e-11)
        assert t_two_sided_p(x, 1) == pytest.approx(2 * math.atan2(1, x) / math.pi, rel=1e-11)
        assert t_two_sided_p(-x, 2) == pytest.approx(
            2 / (math.sqrt(2 + x * x) * (math.sqrt(2 + x * x) + x)), rel=1e-11
        )
    assert chi_square_sf(0.0, 3) == t_two_sided_p(0.0, 3) == normal_two_sided_p(0.0) == 1.0
    assert normal_two_sided_p(normal_quantile(0.975)) == pytest.approx(0.05, rel=1e-12)
    assert t_critical(10**6) == pytest.approx(normal_quantile(0.975), abs=1e-5)


def test_bcg_risk_ratios_match_metafor_under_reml_and_fixed_effect() -> None:
    effects = _bcg()
    for effect, (*_, yi, vi) in zip(effects, BCG, strict=True):
        assert (effect.estimate, effect.variance) == (printed(yi, 4), printed(vi, 4))
    # rma(yi, vi), same page: tau^2 0.3132; -0.7145 (0.1798), z -3.9744, [-1.0669, -0.3622].
    tau2 = tau2_reml(effects)
    pooled = pool(effects, tau2)
    assert tau2 == printed(0.3132, 4)
    assert pooled.estimate == printed(-0.7145, 4)
    assert pooled.standard_error == printed(0.1798, 4)
    assert pooled.statistic == printed(-3.9744, 4)
    assert (pooled.low, pooled.high) == (printed(-1.0669, 4), printed(-0.3622, 4))
    spread = heterogeneity(effects)
    assert (spread.q, spread.df) == (printed(152.2330, 4), 12)
    assert spread.p_value < 1e-4
    # predict(res, transf=exp): 0.4894 [0.3441, 0.6962], prediction interval 0.1546 to 1.5490.
    assert math.exp(pooled.estimate) == printed(0.4894, 4)
    # metafor uses a normal quantile there; this module uses t(k - 1) as the Handbook does.
    low, high = prediction_interval(pooled, tau2)
    ratio = normal_quantile(0.975) / t_critical(12)
    center = (low + high) / 2
    assert math.exp(center - (high - low) / 2 * ratio) == printed(0.1546, 4)
    assert math.exp(center + (high - low) / 2 * ratio) == printed(1.5490, 4)
    # rma(..., method="FE") in https://wviechtb.github.io/metafor/reference/rma.uni.html
    fixed = pool(effects, 0.0)
    assert (fixed.estimate, fixed.standard_error) == (printed(-0.4303, 4), printed(0.0405, 4))
    assert fixed.statistic == printed(-10.6247, 4)
    assert (fixed.low, fixed.high) == (printed(-0.5097, 4), printed(-0.3509, 4))
    assert spread.i_squared == printed(92.12, 2)


@pytest.mark.parametrize(
    ("method", "tau", "mean", "error"),
    [
        # https://www.metafor-project.org/doku.php/analyses:dersimonian2007 (CLASP trials)
        ("PM", 0.3681, -0.3811, 0.2060),
        ("DL", 0.2323, -0.3240, 0.1540),
        ("REML", 0.1843, -0.2980, 0.1343),
    ],
)
def test_clasp_odds_ratios_match_dersimonian_and_kacker(
    method: str, tau: float, mean: float, error: float
) -> None:
    tables = (
        (5, 156, 8, 74),
        (5, 303, 17, 303),
        (12, 565, 9, 477),
        (69, 1570, 94, 1565),
        (9, 103, 11, 105),
        (313, 4659, 352, 4650),
    )
    effects = [log_odds_ratio(*table) for table in tables]
    tau2 = TAU2_ESTIMATORS[method](effects)  # type: ignore[index]
    pooled = pool(effects, tau2)
    assert math.sqrt(tau2) == printed(tau, 4)
    assert (pooled.estimate, pooled.standard_error) == (printed(mean, 4), printed(error, 4))


def test_stroke_mean_differences_match_metafor() -> None:
    raw = [mean_difference(m1, s1, n1, m2, s2, n2) for n1, m1, s1, n2, m2, s2, *_ in STROKE]
    for effect, (*_, yi, vi) in zip(raw, STROKE, strict=True):
        assert (effect.estimate, effect.variance) == (printed(yi, 4), printed(vi, 4))
    tau2 = tau2_reml(raw)
    pooled = pool(raw, tau2)
    assert tau2 == printed(684.6462, 4)
    assert (pooled.estimate, pooled.standard_error) == (printed(-15.1060, 4), printed(8.9466, 4))
    assert pooled.p_value == printed(0.0913, 4)
    assert heterogeneity(raw).q == printed(238.9158, 4)
    # rma(measure="SMD", ...) on the same page.
    standardized = [hedges_g(m1, s1, n1, m2, s2, n2) for n1, m1, s1, n2, m2, s2, *_ in STROKE]
    tau2 = tau2_reml(standardized)
    pooled = pool(standardized, tau2)
    assert tau2 == printed(0.7908, 4)
    assert (pooled.estimate, pooled.standard_error) == (printed(-0.5371, 4), printed(0.3087, 4))
    assert (pooled.low, pooled.high) == (printed(-1.1421, 4), printed(0.0679, 4))
    assert heterogeneity(standardized).q == printed(123.7293, 4)


def test_lidocaine_risk_differences_match_normand() -> None:
    # https://www.metafor-project.org/doku.php/analyses:normand1999, in percentage points.
    tables = (
        (2, 39, 1, 43),
        (4, 44, 4, 44),
        (6, 107, 4, 110),
        (7, 103, 5, 100),
        (7, 110, 3, 106),
        (11, 154, 4, 146),
    )
    effects = [risk_difference(*table) for table in tables]
    pooled = pool(effects, 0.0)
    assert 100 * pooled.estimate == printed(2.94, 2)
    assert (100 * pooled.low, 100 * pooled.high) == (printed(0.38, 2), printed(5.51, 2))
    assert heterogeneity(effects).q == printed(0.86, 2)
    # tau^2 is 0 there for REML and DL, so the random-effects result equals the fixed one.
    assert [estimate(effects) for estimate in TAU2_ESTIMATORS.values()] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("method", "interval", "mean", "error", "low", "high"),
    [
        # https://www.statsmodels.org/stable/examples/notebooks/generated/metaanalysis1.html
        ("DL", "wald", 0.358486, 0.105462, 0.151785, 0.565187),
        ("DL", "hksj", 0.358486, 0.090328, 0.126290, 0.590682),
        ("PM", "wald", 0.366419, 0.092390, 0.185338, 0.547500),
    ],
)
def test_supplied_effects_match_statsmodels_combine_effects(
    method: str, interval: str, mean: float, error: float, low: float, high: float
) -> None:
    published = (
        (0.094524, 0.182680),
        (0.277356, 0.176279),
        (0.366546, 0.225573),
        (0.664385, 0.102748),
        (0.461808, 0.208310),
        (0.185165, 0.153729),
    )
    effects = [Effect(estimate, error**2) for estimate, error in published]
    pooled = pool(effects, TAU2_ESTIMATORS[method](effects), interval=interval)  # type: ignore[index,arg-type]
    # The inputs are themselves rounded to six digits, so allow two units in the last one.
    actual = (pooled.estimate, pooled.standard_error, pooled.low, pooled.high)
    assert actual == pytest.approx((mean, error, low, high), abs=2e-6)
    if method == "DL":
        weights = (0.157529, 0.162828, 0.126223, 0.232734, 0.137949, 0.182736)
        assert [w / 100 for w in pooled.weights] == pytest.approx(weights, abs=2e-6)


def test_raudenbush_example_matches_dl_wald_and_hksj() -> None:
    effects = [Effect(yi, vi) for yi, vi in TEACHERS]
    tau2 = tau2_dersimonian_laird(effects)
    wald, hksj = pool(effects, tau2), pool(effects, tau2, interval="hksj")
    spread = heterogeneity(effects)
    assert tau2 == printed(0.026, 3)
    assert (wald.estimate, wald.standard_error) == (printed(0.089, 3), printed(0.056, 3))
    assert wald.p_value == printed(0.109, 3)
    assert (hksj.standard_error, hksj.statistic) == (printed(0.064, 3), printed(1.405, 3))
    assert (hksj.low, hksj.high) == (printed(-0.044, 3), printed(0.223, 3))
    assert (spread.q, spread.p_value) == (printed(35.830, 3), printed(0.007, 3))
    assert spread.i_squared == printed(49.76, 2)


# Output printed by metafor, compared digit for digit here and in the guide's table.
# BCG: dat.bcg page (REML) and rma.uni page (method="FE"); teachers: the raudenbush2009 page.
PUBLISHED = (
    ("BCG", "fixed", None, "152.2330", "92.12%", "-0.4303 [-0.5097, -0.3509]"),
    ("BCG", "random, REML", "0.3132", "152.2330", "92.22%", "-0.7145 [-1.0669, -0.3622]"),
    ("Teachers", "fixed", None, "35.830", "49.76%", "0.060 [-0.011, 0.132]"),
    ("Teachers", "random, REML", "0.019", "35.830", "41.86%", "0.084 [-0.018, 0.185]"),
    ("Teachers", "random, DL", "0.026", "35.830", "49.76%", "0.089 [-0.020, 0.199]"),
)


@pytest.mark.parametrize(
    ("data", "model", "tau2_text", "q_text", "i2_text", "pooled_text"), PUBLISHED
)
def test_two_published_examples_agree_to_every_printed_digit(
    data: str, model: str, tau2_text: str | None, q_text: str, i2_text: str, pooled_text: str
) -> None:
    effects = _bcg() if data == "BCG" else [Effect(yi, vi) for yi, vi in TEACHERS]
    method = model.removeprefix("random, ")
    tau2 = 0.0 if model == "fixed" else TAU2_ESTIMATORS[method](effects)  # type: ignore[index]
    pooled, spread = pool(effects, tau2), heterogeneity(effects)
    digits = 4 if data == "BCG" else 3
    limits = f"[{pooled.low:.{digits}f}, {pooled.high:.{digits}f}]"
    assert f"{pooled.estimate:.{digits}f} {limits}" == pooled_text
    assert f"{spread.q:.{digits}f}" == q_text
    if tau2_text is not None:
        assert f"{tau2:.{digits}f}" == tau2_text
    ours = f"{spread.i_squared:.2f}%"
    if method == "REML":
        # metafor derives this one from tau^2 and a typical variance, (k - 1) / C, instead of Q.
        # It stops iterating at steps below 1e-5, which moves I^2 by up to 0.013 points here.
        weights = [1 / effect.variance for effect in effects]
        typical = spread.df / (sum(weights) - sum(w * w for w in weights) / sum(weights))
        assert 100 * tau2 / (tau2 + typical) == pytest.approx(float(i2_text[:-1]), abs=0.018)
    else:
        assert ours == i2_text
    cells = (data, model, tau2_text or "none", q_text, pooled_text, i2_text, ours)
    assert f"| {' | '.join(cells)} |" in GUIDE.read_text(encoding="utf-8")


def test_estimators_keep_small_weights_beside_a_dominant_one() -> None:
    # By hand: mean 0 and Q = 4 + 4. With weights W, 1, 1 and W huge, the DL denominator
    # sum(w) - sum(w^2)/sum(w) tends to 4, so tau^2 = (8 - 2)/4.
    effects = [Effect(5.0, 1e-18), Effect(7.0, 1.0), Effect(3.0, 1.0)]
    assert tau2_dersimonian_laird(effects) == pytest.approx(1.5, rel=1e-9)
    # At tau^2 = t, Q(t) = 2 * 4/(1 + t) must equal 2, so Paule-Mandel gives 3.
    assert tau2_paule_mandel(effects) == pytest.approx(3.0, rel=1e-9)
    # REML maximizes -(ln(1 + t) + ln(1 + 3t) + 8/(1 + t))/2, so 6t^2 - 14t - 4 = 0.
    assert tau2_reml(effects) == pytest.approx((7 + math.sqrt(73)) / 6, rel=1e-9)
    far = [Effect(effect.estimate + 1e9, effect.variance) for effect in effects]
    assert heterogeneity(far).q == pytest.approx(8.0, rel=1e-6)


@pytest.mark.parametrize(
    ("studies", "tau2", "mean", "error"),
    [
        # The likelihood dips just above 0 and is highest at 0.1715, below the smallest variance.
        (((0.0, 1.0), (0.0, 1.0), (3.664, 3.3)), 0.1715243, 0.52898, 0.70795),
        # One maximum lies at 2.42168; the higher one at 7.20051.
        (((-4.82, 1.0), (-3.18, 1.0), (6.7, 4.8**2)), 7.20051, -2.72243, 1.90018),
    ],
)
def test_reml_finds_the_higher_of_two_maxima(
    studies: tuple[tuple[float, float], ...], tau2: float, mean: float, error: float
) -> None:
    # Expected values located in 80-digit arithmetic with mpmath.
    effects = [Effect(estimate, variance) for estimate, variance in studies]
    assert tau2_reml(effects) == pytest.approx(tau2, rel=1e-6)
    pooled = pool(effects, tau2_reml(effects))
    assert (pooled.estimate, pooled.standard_error) == (printed(mean, 4), printed(error, 4))


def test_hksj_refuses_estimates_that_differ_only_by_rounding() -> None:
    # Both differences are 0.1; in floating point 0.2 - 0.1 and 0.3 - 0.2 are not equal.
    effects = [risk_difference(2, 10, 1, 10), risk_difference(3, 10, 2, 10)]
    assert effects[0].estimate != effects[1].estimate
    with pytest.raises(ZeroDivisionError):
        pool(effects, 0.0, interval="hksj")


def test_pooled_mean_keeps_a_small_estimate_between_large_ones_in_any_order() -> None:
    for order in permutations((1e12, -1e12, 3e-5)):
        assert pool([Effect(value, 1.0) for value in order], 0.0).estimate == pytest.approx(1e-5)


def test_hedges_correction_approaches_one_in_very_large_studies() -> None:
    # The correction is 1 - 3/(4 df - 1) up to terms in 1/df^2, so g is 1 - 7.5e-10 here.
    effect = hedges_g(1.0, 1.0, 500_000_000, 0.0, 1.0, 500_000_000)
    assert effect.estimate == pytest.approx(1.0, abs=1e-9)


def test_reml_is_not_disturbed_by_an_extremely_imprecise_outlier() -> None:
    three = [Effect(0.0, 1.0), Effect(2.0, 1.0), Effect(5.0, 4.0)]
    # The fourth study has practically no weight and adds a constant to the likelihood, so the
    # maximum stays where it is: 3.0669, located in 80-digit arithmetic with mpmath.
    for effects in (three, [*three, Effect(1e12, 1e24)]):
        tau2 = tau2_reml(effects)
        assert tau2 == printed(3.0669, 4)
        assert pool(effects, tau2).standard_error == printed(1.257, 3)


def test_estimators_survive_extreme_precision_and_identical_estimates() -> None:
    lopsided = [Effect(0.0, 1e-18), Effect(1.0, 1.0), Effect(-1.0, 1.0)]
    same = [Effect(0.4, 0.1), Effect(0.4, 0.2)]
    for estimate in TAU2_ESTIMATORS.values():
        assert estimate(same) == 0.0
        assert 0.0 <= estimate(lopsided) < 2.0
    with pytest.raises(ZeroDivisionError):
        pool(same, 0.0, interval="hksj")


def test_tau_squared_scales_with_the_square_of_the_unit() -> None:
    effects = _bcg()
    scaled = [Effect(1000 * effect.estimate, 1e6 * effect.variance) for effect in effects]
    assert tau2_reml(scaled) == pytest.approx(1e6 * tau2_reml(effects), rel=1e-9)
    assert tau2_paule_mandel(scaled) == pytest.approx(1e6 * tau2_paule_mandel(effects), rel=1e-9)

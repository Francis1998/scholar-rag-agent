"""Pairwise meta-analysis arithmetic in pure Python: effects, tau-squared and pooling.

Everything here works on the analysis scale: natural logarithms for ratio measures, the
original units for differences. Formulas follow the Cochrane Handbook chapter 10 and the
metafor documentation; ``tests/test_meta_statistics.py`` compares each one with published
output. Inputs are assumed finite and already validated by ``storage.meta_analysis``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

Tau2Method = Literal["REML", "DL", "PM"]
IntervalMethod = Literal["wald", "hksj"]

_EPSILON = 1e-15
_TINY = 1e-300
_MAX_TERMS = 10_000
_NORMAL = NormalDist()


def normal_quantile(probability: float) -> float:
    """Standard normal quantile."""
    return _NORMAL.inv_cdf(probability)


def normal_two_sided_p(statistic: float) -> float:
    """P(|Z| >= |statistic|), accurate far into the tail."""
    return math.erfc(abs(statistic) / math.sqrt(2.0))


def _continued_fraction(term: Callable[[int], tuple[float, float]], first: float) -> float:
    """Evaluate ``first + a1/(b1 + a2/(b2 + ...))`` with the modified Lentz algorithm."""
    value = first if first != 0.0 else _TINY
    c, d = value, 0.0
    for index in range(1, _MAX_TERMS):
        a, b = term(index)
        d = b + a * d
        d = 1.0 / (d if d != 0.0 else _TINY)
        c = b + a / c
        c = c if c != 0.0 else _TINY
        delta = c * d
        value *= delta
        if abs(delta - 1.0) < _EPSILON:
            return value
    raise ArithmeticError("The continued fraction did not converge.")


def chi_square_sf(statistic: float, df: int) -> float:
    """P(X >= statistic) for a chi-square variable: the regularized upper gamma function."""
    if df < 1:
        raise ValueError("Chi-square needs at least one degree of freedom.")
    if statistic <= 0.0:
        return 1.0
    shape, x = df / 2.0, statistic / 2.0
    scale = math.exp(shape * math.log(x) - x - math.lgamma(shape))
    if x < shape + 1.0:
        term = total = 1.0 / shape
        for index in range(1, _MAX_TERMS):
            term *= x / (shape + index)
            total += term
            if term < total * _EPSILON:
                return min(1.0, max(0.0, 1.0 - scale * total))
        raise ArithmeticError("The incomplete gamma series did not converge.")
    fraction = _continued_fraction(
        lambda n: (-n * (n - shape), x + 2 * n + 1.0 - shape), x + 1.0 - shape
    )
    return min(1.0, scale / fraction)


def _incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _incomplete_beta(1.0 - x, b, a)

    def term(index: int) -> tuple[float, float]:
        half = index // 2
        if index % 2 == 0:
            numerator = half * (b - half) * x / ((a + index - 1.0) * (a + index))
        else:
            numerator = -(a + half) * (a + b + half) * x / ((a + index - 1.0) * (a + index))
        return numerator, 1.0

    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    return front / (a * _continued_fraction(term, 1.0))


def t_two_sided_p(statistic: float, df: int) -> float:
    """P(|T| >= |statistic|) for Student's t with ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("Student's t needs at least one degree of freedom.")
    square = statistic * statistic
    if square < df:
        return 1.0 - _incomplete_beta(square / (df + square), 0.5, df / 2.0)
    return _incomplete_beta(df / (df + square), df / 2.0, 0.5)


def t_critical(df: int, confidence: float = 0.95) -> float:
    """The positive value that ``|T|`` exceeds with probability ``1 - confidence``."""
    alpha = 1.0 - confidence
    low, high = 0.0, 1.0
    while t_two_sided_p(high, df) > alpha:
        low, high = high, high * 2.0
    for _ in range(200):
        middle = (low + high) / 2.0
        if middle in (low, high):
            break
        if t_two_sided_p(middle, df) > alpha:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


@dataclass(frozen=True)
class Effect:
    """One study's estimate on the analysis scale and its sampling variance."""

    estimate: float
    variance: float


def log_risk_ratio(a: float, n1: float, c: float, n2: float) -> Effect:
    """Log risk ratio from events ``a`` of ``n1`` and ``c`` of ``n2``."""
    return Effect(math.log((a / n1) / (c / n2)), 1 / a - 1 / n1 + 1 / c - 1 / n2)


def log_odds_ratio(a: float, n1: float, c: float, n2: float) -> Effect:
    """Log odds ratio with Woolf's variance."""
    b, d = n1 - a, n2 - c
    return Effect(math.log((a * d) / (b * c)), 1 / a + 1 / b + 1 / c + 1 / d)


def risk_difference(a: float, n1: float, c: float, n2: float) -> Effect:
    """Risk difference with the unpooled binomial variance."""
    p1, p2 = a / n1, c / n2
    return Effect(p1 - p2, p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


def mean_difference(m1: float, sd1: float, n1: int, m2: float, sd2: float, n2: int) -> Effect:
    """Mean difference without assuming equal variances (metafor ``MD``, ``vtype="LS"``)."""
    return Effect(m1 - m2, sd1**2 / n1 + sd2**2 / n2)


def hedges_g(m1: float, sd1: float, n1: int, m2: float, sd2: float, n2: int) -> Effect:
    """Hedges' g with the exact gamma-function correction (metafor ``SMD``, ``vtype="LS"``)."""
    df = n1 + n2 - 2
    pooled = math.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / df)
    correction = math.exp(math.lgamma(df / 2) - math.lgamma((df - 1) / 2)) / math.sqrt(df / 2)
    estimate = correction * (m1 - m2) / pooled
    return Effect(estimate, 1 / n1 + 1 / n2 + estimate**2 / (2 * (n1 + n2)))


def _weighted(effects: Sequence[Effect], tau2: float) -> tuple[list[float], float, float]:
    """Inverse-variance weights, their sum and the weighted mean."""
    weights = [1.0 / (effect.variance + tau2) for effect in effects]
    total = math.fsum(weights)
    mean = (
        math.fsum(w * effect.estimate for w, effect in zip(weights, effects, strict=True)) / total
    )
    return weights, total, mean


def _generalized_q(effects: Sequence[Effect], tau2: float) -> float:
    weights, _, mean = _weighted(effects, tau2)
    return math.fsum(
        w * (effect.estimate - mean) ** 2 for w, effect in zip(weights, effects, strict=True)
    )


def tau2_dersimonian_laird(effects: Sequence[Effect]) -> float:
    """The moment estimator of DerSimonian and Laird (1986), truncated at zero."""
    weights, total, _ = _weighted(effects, 0.0)
    # Equal to total - sum(w^2)/total, without subtracting two nearly equal numbers.
    scale = math.fsum(w * ((total - w) / total) for w in weights)
    excess = _generalized_q(effects, 0.0) - (len(effects) - 1)
    return max(0.0, excess / scale) if scale > 0.0 else 0.0


def tau2_paule_mandel(effects: Sequence[Effect]) -> float:
    """The tau-squared at which the generalized Q statistic equals its expectation, k - 1."""
    expected = len(effects) - 1
    if _generalized_q(effects, 0.0) <= expected:
        return 0.0
    low, high = 0.0, max(effect.variance for effect in effects)
    while _generalized_q(effects, high) > expected:
        low, high = high, high * 2.0
    for _ in range(300):
        middle = (low + high) / 2.0
        if middle in (low, high):
            break
        if _generalized_q(effects, middle) > expected:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _restricted_log_likelihood(effects: Sequence[Effect], tau2: float) -> float:
    _, total, _ = _weighted(effects, tau2)
    return -0.5 * (
        math.fsum(math.log(effect.variance + tau2) for effect in effects)
        + math.log(total)
        + _generalized_q(effects, tau2)
    )


def tau2_reml(effects: Sequence[Effect]) -> float:
    """Restricted maximum likelihood: a grid start, then Fisher scoring (Viechtbauer 2005).

    The grid (zero and powers of two) guards against stopping at a poor local maximum.
    """
    estimates = [effect.estimate for effect in effects]
    center = math.fsum(estimates) / len(estimates)
    spread = math.fsum((y - center) ** 2 for y in estimates) / (len(estimates) - 1)
    if spread == 0.0:
        return 0.0
    grid = [0.0, *(spread * 2.0**power for power in range(-30, 7))]
    best = max(grid, key=lambda value: _restricted_log_likelihood(effects, value))
    tau2 = best
    for _ in range(500):
        weights, total, mean = _weighted(effects, tau2)
        s2 = math.fsum(w * w for w in weights)
        s3 = math.fsum(w**3 for w in weights)
        score = math.fsum(
            (w * (y - mean)) ** 2 for w, y in zip(weights, estimates, strict=True)
        ) - math.fsum(w * ((total - w) / total) for w in weights)
        information = s2 - 2.0 * s3 / total + (s2 / total) ** 2
        if information <= 0.0:
            break
        updated = max(0.0, tau2 + score / information)
        settled = abs(updated - tau2) <= 1e-12 * (updated + spread)
        tau2 = updated
        if settled:
            break
    if _restricted_log_likelihood(effects, tau2) < _restricted_log_likelihood(effects, best):
        return best
    return tau2


TAU2_ESTIMATORS: dict[Tau2Method, Callable[[Sequence[Effect]], float]] = {
    "REML": tau2_reml,
    "DL": tau2_dersimonian_laird,
    "PM": tau2_paule_mandel,
}


@dataclass(frozen=True)
class Pooled:
    """A pooled estimate on the analysis scale with its test and interval."""

    estimate: float
    standard_error: float
    low: float
    high: float
    statistic: float
    df: int | None
    p_value: float
    weights: tuple[float, ...]


@dataclass(frozen=True)
class Heterogeneity:
    """Cochran's Q against the inverse-variance fixed-effect mean, and derived measures."""

    q: float
    df: int
    p_value: float
    i_squared: float


def heterogeneity(effects: Sequence[Effect]) -> Heterogeneity:
    """Cochran's Q, its chi-square p-value and ``I^2 = max(0, (Q - df) / Q)`` in percent."""
    q, df = _generalized_q(effects, 0.0), len(effects) - 1
    share = max(0.0, (q - df) / q) if q > 0.0 else 0.0
    return Heterogeneity(q=q, df=df, p_value=chi_square_sf(q, df), i_squared=100.0 * share)


def pool(effects: Sequence[Effect], tau2: float, *, interval: IntervalMethod = "wald") -> Pooled:
    """Pool two or more effects with weights ``1 / (variance + tau2)`` and a 95% interval.

    ``hksj`` is the Hartung-Knapp-Sidik-Jonkman variance with a t reference (k - 1 df).
    """
    if len(effects) < 2:
        raise ValueError("Pooling needs at least two effects.")
    if interval == "hksj" and len({effect.estimate for effect in effects}) == 1:
        raise ZeroDivisionError("The interval has no width because every estimate is identical.")
    weights, total, mean = _weighted(effects, tau2)
    df = None
    if interval == "hksj":
        df = len(effects) - 1
        error = math.sqrt(_generalized_q(effects, tau2) / (df * total))
        critical = t_critical(df)
    else:
        error = math.sqrt(1.0 / total)
        critical = normal_quantile(0.975)
    statistic = mean / error
    return Pooled(
        estimate=mean,
        standard_error=error,
        low=mean - critical * error,
        high=mean + critical * error,
        statistic=statistic,
        df=df,
        p_value=normal_two_sided_p(statistic) if df is None else t_two_sided_p(statistic, df),
        weights=tuple(100.0 * w / total for w in weights),
    )


def prediction_interval(pooled: Pooled, tau2: float) -> tuple[float, float]:
    """``M +/- t(k-1) * sqrt(tau^2 + SE(M)^2)``, Cochrane Handbook section 10.10.4.3."""
    df = len(pooled.weights) - 1
    half = t_critical(df) * math.sqrt(tau2 + pooled.standard_error**2)
    return pooled.estimate - half, pooled.estimate + half

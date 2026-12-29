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
from itertools import accumulate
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
    if df < 1_000_000:
        correction = math.exp(math.lgamma(df / 2) - math.lgamma((df - 1) / 2)) / math.sqrt(df / 2)
    else:
        # The two logarithms are now so large that their difference loses digits.
        correction = 1 - 3 / (4 * df - 1)
    estimate = correction * (m1 - m2) / pooled
    return Effect(estimate, 1 / n1 + 1 / n2 + estimate**2 / (2 * (n1 + n2)))


@dataclass(frozen=True)
class _Weighted:
    """Inverse-variance weights with their sum, the weighted mean and each deviation from it."""

    weights: list[float]
    total: float
    mean: float
    residuals: list[float]


def _weighted(effects: Sequence[Effect], tau2: float) -> _Weighted:
    """Weights, their mean, and deviations measured from the heaviest study.

    Subtracting a rounded mean from the estimates loses a deviation that is tiny beside them,
    yet a very large weight can make that deviation matter. The mean itself is summed from the
    original estimates, because measuring from a large one would erase a small one.
    """
    weights = [1.0 / (effect.variance + tau2) for effect in effects]
    total = math.fsum(weights)
    mean = (
        math.fsum(w * effect.estimate for w, effect in zip(weights, effects, strict=True)) / total
    )
    origin = effects[max(range(len(effects)), key=weights.__getitem__)].estimate
    offsets = [effect.estimate - origin for effect in effects]
    shift = math.fsum(w * offset for w, offset in zip(weights, offsets, strict=True)) / total
    return _Weighted(weights, total, mean, [offset - shift for offset in offsets])


def _sums_of_others(values: Sequence[float]) -> list[float]:
    """For each value the sum of all others, without subtracting it from the total."""
    before = [0.0, *accumulate(values)]
    after = [0.0, *accumulate(reversed(values))][::-1]
    return [before[index] + after[index + 1] for index in range(len(values))]


def _generalized_q(effects: Sequence[Effect], tau2: float) -> float:
    fit = _weighted(effects, tau2)
    return math.fsum(w * r**2 for w, r in zip(fit.weights, fit.residuals, strict=True))


def tau2_dersimonian_laird(effects: Sequence[Effect]) -> float:
    """The moment estimator of DerSimonian and Laird (1986), truncated at zero."""
    fit = _weighted(effects, 0.0)
    # sum(w) - sum(w^2)/sum(w) loses every small weight when one study dominates. The same
    # number is the sum over i of w_i * (sum of the other weights) / sum(w): only additions.
    others = _sums_of_others(fit.weights)
    scale = math.fsum(w * (o / fit.total) for w, o in zip(fit.weights, others, strict=True))
    excess = _generalized_q(effects, 0.0) - (len(effects) - 1)
    return max(0.0, excess / scale)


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
    return -0.5 * (
        math.fsum(math.log(effect.variance + tau2) for effect in effects)
        + math.log(_weighted(effects, tau2).total)
        + _generalized_q(effects, tau2)
    )


def _restricted_score(effects: Sequence[Effect], tau2: float) -> float:
    """Twice the derivative of the restricted log-likelihood; zero at its maximum."""
    fit = _weighted(effects, tau2)
    others = _sums_of_others(fit.weights)
    return math.fsum(
        (w * r) ** 2 for w, r in zip(fit.weights, fit.residuals, strict=True)
    ) - math.fsum(w * (o / fit.total) for w, o in zip(fit.weights, others, strict=True))


def tau2_reml(effects: Sequence[Effect]) -> float:
    """Restricted maximum likelihood: find every local maximum, then keep the most likely.

    A maximum lies where the score changes from positive to negative. Its sign is reliable even
    where the likelihood is so flat that rounding hides the difference between two values.
    """
    estimates = [effect.estimate for effect in effects]
    center = math.fsum(estimates) / len(estimates)
    spread = math.fsum((y - center) ** 2 for y in estimates) / (len(estimates) - 1)
    if spread == 0.0:
        return 0.0
    rising = _restricted_score(effects, 0.0) > 0.0
    maxima = [] if rising else [0.0]
    low, high = 0.0, min(effect.variance for effect in effects) / 4.0
    while rising or low < 1024.0 * spread:
        was_rising, rising = rising, _restricted_score(effects, high) > 0.0
        if was_rising and not rising:
            maxima.append(_falling_score(effects, low, high))
        low, high = high, high * 2.0
    return max(maxima, key=lambda value: _restricted_log_likelihood(effects, value))


def _falling_score(effects: Sequence[Effect], low: float, high: float) -> float:
    """Halve an interval whose score is positive at ``low`` and not at ``high``."""
    for _ in range(300):
        middle = (low + high) / 2.0
        if middle in (low, high):
            break
        if _restricted_score(effects, middle) > 0.0:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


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
    fit = _weighted(effects, tau2)
    total, mean = fit.total, fit.mean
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
        weights=tuple(100.0 * w / total for w in fit.weights),
    )


def prediction_interval(pooled: Pooled, tau2: float) -> tuple[float, float]:
    """``M +/- t(k-1) * sqrt(tau^2 + SE(M)^2)``, Cochrane Handbook section 10.10.4.3."""
    df = len(pooled.weights) - 1
    half = t_critical(df) * math.sqrt(tau2 + pooled.standard_error**2)
    return pooled.estimate - half, pooled.estimate + half

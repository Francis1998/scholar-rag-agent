"""Pairwise meta-analysis of supplied or extracted study data, with stated methods and limits.

``analyze_studies`` works on numbers in the request. ``analyze_collection`` reads the final
values of a collection's evidence table, so each number keeps its verified quotes. Both are
read-only. Whether the studies are similar enough to pool is left to the reviewer. With
``sensitivity`` the result also says how it changes without each study, and gives Egger's test.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from storage.data_extraction import (
    EvidenceRow,
    ExtractedValue,
    FieldKey,
    FormVersion,
    SourceQuote,
    SQLiteDataExtraction,
)
from storage.document_catalog import Identity
from storage.meta_statistics import (
    ROUNDING,
    TAU2_ESTIMATORS,
    Effect,
    Heterogeneity,
    IntervalMethod,
    Pooled,
    Tau2Method,
    WorkLimit,
    WorkLimitError,
    egger_regression,
    hedges_g,
    heterogeneity,
    log_odds_ratio,
    log_risk_ratio,
    mean_difference,
    normal_quantile,
    pool,
    prediction_interval,
    risk_difference,
    tau2_reml,
)
from storage.paper_collections import CollectionError, CollectionId, CollectionName, Revision
from storage.prisma_render import display_text

MAX_STUDIES = 200
MAX_LABEL = 200
MAX_COUNT = 10**9
MAX_MAGNITUDE = 1e12
MIN_SPREAD = 1e-9
# These bounds keep every interval limit far inside the range of math.exp.
MAX_RATIO = 1e9
MAX_LOG_ERROR = 100.0
MIN_PREDICTION_STUDIES = 3
FEW_STUDIES = 5
MIN_SENSITIVITY_STUDIES = 3
MIN_ASYMMETRY_STUDIES = 10
# REML steps (one study at one value of tau-squared) for all leave-one-out fits together. 200
# ordinary studies need 5 to 12 million; at about 4 million a second the limit is some 5 seconds.
MAX_REFIT_WORK = 20_000_000

EffectMeasure = Literal[
    "risk_ratio",
    "odds_ratio",
    "risk_difference",
    "mean_difference",
    "standardized_mean_difference",
    "hazard_ratio",
]
PoolingModel = Literal["random", "fixed"]
InputName = Literal[
    "events_treatment",
    "total_treatment",
    "events_control",
    "total_control",
    "mean_treatment",
    "sd_treatment",
    "mean_control",
    "sd_control",
    "estimate",
    "standard_error",
    "ci_low",
    "ci_high",
]
ExclusionCode = Literal[
    "no_events_in_either_arm",
    "all_events_in_both_arms",
    "not_extracted",
    "missing_value",
    "source_changed",
]

RATIO_MEASURES: frozenset[EffectMeasure] = frozenset({"risk_ratio", "odds_ratio", "hazard_ratio"})
COUNT_MEASURES: frozenset[EffectMeasure] = frozenset(
    {"risk_ratio", "odds_ratio", "risk_difference"}
)
CONTINUOUS_MEASURES: frozenset[EffectMeasure] = frozenset(
    {"mean_difference", "standardized_mean_difference"}
)
MEASURE_LABELS: dict[EffectMeasure, tuple[str, str]] = {
    "risk_ratio": ("Risk ratio", "RR"),
    "odds_ratio": ("Odds ratio", "OR"),
    "risk_difference": ("Risk difference", "RD"),
    "mean_difference": ("Mean difference", "MD"),
    "standardized_mean_difference": ("Standardized mean difference (Hedges' g)", "SMD"),
    "hazard_ratio": ("Hazard ratio", "HR"),
}
TAU2_LABELS: dict[Tau2Method, str] = {
    "REML": "restricted maximum likelihood (REML)",
    "DL": "DerSimonian-Laird (DL)",
    "PM": "Paule-Mandel (PM)",
}
_COUNT_INPUTS = frozenset(
    {"events_treatment", "total_treatment", "events_control", "total_control"}
)
_CONTINUOUS_INPUTS = frozenset(
    {
        "mean_treatment",
        "sd_treatment",
        "total_treatment",
        "mean_control",
        "sd_control",
        "total_control",
    }
)
# Numbers on one scale; a unit stated for one of them in the form must hold for all.
_SAME_UNIT: tuple[tuple[InputName, ...], ...] = (
    ("mean_treatment", "sd_treatment", "mean_control", "sd_control"),
    ("estimate", "standard_error", "ci_low", "ci_high"),
)
_PERCENT = re.compile(r"[%\u066a]|\bper\s*cent(?!i)|\bpct\b")
_ARM_TOTALS = frozenset({"total_treatment", "total_control"})
_ERROR_INPUTS = frozenset({"estimate", "standard_error"})
_INTERVAL_INPUTS = frozenset({"estimate", "ci_low", "ci_high"})

COMPARABILITY_CAUTION = (
    "A pooled estimate is meaningful only if the studies are similar enough in population, "
    "intervention, comparator, outcome and design. This software does not check that; the "
    "reviewer decides."
)
ASYMMETRY_CAUTION = (
    "An asymmetric funnel plot has several possible causes: selective reporting, weaker methods in "
    "small studies, real differences between small and large studies, an artefact of the effect "
    "measure, or chance. Neither the plot nor Egger's test can tell which one applies "
    "(Cochrane Handbook, 13.3.4)."
)
FEW_STUDIES_CAUTION = (
    "Fewer than 10 studies: the Cochrane Handbook (13.3.4.4) advises against tests for funnel "
    "plot asymmetry here, because their power is too low to tell chance from real asymmetry."
)
# Measures whose standard error is computed from the same numbers as the effect itself.
_TIED_ERROR_CAUTIONS: dict[EffectMeasure, str] = {
    "odds_ratio": (
        "The standard error of a log odds ratio depends on the odds ratio, most strongly when "
        "effects are large, so Egger's test can report asymmetry that is only an artefact. The "
        "Cochrane Handbook (13.3.4.4) does not recommend it for odds ratios; it names the "
        "Harbord and Peters tests, which this software does not provide."
    ),
    "standardized_mean_difference": (
        "The standard error of a standardized mean difference grows with the difference itself, so "
        "Egger's test can report asymmetry that is only an artefact. The Cochrane Handbook "
        "(13.3.4.4) does not recommend it for this measure."
    ),
    "risk_ratio": (
        "The standard error of a log risk ratio depends on the same event counts as the ratio, so "
        "part of any asymmetry in Egger's test can be an artefact, above all when effects are "
        "large or events rare."
    ),
    "risk_difference": (
        "The standard error of a risk difference depends on the same risks as the difference, so "
        "part of any asymmetry in Egger's test can be an artefact, above all when risks are near "
        "0 or 1."
    ),
}


def _line(value: str) -> str:
    if not value.strip() or display_text(value, len(value)) != value:
        raise ValueError(
            "Use one nonblank line without control characters or surrounding or repeated spaces."
        )
    return value


Text = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_LABEL),
    AfterValidator(_line),
]
ShortText = Annotated[
    str, StringConstraints(strict=True, min_length=1, max_length=40), AfterValidator(_line)
]
Events = Annotated[int, Field(strict=True, ge=0, le=MAX_COUNT)]
Participants = Annotated[int, Field(strict=True, ge=1, le=MAX_COUNT)]
Number = Annotated[
    float, Field(strict=True, allow_inf_nan=False, ge=-MAX_MAGNITUDE, le=MAX_MAGNITUDE)
]
Spread = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=MIN_SPREAD, le=MAX_MAGNITUDE)]
ConfidenceLevel = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.5, le=0.999)]


class CountData(BaseModel):
    """Participants with the event and participants analysed, per arm (a 2x2 table)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    events_treatment: Events
    total_treatment: Participants
    events_control: Events
    total_control: Participants

    @model_validator(mode="after")
    def possible(self) -> Self:
        if self.events_treatment > self.total_treatment or self.events_control > self.total_control:
            raise ValueError("An arm cannot have more participants with the event than its total.")
        return self


class ContinuousData(BaseModel):
    """Mean, standard deviation (not standard error) and participants, per arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean_treatment: Number
    sd_treatment: Spread
    total_treatment: Annotated[int, Field(strict=True, ge=2, le=MAX_COUNT)]
    mean_control: Number
    sd_control: Spread
    total_control: Annotated[int, Field(strict=True, ge=2, le=MAX_COUNT)]


class EffectData(BaseModel):
    """A published effect with either its standard error or its confidence interval.

    Ratios and their limits are given as ratios; ``standard_error`` is then that of the
    natural logarithm of the ratio. A risk difference is a proportion between -1 and 1; only
    its confidence limits may lie outside that range.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    measure: EffectMeasure
    estimate: Number
    standard_error: Spread | None = None
    ci_low: Number | None = None
    ci_high: Number | None = None
    confidence_level: ConfidenceLevel = 0.95

    @model_validator(mode="after")
    def one_uncertainty(self) -> Self:
        limits = (self.ci_low, self.ci_high)
        if (self.standard_error is None) == (limits == (None, None)) or (
            (self.ci_low is None) != (self.ci_high is None)
        ):
            raise ValueError("Give either standard_error or both ci_low and ci_high, not both.")
        if self.measure == "risk_difference" and abs(self.estimate) > 1:
            raise ValueError("A risk difference must be between -1 and 1, not in percent.")
        ratio = self.measure in RATIO_MEASURES
        values = [value for value in (self.estimate, *limits) if value is not None]
        if ratio and not all(1 / MAX_RATIO <= value <= MAX_RATIO for value in values):
            raise ValueError("Ratios and their limits must be between 1e-9 and 1e9.")
        if ratio and self.standard_error is not None and self.standard_error > MAX_LOG_ERROR:
            raise ValueError("The standard error of a log ratio cannot exceed 100.")
        if self.ci_low is not None and self.ci_high is not None:
            if not self.ci_low <= self.estimate <= self.ci_high:
                raise ValueError("The estimate must lie within its confidence interval.")
            low, high = (_analysis(self.measure, limit) for limit in (self.ci_low, self.ci_high))
            if high - low < MIN_SPREAD:
                raise ValueError("The confidence interval must have a positive width.")
        return self


class StudyData(BaseModel):
    """Exactly one kind of input per study."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    counts: CountData | None = None
    continuous: ContinuousData | None = None
    effect: EffectData | None = None

    @model_validator(mode="after")
    def exactly_one(self) -> Self:
        if sum(item is not None for item in (self.counts, self.continuous, self.effect)) != 1:
            raise ValueError("Give exactly one of counts, continuous or effect.")
        return self


class StudyInput(StudyData):
    """One study's label and data."""

    label: Text


class SynthesisOptions(BaseModel):
    """The reviewer's choices; every one is repeated in the result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: Text = "Meta-analysis"
    measure: EffectMeasure
    model: PoolingModel = "random"
    tau2_method: Tau2Method = "REML"
    interval_method: IntervalMethod = "wald"
    continuity_correction: Annotated[
        float, Field(strict=True, allow_inf_nan=False, ge=0.001, le=1.0)
    ] = 0.5
    treatment_label: ShortText = "Treatment"
    control_label: ShortText = "Control"
    left_label: ShortText | None = None
    right_label: ShortText | None = None

    @model_validator(mode="after")
    def compatible(self) -> Self:
        if self.model == "fixed" and self.interval_method == "hksj":
            raise ValueError("The hksj interval belongs to the random-effects model.")
        return self


class SynthesisRequest(SynthesisOptions):
    """What both requests share. ``sensitivity`` adds leave-one-out results and Egger's test."""

    sensitivity: Annotated[bool, Field(strict=True)] = False


class MetaAnalysisRequest(SynthesisRequest):
    """Studies whose numbers are supplied by the caller."""

    studies: tuple[StudyInput, ...] = Field(min_length=1, max_length=MAX_STUDIES)


class CollectionMetaAnalysisRequest(SynthesisRequest):
    """Which extraction-form fields hold each number for a collection's included papers.

    ``confidence_level`` is that of every extracted interval; 0.95 is used when it is omitted.
    """

    collection_revision: Revision
    form_version: FormVersion | None = None
    fields: dict[InputName, FieldKey]
    label_field: FieldKey | None = None
    confidence_level: ConfidenceLevel | None = None

    @model_validator(mode="after")
    def complete_mapping(self) -> Self:
        names = frozenset(self.fields)
        if names not in (_COUNT_INPUTS, _CONTINUOUS_INPUTS, _ERROR_INPUTS, _INTERVAL_INPUTS):
            raise ValueError(
                "Map one complete set: events and totals per arm; mean, sd and total per arm; "
                "estimate and standard_error; or estimate, ci_low and ci_high."
            )
        for key in self.fields.values():
            users = {name for name, other in self.fields.items() if other == key}
            if len(users) > 1 and users != _ARM_TOTALS:
                raise ValueError("Only the two arm totals may share an extraction field.")
        if self.confidence_level is not None and names != _INTERVAL_INPUTS:
            raise ValueError("confidence_level applies only to mapped ci_low and ci_high.")
        return self


class InputEvidence(BaseModel):
    """The extraction field, value and verified quotes behind one number."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_key: FieldKey
    value: float
    origin: Literal["human", "llm_suggestion"]
    quotes: tuple[SourceQuote, ...]


class StudyEvidence(BaseModel):
    """Where one paper's numbers came from in the evidence table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: Identity
    value_source: Literal["consensus", "agreement", "single_extraction"]
    source_text_sha256: str
    inputs: dict[InputName, InputEvidence]


class StudyResult(BaseModel):
    """One study's effect; ratios are reported as ratios, ``analysis_effect`` as logarithms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    data: StudyData
    estimate: float
    ci_low: float
    ci_high: float
    analysis_effect: float
    standard_error: float
    weight_percent: float | None
    continuity_corrected: bool
    notes: tuple[str, ...]
    evidence: StudyEvidence | None = None


class ExcludedStudy(BaseModel):
    """A study left out of the calculation and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    document_id: str | None = None
    code: ExclusionCode
    reason: str
    data: StudyData | None = None
    evidence: StudyEvidence | None = None


class PooledResult(BaseModel):
    """The pooled effect; ``analysis_effect`` and ``standard_error`` are on the analysis scale."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimate: float
    ci_low: float
    ci_high: float
    analysis_effect: float
    standard_error: float
    test: Literal["z", "t"]
    statistic: float
    df: int | None
    p_value: float


class HeterogeneityResult(BaseModel):
    """Cochran's Q with its test, I-squared in percent and the tau-squared estimate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    q: float
    df: int
    p_value: float
    i_squared_percent: float
    tau_squared: float | None
    tau: float | None


class PredictionInterval(BaseModel):
    """The range expected to hold the true effect of a similar new study."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: float
    high: float
    df: int


class LeaveOneOut(BaseModel):
    """The analysis repeated with the same methods but without one study.

    ``study_index`` is the position of the omitted study in ``studies``, counted from 0. The two
    ``changes_`` flags compare with the main result; they are null when nothing could be pooled.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_index: int
    label: str
    document_id: str | None = None
    pooled: PooledResult | None
    heterogeneity: HeterogeneityResult | None
    changes_interval_conclusion: bool | None
    changes_direction: bool | None
    note: str | None = None


class EggerTest(BaseModel):
    """Egger's regression test on the analysis scale; ``statistic`` is t with ``df``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    studies: int
    intercept: float
    standard_error: float
    statistic: float
    df: int
    p_value: float


class SensitivityResult(BaseModel):
    """How much the pooled result depends on single studies, and Egger's asymmetry test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leave_one_out: tuple[LeaveOneOut, ...] | None
    leave_one_out_note: str | None
    egger_test: EggerTest | None
    egger_note: str | None
    methods: tuple[str, ...]
    cautions: tuple[str, ...]


class CollectionSource(BaseModel):
    """The exact evidence table that supplied the numbers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_id: CollectionId
    collection_name: CollectionName
    collection_revision: Revision
    form_version: FormVersion
    fields: dict[InputName, FieldKey]


class MetaAnalysisResult(BaseModel):
    """A complete, self-describing result: inputs, exclusions, methods and cautions.

    ``sensitivity`` is present only on request; exports leave the field out otherwise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    options: SynthesisOptions
    measure_label: str
    analysis_scale: Literal["natural_log", "original"]
    confidence_level: float = 0.95
    source: CollectionSource | None = None
    studies: tuple[StudyResult, ...]
    excluded: tuple[ExcludedStudy, ...]
    pooled: PooledResult | None
    pooling_note: str | None
    heterogeneity: HeterogeneityResult | None
    prediction_interval: PredictionInterval | None
    prediction_note: str | None
    methods: tuple[str, ...]
    cautions: tuple[str, ...]
    request_sha256: str
    sensitivity: SensitivityResult | None = None


@dataclass(frozen=True)
class _Candidate:
    label: str
    data: StudyData
    evidence: StudyEvidence | None = None


@dataclass(frozen=True)
class _Estimated:
    candidate: _Candidate
    effect: Effect
    corrected: bool
    notes: tuple[str, ...]


def _analysis(measure: EffectMeasure, value: float) -> float:
    return math.log(value) if measure in RATIO_MEASURES else value


def _reported(measure: EffectMeasure, value: float) -> float:
    return math.exp(value) if measure in RATIO_MEASURES else value


def _invalid(message: str) -> CollectionError:
    return CollectionError("invalid_study_data", message, 422)


def _count_effect(measure: EffectMeasure, data: CountData, add: float) -> tuple[Effect, bool]:
    """Add the correction to all four cells only when a cell is zero (metafor ``only0``)."""
    a, n1 = float(data.events_treatment), float(data.total_treatment)
    c, n2 = float(data.events_control), float(data.total_control)
    corrected = (a + add, n1 + 2 * add, c + add, n2 + 2 * add)
    if measure == "risk_difference":
        raw = risk_difference(a, n1, c, n2)
        if raw.variance > 0.0:
            return raw, False
        return Effect(raw.estimate, risk_difference(*corrected).variance), True
    compute = log_risk_ratio if measure == "risk_ratio" else log_odds_ratio
    if 0.0 in (a, n1 - a, c, n2 - c):
        return compute(*corrected), True
    return compute(a, n1, c, n2), False


def _uninformative(measure: EffectMeasure, data: CountData) -> tuple[ExclusionCode, str] | None:
    if measure == "risk_difference":
        return None
    name = MEASURE_LABELS[measure][0].lower()
    if data.events_treatment == data.events_control == 0:
        return (
            "no_events_in_either_arm",
            f"No participant had the event in either arm, so the {name} is undefined and the "
            "study carries no information about its direction or size.",
        )
    if data.events_treatment == data.total_treatment and data.events_control == data.total_control:
        return (
            "all_events_in_both_arms",
            "Every participant had the event in both arms; like a study without events, it is "
            f"treated as uninformative about the {name} (metafor's drop00 rule).",
        )
    return None


def _supplied_effect(data: EffectData) -> tuple[Effect, tuple[str, ...]]:
    estimate = _analysis(data.measure, data.estimate)
    if data.standard_error is not None:
        return Effect(estimate, data.standard_error**2), ()
    if data.ci_low is None or data.ci_high is None:
        raise ValueError("A supplied effect needs a standard error or an interval.")
    low, high = _analysis(data.measure, data.ci_low), _analysis(data.measure, data.ci_high)
    width = high - low
    error = width / (2 * normal_quantile(0.5 + data.confidence_level / 2))
    notes = [
        f"Standard error derived from the {100 * data.confidence_level:g}% confidence interval "
        "with a normal quantile."
    ]
    if abs(estimate - (low + high) / 2) > 0.05 * width:
        notes.append(
            "The estimate is not near the middle of its interval on the analysis scale; "
            "check the extracted numbers and the scale."
        )
    return Effect(estimate, error**2), tuple(notes)


def _estimate(
    options: SynthesisOptions, candidate: _Candidate
) -> _Estimated | tuple[ExclusionCode, str]:
    """The study's effect, or why it has none; a different measure is an error."""
    measure, data = options.measure, candidate.data
    if data.counts is not None and measure in COUNT_MEASURES:
        reason = _uninformative(measure, data.counts)
        if reason is not None:
            return reason
        effect, corrected = _count_effect(measure, data.counts, options.continuity_correction)
        notes: tuple[str, ...] = ()
        if corrected:
            what = "for the standard error only" if measure == "risk_difference" else "to all cells"
            notes = (f"Zero cell: {options.continuity_correction:g} added {what}.",)
        return _Estimated(candidate, effect, corrected, notes)
    if data.continuous is not None and measure in CONTINUOUS_MEASURES:
        row = data.continuous
        compute = mean_difference if measure == "mean_difference" else hedges_g
        effect = compute(
            row.mean_treatment,
            row.sd_treatment,
            row.total_treatment,
            row.mean_control,
            row.sd_control,
            row.total_control,
        )
        notes = ()
        if measure == "standardized_mean_difference" and abs(effect.estimate) > 2:
            notes = ("Unusually large (over 2): check that SDs, not standard errors, were used.",)
        return _Estimated(candidate, effect, False, notes)
    if data.effect is not None and data.effect.measure == measure:
        effect, notes = _supplied_effect(data.effect)
        return _Estimated(candidate, effect, False, notes)
    raise CollectionError(
        "mixed_effect_measures",
        "Every study must provide the requested effect measure: counts give risk ratios, odds "
        "ratios or risk differences; means give (standardized) mean differences; a supplied "
        "effect must name the same measure. Nothing was pooled.",
        422,
    )


def _methods(options: SynthesisOptions, estimated: Sequence[_Estimated]) -> tuple[str, ...]:
    name, short = MEASURE_LABELS[options.measure]
    ratio = options.measure in RATIO_MEASURES
    lines = [
        f"Effect measure: {name}, {options.treatment_label} versus {options.control_label}"
        + (", analysed as natural logarithms and reported as ratios." if ratio else ".")
    ]
    if any(item.candidate.data.continuous is not None for item in estimated):
        lines.append(
            "Standardized mean differences use Hedges' exact small-sample correction."
            if short == "SMD"
            else "Mean differences do not assume equal variances in the two arms."
        )
    if any(item.corrected for item in estimated):
        lines.append(
            f"Continuity correction: {options.continuity_correction:g} added to each cell of a "
            "2x2 table with a zero cell"
            + (
                " when its variance would be zero, for the standard error only."
                if options.measure == "risk_difference"
                else "."
            )
        )
    lines.append("Study intervals: 95%, normal quantiles.")
    if len(estimated) < 2:
        return tuple(lines)
    if options.model == "fixed":
        lines.append("Pooling: fixed-effect, inverse-variance weights, Wald (normal) interval.")
    else:
        interval = (
            "Hartung-Knapp-Sidik-Jonkman interval (t, k - 1 degrees of freedom)"
            if options.interval_method == "hksj"
            else "Wald (normal) interval"
        )
        lines.append(
            "Pooling: random-effects, inverse-variance weights with between-study variance "
            f"tau\u00b2 by {TAU2_LABELS[options.tau2_method]}, {interval}."
        )
    lines.append(
        "Heterogeneity: Cochran's Q with fixed-effect weights; I\u00b2 = 1 - df/Q, never below 0."
    )
    if options.model == "random" and len(estimated) >= MIN_PREDICTION_STUDIES:
        lines.append(
            "Prediction interval: pooled effect +/- t(k - 1) * sqrt(tau\u00b2 + SE\u00b2) "
            "(Cochrane Handbook 10.10.4.3)."
        )
    return tuple(lines)


def _cautions(
    options: SynthesisOptions,
    estimated: Sequence[_Estimated],
    excluded: Sequence[ExcludedStudy],
    q_excess: bool,
    narrower_hksj: bool,
) -> tuple[str, ...]:
    lines = [COMPARABILITY_CAUTION]
    k = len(estimated)
    if excluded:
        lines.append(
            f"{len(excluded)} of {k + len(excluded)} studies are not in the calculation; "
            "see the exclusions and their reasons."
        )
    if any(item.corrected for item in estimated):
        lines.append(
            "Studies with zero cells needed a continuity correction. Inverse-variance pooling is "
            "unreliable when events are rare; the Cochrane Handbook (10.4.4) discusses "
            "Mantel-Haenszel, Peto and exact alternatives, which this software does not provide."
        )
    if any(count > 1 for count in Counter(item.candidate.label for item in estimated).values()):
        lines.append("Some study labels repeat; check that no participants are counted twice.")
    supplied = sum(item.candidate.data.effect is not None for item in estimated)
    if 0 < supplied < k:
        lines.append(
            "Supplied effects are combined with effects computed from raw data; check that they "
            "estimate the same quantity, for example adjusted versus unadjusted."
        )
    if options.measure == "standardized_mean_difference":
        lines.append("Standardized mean differences need scales that point in the same direction.")
    if k >= 2 and options.model == "fixed" and q_excess:
        lines.append(
            "Q exceeds its degrees of freedom; the fixed-effect interval ignores any true "
            "variation between studies."
        )
    if 2 <= k < FEW_STUDIES and options.model == "random":
        lines.append(
            "With fewer than five studies, tau\u00b2 and any prediction interval are poorly "
            "estimated."
        )
    if narrower_hksj:
        lines.append(
            "The hksj interval is narrower than the Wald interval here, which can overstate "
            "precision; compare both."
        )
    return tuple(lines)


def _digest(request: SynthesisRequest) -> str:
    # Left out when unused, so a request keeps the digest it had before the field existed.
    unused = None if request.sensitivity else {"sensitivity"}
    values = request.model_dump(mode="json", exclude=unused)
    content = json.dumps(values, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(content.encode("ascii")).hexdigest()


def _limits(estimate: float, margin: float) -> tuple[float, float]:
    """The interval, refused where floating point cannot tell its limits from the estimate."""
    if margin < 1e-12 * abs(estimate):
        raise _invalid(
            "An estimate is too precise for its size: its interval is narrower than a trillionth "
            "of the estimate and cannot be calculated reliably. Nothing was pooled. Check the "
            "standard errors and the unit."
        )
    return estimate - margin, estimate + margin


@dataclass(frozen=True)
class _Fit:
    pooled: Pooled
    spread: Heterogeneity
    tau2: float


def _fit(
    options: SynthesisOptions, effects: Sequence[Effect], work: WorkLimit | None = None
) -> _Fit:
    """Pool two or more effects with the requested model, estimator and interval method."""
    if options.model == "fixed":
        tau2 = 0.0
    elif options.tau2_method == "REML":
        tau2 = tau2_reml(effects, work)
    else:
        tau2 = TAU2_ESTIMATORS[options.tau2_method](effects)
    try:
        pooled = pool(effects, tau2, interval=options.interval_method)
    except ZeroDivisionError as exc:
        raise CollectionError(
            "hksj_interval_undefined",
            "The estimates are equal, or differ by less than about a millionth of their "
            "standard errors, so the hksj interval has practically no width. "
            "Use interval_method wald.",
            422,
        ) from exc
    _limits(pooled.estimate, pooled.high - pooled.estimate)
    return _Fit(pooled, heterogeneity(effects), tau2)


def _pooled_result(measure: EffectMeasure, pooled: Pooled) -> PooledResult:
    return PooledResult(
        estimate=_reported(measure, pooled.estimate),
        ci_low=_reported(measure, pooled.low),
        ci_high=_reported(measure, pooled.high),
        analysis_effect=pooled.estimate,
        standard_error=pooled.standard_error,
        test="z" if pooled.df is None else "t",
        statistic=pooled.statistic,
        df=pooled.df,
        p_value=pooled.p_value,
    )


def _heterogeneity_result(options: SynthesisOptions, fit: _Fit) -> HeterogeneityResult:
    random = options.model == "random"
    return HeterogeneityResult(
        q=fit.spread.q,
        df=fit.spread.df,
        p_value=fit.spread.p_value,
        i_squared_percent=fit.spread.i_squared,
        tau_squared=fit.tau2 if random else None,
        tau=math.sqrt(fit.tau2) if random else None,
    )


def _size(measure: EffectMeasure, item: _Estimated) -> float:
    """The size of the numbers an effect was calculated from, which bounds its rounding error."""
    effect, data = abs(item.effect.estimate), item.candidate.data
    if data.continuous is not None:
        first, second = data.continuous.mean_treatment, data.continuous.mean_control
        # A small difference of two large means keeps the rounding error of the means.
        return effect * (abs(first) + abs(second)) / abs(first - second) if effect else 0.0
    # Risks are at most 1, and a ratio near 1 has a logarithm near 0 but is rounded like 1.
    return effect + (1.0 if data.counts is not None or measure in RATIO_MEASURES else 0.0)


@dataclass(frozen=True)
class _Sides:
    """The side of no effect, -1 or 1, of an estimate and its limits; 0 when they reach it.

    A distance from no effect that floating-point rounding alone can produce counts as none.
    """

    low: int
    estimate: int
    high: int

    @property
    def include_no_effect(self) -> bool:
        return self.low <= 0 <= self.high


def _sides(pooled: Pooled, sizes: Sequence[float]) -> _Sides:
    size = math.fsum(w * s for w, s in zip(pooled.weights, sizes, strict=True)) / 100.0
    reach = size + (pooled.high - pooled.low) / 2

    def side(value: float, scale: float) -> int:
        return 0 if abs(value) <= ROUNDING * scale else 1 if value > 0.0 else -1

    return _Sides(side(pooled.low, reach), side(pooled.estimate, size), side(pooled.high, reach))


def _leave_one_out(
    options: SynthesisOptions, estimated: Sequence[_Estimated], main: Pooled
) -> tuple[LeaveOneOut, ...]:
    """Every re-fit, or ``WorkLimitError`` when REML would need too long for all of them."""
    effects = [item.effect for item in estimated]
    sizes = [_size(options.measure, item) for item in estimated]
    before, work = _sides(main, sizes), WorkLimit(MAX_REFIT_WORK)
    rows = []
    for index, item in enumerate(estimated):
        fit = after = note = None
        try:
            fit = _fit(options, [*effects[:index], *effects[index + 1 :]], work)
        except CollectionError as exc:
            note = f"Not calculated without this study. {exc}"
        else:
            after = _sides(fit.pooled, [*sizes[:index], *sizes[index + 1 :]])
        evidence = item.candidate.evidence
        rows.append(
            LeaveOneOut(
                study_index=index,
                label=item.candidate.label,
                document_id=None if evidence is None else evidence.document_id,
                pooled=None if fit is None else _pooled_result(options.measure, fit.pooled),
                heterogeneity=None if fit is None else _heterogeneity_result(options, fit),
                changes_interval_conclusion=None
                if after is None
                else after.include_no_effect != before.include_no_effect,
                changes_direction=None if after is None else after.estimate * before.estimate < 0,
                note=note,
            )
        )
    return tuple(rows)


def _sensitivity(
    options: SynthesisOptions, estimated: Sequence[_Estimated], main: Pooled | None
) -> SensitivityResult:
    """Leave-one-out results and Egger's test, each with the reason when it is not given."""
    effects = [item.effect for item in estimated]
    k = len(effects)
    rows = egger = rows_note = egger_note = None
    methods: list[str] = []
    cautions: list[str] = []
    if main is None or k < MIN_SENSITIVITY_STUDIES:
        rows_note = (
            "Leave-one-out needs at least three studies with an estimable effect: without one of "
            "two, a single study is left and nothing is pooled."
        )
        egger_note = "Egger's test needs at least three studies with an estimable effect."
        return SensitivityResult(
            leave_one_out=None,
            leave_one_out_note=rows_note,
            egger_test=None,
            egger_note=egger_note,
            methods=(),
            cautions=(),
        )
    try:
        rows = _leave_one_out(options, estimated, main)
    except WorkLimitError:
        rows_note = (
            "Leave-one-out was not calculated: with these numbers REML would take too long for "
            "this many studies. That happens when standard errors differ enormously, or one is "
            "tiny beside the differences between the estimates. Check their unit, or use "
            "tau2_method DL or PM."
        )
    else:
        methods.append(
            "Leave-one-out: the analysis repeated without each study in turn, with the same "
            "model, tau\u00b2 estimator and interval method. A change is flagged when the 95% "
            "interval starts or stops including no effect, or the estimate moves to the other "
            "side of no effect."
        )
        cautions.append(
            "Leave-one-out shows which studies the result depends on. It is not a reason to "
            "exclude a study, and it does not show two studies that are influential together."
        )
    try:
        fit = egger_regression(effects, [_size(options.measure, item) for item in estimated])
    except ArithmeticError as exc:
        egger_note = f"Egger's test was not calculated. {exc}"
    else:
        egger = EggerTest(
            studies=k,
            intercept=fit.intercept,
            standard_error=fit.standard_error,
            statistic=fit.statistic,
            df=fit.df,
            p_value=fit.p_value,
        )
        methods.append(
            "Egger's test: linear regression of the estimates on their standard errors, weighted "
            "by 1/SE\u00b2 with estimated residual variance (metafor regtest, model lm, predictor "
            "sei). The intercept is that of Egger's regression of estimate/SE on 1/SE; t has "
            "k - 2 degrees of freedom."
        )
        errors = [math.sqrt(effect.variance) for effect in effects]
        cautions.append(ASYMMETRY_CAUTION)
        if k < MIN_ASYMMETRY_STUDIES:
            cautions.append(FEW_STUDIES_CAUTION)
        if options.measure in _TIED_ERROR_CAUTIONS:
            cautions.append(_TIED_ERROR_CAUTIONS[options.measure])
        cautions.append(
            "Egger's test should not be used when all studies have similar standard errors; here "
            f"the largest is {max(errors) / min(errors):.3g} times the smallest."
        )
    return SensitivityResult(
        leave_one_out=rows,
        leave_one_out_note=rows_note,
        egger_test=egger,
        egger_note=egger_note,
        methods=tuple(methods),
        cautions=tuple(cautions),
    )


def _synthesize(
    options: SynthesisRequest,
    candidates: Sequence[_Candidate],
    excluded: Sequence[ExcludedStudy],
    *,
    digest: str,
    source: CollectionSource | None = None,
) -> MetaAnalysisResult:
    measure = options.measure
    left_out = list(excluded)
    estimated: list[_Estimated] = []
    for candidate in candidates:
        outcome = _estimate(options, candidate)
        if isinstance(outcome, _Estimated):
            estimated.append(outcome)
            continue
        evidence = candidate.evidence
        left_out.append(
            ExcludedStudy(
                label=candidate.label,
                document_id=None if evidence is None else evidence.document_id,
                code=outcome[0],
                reason=outcome[1],
                data=candidate.data,
                evidence=evidence,
            )
        )
    effects = [item.effect for item in estimated]
    k = len(effects)
    weights: tuple[float, ...] | None = None
    pooled: Pooled | None = None
    pooled_result = heterogeneity_result = interval = None
    pooling_note = prediction_note = None
    q_excess = narrower = False
    if k < 2:
        pooling_note = (
            "No study has an estimable effect; nothing was pooled."
            if k == 0
            else "Only one study has an estimable effect; its own result is shown and nothing "
            "was pooled."
        )
    else:
        fit = _fit(options, effects)
        pooled, spread = fit.pooled, fit.spread
        q_excess = spread.q > spread.df
        if options.interval_method == "hksj":
            wald = pool(effects, fit.tau2)
            narrower = pooled.high - pooled.low < wald.high - wald.low
        weights = pooled.weights
        pooled_result = _pooled_result(measure, pooled)
        heterogeneity_result = _heterogeneity_result(options, fit)
        if options.model == "fixed":
            prediction_note = "A fixed-effect model assumes one common effect, so none is given."
        elif k < MIN_PREDICTION_STUDIES:
            prediction_note = "A prediction interval needs at least three studies."
        else:
            low, high = prediction_interval(pooled, fit.tau2)
            interval = PredictionInterval(
                low=_reported(measure, low), high=_reported(measure, high), df=k - 1
            )
    critical = normal_quantile(0.975)
    studies = []
    for index, item in enumerate(estimated):
        error = math.sqrt(item.effect.variance)
        low, high = _limits(item.effect.estimate, critical * error)
        studies.append(
            StudyResult(
                label=item.candidate.label,
                data=item.candidate.data,
                estimate=_reported(measure, item.effect.estimate),
                ci_low=_reported(measure, low),
                ci_high=_reported(measure, high),
                analysis_effect=item.effect.estimate,
                standard_error=error,
                weight_percent=None if weights is None else weights[index],
                continuity_corrected=item.corrected,
                notes=item.notes,
                evidence=item.candidate.evidence,
            )
        )
    return MetaAnalysisResult(
        options=SynthesisOptions(
            **{name: getattr(options, name) for name in SynthesisOptions.model_fields}
        ),
        measure_label=MEASURE_LABELS[measure][0],
        analysis_scale="natural_log" if measure in RATIO_MEASURES else "original",
        source=source,
        studies=tuple(studies),
        excluded=tuple(left_out),
        pooled=pooled_result,
        pooling_note=pooling_note,
        heterogeneity=heterogeneity_result,
        prediction_interval=interval,
        prediction_note=prediction_note,
        methods=_methods(options, estimated),
        cautions=_cautions(options, estimated, left_out, q_excess, narrower),
        request_sha256=digest,
        sensitivity=_sensitivity(options, estimated, pooled) if options.sensitivity else None,
    )


def analyze_studies(request: MetaAnalysisRequest) -> MetaAnalysisResult:
    """Pool the supplied studies; nothing is read from or written to storage."""
    candidates = [
        _Candidate(
            study.label,
            StudyData(counts=study.counts, continuous=study.continuous, effect=study.effect),
        )
        for study in request.studies
    ]
    return _synthesize(request, candidates, (), digest=_digest(request))


def _row_label(row: EvidenceRow, label: ExtractedValue | None) -> str:
    text = label.value if label is not None and isinstance(label.value, str) else row.title
    return display_text(text, MAX_LABEL) or display_text(row.document_id, MAX_LABEL)


def _left_out(
    row: EvidenceRow,
    label: str,
    code: ExclusionCode,
    reason: str,
    evidence: StudyEvidence | None = None,
) -> ExcludedStudy:
    return ExcludedStudy(
        label=label, document_id=row.document_id, code=code, reason=reason, evidence=evidence
    )


def _in_percent(unit: str | None) -> bool:
    """Whether a unit names percentages; NFKC turns full-width signs and spaces into plain ones."""
    text = unicodedata.normalize("NFKC", unit or "").casefold().strip()
    return bool(_PERCENT.search(text)) or text == "pp"


def _integral(value: float) -> float | int:
    return int(value) if float(value).is_integer() else value


def _row_data(
    request: CollectionMetaAnalysisRequest, document_id: str, numbers: Mapping[InputName, float]
) -> StudyData:
    names = frozenset(numbers)
    whole = {"events_treatment", "events_control", "total_treatment", "total_control"}
    values = {name: _integral(value) if name in whole else value for name, value in numbers.items()}
    kind = (
        "counts"
        if names == _COUNT_INPUTS
        else "continuous"
        if names == _CONTINUOUS_INPUTS
        else "effect"
    )
    context: dict[str, object] = {"measure": request.measure} if kind == "effect" else {}
    if request.confidence_level is not None:
        context["confidence_level"] = request.confidence_level
    try:
        return StudyData.model_validate({kind: {**values, **context}})
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'][1:]) or kind}: {error['msg']}"
            for error in exc.errors()
        )
        raise _invalid(
            f"Paper {display_text(document_id)!r} has unusable extracted numbers ({problems}). "
            "Correct its extraction record; nothing was pooled."
        ) from exc


def analyze_collection(
    store: SQLiteDataExtraction, collection_id: str, request: CollectionMetaAnalysisRequest
) -> MetaAnalysisResult:
    """Pool the final extracted values of a collection's included papers, with their quotes."""
    table = store.evidence_table(
        collection_id,
        collection_revision=request.collection_revision,
        form_version=request.form_version,
    )
    for name, key in request.fields.items():
        field = table.form.field(key)
        if field is None or field.type not in ("number", "integer"):
            raise _invalid(
                f"{name} must name a number or integer field of extraction form version "
                f"{table.form.version}."
            )
        if _in_percent(field.unit) and (
            name in _COUNT_INPUTS or request.measure not in CONTINUOUS_MEASURES
        ):
            raise _invalid(
                f"{name} names a field recorded in percent. Events and totals must be numbers of "
                "participants, risk differences proportions, and ratios plain ratios."
            )
    for group in _SAME_UNIT:
        # The standard error of a ratio is that of its logarithm, which has no unit.
        names = [
            name
            for name in group
            if name in request.fields
            and not (name == "standard_error" and request.measure in RATIO_MEASURES)
        ]
        mapped = [table.form.field(request.fields[name]) for name in names]
        if len({field.unit for field in mapped if field is not None}) > 1:
            raise _invalid(f"The fields for {', '.join(names)} must state the same unit.")
    if request.label_field is not None:
        field = table.form.field(request.label_field)
        if field is None or field.type != "text":
            raise _invalid("label_field must name a text field of the extraction form.")
    if len(table.rows) > MAX_STUDIES:
        raise CollectionError(
            "too_many_studies", f"At most {MAX_STUDIES} included papers can be pooled.", 413
        )
    candidates: list[_Candidate] = []
    excluded: list[ExcludedStudy] = []
    for row in table.rows:
        label = _row_label(row, row.values.get(request.label_field or ""))
        if row.value_source is None or row.source_text_sha256 is None:
            status = row.extraction_status.replace("_", " ")
            reason = f"The paper has no final extracted values ({status})."
            excluded.append(_left_out(row, label, "not_extracted", reason))
            continue
        if not row.source_current:
            reason = "The stored text changed after extraction; its quotes are no longer verified."
            excluded.append(_left_out(row, label, "source_changed", reason))
            continue
        inputs: dict[InputName, InputEvidence] = {}
        missing = []
        for name, key in request.fields.items():
            value = row.values.get(key)
            if value is None or isinstance(value.value, bool | str) or value.value is None:
                missing.append(key)
                continue
            inputs[name] = InputEvidence(
                field_key=key, value=value.value, origin=value.origin, quotes=value.quotes
            )
        evidence = StudyEvidence(
            document_id=row.document_id,
            value_source=row.value_source,
            source_text_sha256=row.source_text_sha256,
            inputs=inputs,
        )
        if missing:
            reason = f"No reported value for: {', '.join(missing)}."
            excluded.append(_left_out(row, label, "missing_value", reason, evidence))
            continue
        numbers = {name: item.value for name, item in inputs.items()}
        candidates.append(_Candidate(label, _row_data(request, row.document_id, numbers), evidence))
    return _synthesize(
        request,
        candidates,
        excluded,
        digest=_digest(request),
        source=CollectionSource(
            collection_id=table.collection_id,
            collection_name=table.collection_name,
            collection_revision=table.collection_revision,
            form_version=table.form.version,
            fields=request.fields,
        ),
    )

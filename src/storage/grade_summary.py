"""GRADE certainty and absolute effects for a Summary of Findings table.

The reviewer judges each GRADE domain and gives a reason; this module adds the levels up,
turns a pooled ratio into risks per 1000 people, and shows what the data say about a domain
beside the judgement. It never changes a judgement. Nothing is stored and no model is called.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    ValidationError,
    model_validator,
)

from retrieval.scope import MAX_DOCUMENT_ID_LENGTH
from storage.meta_analysis import (
    COMPARABILITY_CAUTION,
    CONTINUOUS_MEASURES,
    MEASURE_LABELS,
    RATIO_MEASURES,
    EffectData,
    EffectMeasure,
    ExcludedStudy,
    MetaAnalysisRequest,
    MetaAnalysisResult,
    Number,
    PooledResult,
    StudyInput,
    StudyResult,
    SynthesisOptions,
    analyze_studies,
)
from storage.meta_render import format_interval
from storage.paper_collections import CollectionError
from storage.prisma_render import display_text
from storage.risk_of_bias import (
    TOOL_JUDGMENTS,
    BiasJudgment,
    RiskOfBiasSummary,
    RiskOfBiasTool,
)

MAX_OUTCOMES = 20
ADVISED_OUTCOMES = 7
MAX_BASELINES = 5
MAX_THRESHOLDS = 4
MAX_PEOPLE = 10**12
MAX_REQUEST_BYTES = 20_000_000
SMALL_CONTINUOUS_SAMPLE = 400
DOMINANT_WEIGHT = 55

StudyDesign = Literal["randomised", "non_randomised", "non_randomised_robins_i"]
Certainty = Literal["high", "moderate", "low", "very_low"]
DowngradeDomain = Literal[
    "risk_of_bias", "inconsistency", "indirectness", "imprecision", "publication_bias"
]
UpgradeDomain = Literal["large_effect", "dose_response", "plausible_confounding"]
Basis = Literal["computed", "supplied"]
Signal = Literal["concern", "no_concern", "information"]

DESIGN_LABELS: dict[StudyDesign, str] = {
    "randomised": "Randomised trials",
    "non_randomised": "Non-randomised studies",
    "non_randomised_robins_i": "Non-randomised studies assessed with ROBINS-I",
}
STARTING_LEVELS: dict[StudyDesign, Literal["high", "low"]] = {
    "randomised": "high",
    "non_randomised": "low",
    "non_randomised_robins_i": "high",
}
DOWNGRADE_LABELS: dict[DowngradeDomain, str] = {
    "risk_of_bias": "Risk of bias",
    "inconsistency": "Inconsistency",
    "indirectness": "Indirectness",
    "imprecision": "Imprecision",
    "publication_bias": "Publication bias",
}
UPGRADE_LABELS: dict[UpgradeDomain, str] = {
    "large_effect": "Large effect",
    "dose_response": "Dose-response gradient",
    "plausible_confounding": "Plausible confounding",
}
DOWNGRADE_WORDS = {0: "not serious", -1: "serious", -2: "very serious", -3: "extremely serious"}
CERTAINTY_LEVELS: tuple[Certainty, ...] = ("very_low", "low", "moderate", "high")
CERTAINTY_LABELS: dict[Certainty, str] = {
    "high": "High",
    "moderate": "Moderate",
    "low": "Low",
    "very_low": "Very low",
}
BIAS_WORDS: dict[BiasJudgment, str] = {
    "critical": "at critical risk of bias",
    "serious": "at serious risk of bias",
    "high": "at high risk of bias",
    "moderate": "at moderate risk of bias",
    "some_concerns": "with some concerns",
    "no_information": "without enough information to judge",
    "low": "at low risk of bias",
}
ABSOLUTE_MEASURES: frozenset[EffectMeasure] = frozenset({"risk_ratio", "odds_ratio"})

NOTICE = (
    "The certainty ratings add up judgements made by the reviewer. They are not an automatic "
    "GRADE assessment: this software does not decide whether a concern is serious, and what it "
    "shows from the data is a prompt to look again, not a rating."
)


def _one_line(value: str) -> str:
    text = " ".join(value.split())
    if not text or display_text(text, len(text)) != text:
        raise ValueError("Use nonblank text without control characters.")
    return text


Line = Annotated[
    str, StringConstraints(strict=True, min_length=1, max_length=200), AfterValidator(_one_line)
]
Reason = Annotated[
    str, StringConstraints(strict=True, min_length=1, max_length=1000), AfterValidator(_one_line)
]
StudyKey = Annotated[
    str, StringConstraints(strict=True, min_length=1, max_length=max(200, MAX_DOCUMENT_ID_LENGTH))
]
People = Annotated[int, Field(strict=True, ge=0, le=MAX_PEOPLE)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Judgement(_Model):
    """Levels moved for one domain; anything but 0 needs the reviewer's reason."""

    levels: Annotated[int, Field(strict=True, ge=-3, le=2)]
    reason: Reason | None = None

    @model_validator(mode="after")
    def explained(self) -> Self:
        if self.levels != 0 and self.reason is None:
            raise ValueError("A judgement other than 0 needs a written reason.")
        return self


class Downgrades(_Model):
    """All five domains are required, so a forgotten one cannot pass as 'no concern'."""

    risk_of_bias: Judgement
    inconsistency: Judgement
    indirectness: Judgement
    imprecision: Judgement
    publication_bias: Judgement

    @model_validator(mode="after")
    def allowed(self) -> Self:
        for domain in DOWNGRADE_LABELS:
            levels = getattr(self, domain).levels
            if levels > 0:
                raise ValueError(f"{domain} can only lower the certainty: use 0, -1 or -2.")
            if levels == -3 and domain not in ("risk_of_bias", "imprecision"):
                raise ValueError(f"{domain} can be lowered by at most two levels.")
        return self


class Upgrades(_Model):
    """Reasons to raise the certainty; leaving one out means it does not apply."""

    large_effect: Judgement = Judgement(levels=0)
    dose_response: Judgement = Judgement(levels=0)
    plausible_confounding: Judgement = Judgement(levels=0)

    @model_validator(mode="after")
    def allowed(self) -> Self:
        for domain in UPGRADE_LABELS:
            levels = getattr(self, domain).levels
            most = 2 if domain == "large_effect" else 1
            if not 0 <= levels <= most:
                raise ValueError(f"{domain} can raise the certainty by 0 to {most} level(s).")
        return self


class PooledEffect(_Model):
    """A pooled effect calculated elsewhere, with its 95% confidence interval and its source."""

    measure: EffectMeasure
    estimate: Number
    ci_low: Number
    ci_high: Number
    source: Reason

    @model_validator(mode="after")
    def valid_interval(self) -> Self:
        EffectData(
            measure=self.measure,
            estimate=self.estimate,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
        )
        return self


class BaselineRisk(_Model):
    """The risk without the intervention: a proportion with its source, or taken from the data."""

    label: Line | None = None
    risk: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0, lt=1)] | None = None
    source: Reason | None = None
    derive: Literal["median_comparator_risk"] | None = None

    @model_validator(mode="after")
    def one_origin(self) -> Self:
        if (self.risk is None) == (self.derive is None):
            raise ValueError("Give either risk (a proportion, 0.3 for 300 per 1000) or derive.")
        if (self.risk is None) != (self.source is None):
            raise ValueError("A supplied risk needs its source; a derived one states its own.")
        return self


class RecordedRiskOfBias(_Model):
    """Overall risk-of-bias judgements by exact study label or document ID."""

    tool: RiskOfBiasTool
    judgements: dict[StudyKey, BiasJudgment] = Field(max_length=1000)

    @model_validator(mode="after")
    def valid_keys_on_scale(self) -> Self:
        if any(key != key.strip() for key in self.judgements):
            raise ValueError("Study labels and document IDs cannot have surrounding spaces.")
        if not set(self.judgements.values()) <= set(TOOL_JUDGMENTS[self.tool]):
            raise ValueError(f"{self.tool} uses: {', '.join(TOOL_JUDGMENTS[self.tool])}.")
        return self

    @classmethod
    def from_summary(cls, summary: RiskOfBiasSummary) -> Self:
        """The final judgements of a collection; unassessed and conflicting papers are left out."""
        return cls(
            tool=summary.tool,
            judgements={
                study.document_id: study.effective_overall
                for study in summary.studies
                if study.effective_overall is not None
            },
        )


def _analysis_kind(value: object) -> str:
    if isinstance(value, MetaAnalysisResult):
        return "result"
    return "result" if isinstance(value, Mapping) and "request_sha256" in value else "request"


MetaAnalysisInput = Annotated[
    Annotated[MetaAnalysisRequest, Tag("request")] | Annotated[MetaAnalysisResult, Tag("result")],
    Discriminator(_analysis_kind),
]


class OutcomeInput(_Model):
    """One row of the table: the evidence, the judgements and the baseline risks."""

    name: Line
    details: Line | None = None
    study_design: StudyDesign
    downgrades: Downgrades
    upgrades: Upgrades = Upgrades()
    meta_analysis: MetaAnalysisInput | None = None
    effect: PooledEffect | None = None
    studies: Annotated[int, Field(strict=True, ge=1, le=10**6)] | None = None
    participants: People | None = None
    events: People | None = None
    baseline_risks: tuple[BaselineRisk, ...] = Field(default=(), max_length=MAX_BASELINES)
    decision_thresholds: tuple[Number, ...] = Field(default=(), max_length=MAX_THRESHOLDS)
    risk_of_bias: RecordedRiskOfBias | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.meta_analysis is not None and self.effect is not None:
            raise ValueError("Give meta_analysis or effect, not both.")
        if self.meta_analysis is None and self.effect is None and self.studies is None:
            raise ValueError(
                "There is no evidence to rate: give meta_analysis, effect or the number of studies."
            )
        if self.risk_of_bias is not None and self.meta_analysis is None:
            raise ValueError("risk_of_bias needs meta_analysis, which holds the study weights.")
        if (
            self.downgrades.risk_of_bias.levels == -3
            and self.study_design != "non_randomised_robins_i"
        ):
            raise ValueError(
                "risk_of_bias can be lowered by three levels only for non-randomised studies "
                "assessed with ROBINS-I."
            )
        if None not in (self.events, self.participants) and self.events > self.participants:  # type: ignore[operator]
            raise ValueError("events cannot exceed participants.")
        labels = [baseline.label for baseline in self.baseline_risks]
        if len(labels) > 1 and (None in labels or len(set(labels)) < len(labels)):
            raise ValueError("Several baseline risks need different labels.")
        return self


class SummaryOfFindingsRequest(_Model):
    """One comparison with its outcomes, in the order the table should list them."""

    title: Line
    population: Line
    setting: Line | None = None
    intervention: Line
    comparison: Line
    outcomes: tuple[OutcomeInput, ...] = Field(min_length=1, max_length=MAX_OUTCOMES)

    @model_validator(mode="after")
    def distinct(self) -> Self:
        rows = [(outcome.name, outcome.details) for outcome in self.outcomes]
        if len(set(rows)) < len(rows):
            raise ValueError("Two outcomes have the same name and details.")
        return self


class RatedDomain(_Model):
    """The reviewer's judgement for one domain, as used in the sum."""

    domain: DowngradeDomain | UpgradeDomain
    label: str
    levels: int
    wording: str
    reason: str | None
    footnote: str | None


class SourcedCount(_Model):
    """A number of studies, participants or events.

    It is ``computed`` only from study data in the request. A number from a meta-analysis result
    is ``supplied``, because nothing in the result proves that its study data are unchanged.
    """

    value: int
    basis: Basis
    footnote: str | None


class OutcomeEffect(_Model):
    """The effect the row reports, with its 95% confidence interval."""

    measure: EffectMeasure
    measure_label: str
    estimate: float
    ci_low: float
    ci_high: float
    basis: Basis
    source: str
    footnote: str


class PerThousand(_Model):
    """People per 1000 with 95% limits in ascending order; a difference below 0 means fewer."""

    estimate: float
    ci_low: float
    ci_high: float


class AbsoluteEffect(_Model):
    """Risks per 1000 for one baseline risk, unrounded."""

    label: str | None
    comparator_per_1000: float | None
    basis: Basis
    source: str
    intervention_per_1000: PerThousand | None
    difference_per_1000: PerThousand | None
    capped: bool
    note: str | None
    footnote: str


class Suggestion(_Model):
    """Something the data show about a domain; ``differs`` compares it with the judgement."""

    domain: DowngradeDomain
    signal: Signal
    observation: str
    guidance: str
    reviewer_levels: int
    differs: bool


class CriticalStudy(_Model):
    """A study at critical risk of bias that contributes to a number of the row."""

    label: str
    document_id: str | None
    in_effect: bool


class OutcomeResult(_Model):
    """One outcome with its computed certainty and everything behind it."""

    name: str
    details: str | None
    study_design: StudyDesign
    starting_level: Literal["high", "low"]
    downgrades: tuple[RatedDomain, ...]
    upgrades: tuple[RatedDomain, ...]
    levels_moved: int
    certainty: Certainty
    studies: SourcedCount | None
    participants: SourcedCount | None
    events: SourcedCount | None
    effect: OutcomeEffect | None
    absolute_effects: tuple[AbsoluteEffect, ...]
    suggestions: tuple[Suggestion, ...]
    critical_studies: tuple[CriticalStudy, ...]
    cautions: tuple[str, ...]


class Footnote(_Model):
    """A reason or a source, referred to by its mark."""

    mark: str
    text: str


class SummaryOfFindings(_Model):
    """The complete table with its footnotes, methods and notice."""

    schema_version: Literal["1.0"] = "1.0"
    title: str
    population: str
    setting: str | None
    intervention: str
    comparison: str
    outcomes: tuple[OutcomeResult, ...]
    footnotes: tuple[Footnote, ...]
    cautions: tuple[str, ...]
    methods: tuple[str, ...]
    notice: str
    request_sha256: str


class _Footnotes:
    """Hands out marks a, b, ..., z, aa, ab; the same text keeps its mark."""

    def __init__(self) -> None:
        self._marks: dict[str, str] = {}

    def mark(self, text: str) -> str:
        if text not in self._marks:
            number, letters = len(self._marks) + 1, ""
            while number:
                number, digit = divmod(number - 1, 26)
                letters = chr(ord("a") + digit) + letters
            self._marks[text] = letters
        return self._marks[text]

    def all(self) -> tuple[Footnote, ...]:
        return tuple(Footnote(mark=mark, text=text) for text, mark in self._marks.items())


class RepeatedKeyError(ValueError):
    """JSON lets a repeated key replace the first one, which would lose a judgement silently."""


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """An ``object_pairs_hook`` that refuses repeated keys."""
    found = dict(pairs)
    if len(found) < len(pairs):
        raise RepeatedKeyError("The request repeats a key within one object.")
    return found


def _error(code: str, message: str) -> CollectionError:
    return CollectionError(code, message, 422)


def _numbers(result: MetaAnalysisResult) -> Iterator[float | None]:
    """Every number a table can use, for comparing a result with its own study data."""
    for study in result.studies:
        yield from (study.estimate, study.ci_low, study.ci_high, study.weight_percent)
    pooled, spread, interval = result.pooled, result.heterogeneity, result.prediction_interval
    yield from ((None,) * 3 if pooled is None else (pooled.estimate, pooled.ci_low, pooled.ci_high))
    yield None if spread is None else spread.i_squared_percent
    yield from (None, None) if interval is None else (interval.low, interval.high)


def _verified_analysis(supplied: MetaAnalysisRequest | MetaAnalysisResult) -> MetaAnalysisResult:
    """Pool a request, or pool a result's own studies again and refuse numbers that differ.

    Only the recalculated numbers are used; the supplied ones serve the comparison.
    """
    if isinstance(supplied, MetaAnalysisRequest):
        return analyze_studies(supplied)
    mismatch = _error(
        "meta_analysis_mismatch",
        "The pooled numbers in a meta_analysis result do not follow from its own studies. "
        "Send the result exactly as it was returned, or send the meta-analysis request instead.",
    )
    if not supplied.studies:
        if supplied.pooled is not None or supplied.heterogeneity is not None:
            raise mismatch
        return supplied
    try:
        request = MetaAnalysisRequest(
            **supplied.options.model_dump(),
            studies=tuple(
                StudyInput(
                    label=study.label,
                    counts=study.data.counts,
                    continuous=study.data.continuous,
                    effect=study.data.effect,
                )
                for study in supplied.studies
            ),
        )
    except ValidationError as exc:
        raise mismatch from exc
    fresh = analyze_studies(request)
    pairs = list(zip(_numbers(supplied), _numbers(fresh), strict=False))
    if len(fresh.studies) != len(supplied.studies) or not all(
        (old is None and new is None)
        or (
            old is not None
            and new is not None
            and math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-12)
        )
        for old, new in pairs
    ):
        raise mismatch
    return fresh.model_copy(
        update={
            "source": supplied.source,
            "excluded": supplied.excluded,
            "studies": tuple(
                study.model_copy(update={"evidence": given.evidence})
                for study, given in zip(fresh.studies, supplied.studies, strict=True)
            ),
        }
    )


def intervention_risk(measure: EffectMeasure, ratio: float, baseline: float) -> float:
    """The risk with the intervention for a comparator risk (Cochrane Handbook 14.1.5.1)."""
    if measure == "risk_ratio":
        return ratio * baseline
    if measure == "odds_ratio":
        return ratio * baseline / (1 - baseline + ratio * baseline)
    raise ValueError("Only a risk ratio or an odds ratio converts a baseline risk.")


def _contains(low: float, value: float, high: float, unit: float) -> bool:
    """A closed interval; a limit within rounding error (1e-12 units) of the value touches it."""
    slack = 1e-12 * unit
    return low - slack <= value <= high + slack


def _unit(measure: EffectMeasure, low: float, high: float) -> float:
    """The size of numbers on a measure's scale: 1 for ratios and proportions."""
    return max(abs(low), abs(high)) if measure in CONTINUOUS_MEASURES else 1.0


def _includes_no_effect(measure: EffectMeasure, low: float, high: float) -> bool:
    return _contains(low, float(measure in RATIO_MEASURES), high, _unit(measure, low, high))


def interval_text(estimate: float, low: float, high: float, measure: EffectMeasure) -> str:
    """``RR 0.49 (0.34 to 0.70)``, with the forest plot's rounding."""
    shown = format_interval(estimate, low, high, measure)
    for old, new in ((" [", " ("), (", ", " to "), ("]", ")")):
        shown = shown.replace(old, new)
    return f"{MEASURE_LABELS[measure][1]} {shown}"


def _people(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _study_count(count: int) -> str:
    return "1 study" if count == 1 else f"{count} studies"


def _names(items: Sequence[str]) -> str:
    shown = ", ".join(display_text(name, 60) for name in items[:5])
    return f"{shown} and {len(items) - 5} more" if len(items) > 5 else shown


def _critical_names(studies: Sequence[CriticalStudy]) -> str:
    """Every study with its document ID, because labels can repeat."""
    return ", ".join(
        display_text(study.label, 200)
        + ("" if study.document_id is None else f" [{display_text(study.document_id, 200)}]")
        for study in studies
    )


def _origin(outcome: OutcomeInput) -> Basis:
    return "computed" if isinstance(outcome.meta_analysis, MetaAnalysisRequest) else "supplied"


def _analysis_source(result: MetaAnalysisResult, origin: Basis) -> str:
    options = result.options
    count = len(result.studies)
    arms = f"{options.treatment_label} versus {options.control_label}"
    if result.pooled is None:
        text = "The only study with an estimable effect"
    elif options.model == "fixed":
        text = f"Meta-analysis of {count} studies, fixed-effect model, inverse-variance weights"
    else:
        interval = "Hartung-Knapp-Sidik-Jonkman" if options.interval_method == "hksj" else "Wald"
        text = (
            f"Meta-analysis of {count} studies, random-effects model "
            f"({options.tau2_method}, {interval} interval)"
        )
    if result.source is not None:
        text += (
            f", from extracted values of collection {result.source.collection_id}, revision "
            f"{result.source.collection_revision}"
        )
    text += f", {arms}"
    if origin == "computed":
        return f"{text}. Calculated by this software from the study data."
    return (
        f"{text}. Taken from a meta-analysis result supplied by the reviewer: its pooled numbers "
        "follow from the studies in it, but the study data in it were not checked."
    )


def _effect(
    outcome: OutcomeInput,
    analysis: MetaAnalysisResult | None,
    bias: _Bias | None,
    notes: _Footnotes,
) -> OutcomeEffect | None:
    values: PooledEffect | PooledResult | StudyResult
    basis = _origin(outcome)
    if outcome.effect is not None:
        values, measure = outcome.effect, outcome.effect.measure
        source = f"Effect supplied by the reviewer: {outcome.effect.source}"
    elif analysis is not None and analysis.studies:
        values, measure = analysis.pooled or analysis.studies[0], analysis.options.measure
        source = _analysis_source(analysis, basis)
        critical = [] if bias is None else [item for item in bias.critical if item.in_effect]
        if critical:
            source += (
                f" It includes {_study_count(len(critical))} at critical risk of bias, which "
                "should not be in any synthesis; see the cautions."
            )
    else:
        return None
    return OutcomeEffect(
        measure=measure,
        measure_label=MEASURE_LABELS[measure][0],
        estimate=values.estimate,
        ci_low=values.ci_low,
        ci_high=values.ci_high,
        basis=basis,
        source=source,
        footnote=notes.mark(source),
    )


@dataclass(frozen=True)
class _Totals:
    """Sums over every study with observed data, whether or not it could be pooled.

    A study that reports only an effect adds two people, the fewest that two groups can have, so
    ``people`` is a lower bound unless ``every_study_has_people``.
    """

    studies: int
    unpooled: int
    people: int
    events: int
    without_event: int
    every_study_has_people: bool
    every_study_has_events: bool


def _totals(analysis: MetaAnalysisResult) -> _Totals:
    observed = [item.data for item in analysis.excluded if item.data is not None]
    unpooled = len(observed)
    observed += [item.data for item in analysis.studies]
    tables = [data.counts for data in observed if data.counts is not None]
    means = [data.continuous for data in observed if data.continuous is not None]
    counted = sum(table.total_treatment + table.total_control for table in tables)
    events = sum(table.events_treatment + table.events_control for table in tables)
    return _Totals(
        studies=len(observed),
        unpooled=unpooled,
        people=counted
        + sum(arm.total_treatment + arm.total_control for arm in means)
        + 2 * (len(observed) - len(tables) - len(means)),
        events=events,
        without_event=counted - events,
        every_study_has_people=len(tables) + len(means) == len(observed),
        every_study_has_events=len(tables) == len(observed),
    )


def _conflict(message: str) -> CollectionError:
    return _error("conflicting_count", f"{message} Leave it out, or correct the study data.")


def _sizes(
    outcome: OutcomeInput,
    analysis: MetaAnalysisResult | None,
    effect: OutcomeEffect | None,
    notes: _Footnotes,
) -> tuple[SourcedCount | None, SourcedCount | None, SourcedCount | None]:
    """Studies, participants and events; supplied numbers may fill a gap, never contradict data."""
    supplied = {
        "studies": outcome.studies,
        "participants": outcome.participants,
        "events": outcome.events,
    }
    totals = None if analysis is None else _totals(analysis)
    fewest = (1 if outcome.effect is None else 2) * (outcome.studies or 1)
    known: dict[str, tuple[int, bool]] = {"participants": (fewest, False)}
    derived_mark = None
    if totals is not None:
        if totals.studies == 0:
            raise _error(
                "no_evidence",
                "No study in the meta-analysis has any data, so there is nothing to rate.",
            )
        known = {
            "studies": (totals.studies, True),
            "participants": (totals.people, totals.every_study_has_people),
            "events": (totals.events, totals.every_study_has_events),
        }
        derived_mark = None if effect is None else effect.footnote
        if totals.unpooled:
            text = (
                f"Studies, participants and events include {_study_count(totals.unpooled)} without "
                "an estimable effect, because no participant or every participant had the event."
            )
            if effect is None and _origin(outcome) == "supplied":
                text += (
                    " The study data come from a meta-analysis result supplied by the reviewer and "
                    "were not checked."
                )
            derived_mark = notes.mark(text)
    counts: dict[str, SourcedCount | None] = {}
    for name, value in supplied.items():
        minimum, complete = known.get(name, (0, False))
        if complete:
            if value is not None and value != minimum:
                raise _conflict(
                    f"The supplied number of {name} differs from the number in the meta-analysis."
                )
            counts[name] = SourcedCount(
                value=minimum, basis=_origin(outcome), footnote=derived_mark
            )
            continue
        if value is not None and value < minimum:
            raise _conflict(
                f"The supplied number of {name} is too small for the studies it covers: those "
                "with data already have more, or each study needs at least one person per group."
            )
        mark = None
        if value is not None:
            mark = (
                effect.footnote
                if effect is not None and outcome.effect is not None
                else notes.mark(
                    f"Number of {name} supplied by the reviewer, not calculated from study data."
                )
            )
        counts[name] = (
            None if value is None else SourcedCount(value=value, basis="supplied", footnote=mark)
        )
    studies, people, events = counts["studies"], counts["participants"], counts["events"]
    if people is not None and events is not None:
        without_event = 0 if totals is None else totals.without_event
        if people.value - events.value < without_event:
            raise _conflict(
                "The numbers of participants and events leave fewer participants without the event "
                "than the studies in the meta-analysis report."
            )
    return studies, people, events


def _baseline(
    baseline: BaselineRisk,
    analysis: MetaAnalysisResult | None,
    bias: _Bias | None,
    origin: Basis,
) -> tuple[float, Basis, str]:
    """The comparator risk as a proportion, with where it comes from.

    A derived risk leaves out studies at critical risk of bias, which give no useful evidence.
    """
    if baseline.risk is not None:
        return (
            baseline.risk,
            "supplied",
            f"Baseline risk supplied by the reviewer: {baseline.source}",
        )
    items: list[StudyResult | ExcludedStudy] = []
    if analysis is not None:
        items = [*analysis.studies, *analysis.excluded]
    counted = [
        (index, item.data.counts)
        for index, item in enumerate(items)
        if item.data is not None and item.data.counts is not None
    ]
    critical = frozenset() if bias is None else bias.critical_positions
    tables = [counts for index, counts in counted if index not in critical]
    if not tables:
        raise _error(
            "baseline_not_derivable",
            "median_comparator_risk needs a meta-analysis of studies with event counts that are "
            "not at critical risk of bias. Supply a risk and its source instead.",
        )
    source = (
        "Baseline risk calculated by this software: the median comparator-group risk of "
        f"{_study_count(len(tables))} with event counts, out of {len(items)}. Studies without "
        "events count here even when they cannot be pooled."
    )
    if len(tables) < len(counted):
        source += (
            f" It leaves out {_study_count(len(counted) - len(tables))} at critical risk of bias."
        )
    if origin == "supplied":
        source += " Their data come from a meta-analysis result supplied by the reviewer."
    return median(item.events_control / item.total_control for item in tables), origin, source


def _per_thousand(estimate: float, low: float, high: float) -> PerThousand:
    return PerThousand(estimate=1000 * estimate, ci_low=1000 * low, ci_high=1000 * high)


def _absolute(
    baseline: BaselineRisk,
    effect: OutcomeEffect | None,
    analysis: MetaAnalysisResult | None,
    bias: _Bias | None,
    origin: Basis,
    notes: _Footnotes,
) -> AbsoluteEffect:
    risk, basis, source = _baseline(baseline, analysis, bias, origin)
    note = None
    risks: tuple[float, ...] = ()
    capped = False
    if effect is None:
        note = "No relative effect could be estimated, so no absolute effect was calculated."
    elif not 0 < risk < 1:
        note = (
            f"The baseline risk is {1000 * risk:g} per 1000. A ratio cannot be applied to it "
            "in a meaningful way, so no absolute effect was calculated."
        )
    else:
        risks = tuple(
            intervention_risk(effect.measure, value, risk)
            for value in (effect.estimate, effect.ci_low, effect.ci_high)
        )
        if risks[0] > 1 + 1e-9:
            risks = ()
            note = (
                "At this baseline risk the risk ratio implies more than 1000 events per 1000 "
                "people, so no absolute effect was calculated. Use a lower baseline risk or "
                "pool odds ratios."
            )
        elif max(risks) > 1 + 1e-9:
            capped = True
            note = (
                "At this baseline risk a limit of the risk ratio implies more than 1000 events "
                "per 1000 people; that limit is shown as 1000."
            )
        risks = tuple(min(value, 1.0) for value in risks)
    return AbsoluteEffect(
        label=baseline.label,
        comparator_per_1000=1000 * risk,
        basis=basis,
        source=source,
        intervention_per_1000=_per_thousand(*risks) if risks else None,
        difference_per_1000=_per_thousand(*(value - risk for value in risks)) if risks else None,
        capped=capped,
        note=note,
        footnote=notes.mark(source if note is None else f"{source} {note}"),
    )


def _absolutes(
    outcome: OutcomeInput,
    measure: EffectMeasure | None,
    effect: OutcomeEffect | None,
    analysis: MetaAnalysisResult | None,
    bias: _Bias | None,
    notes: _Footnotes,
) -> tuple[AbsoluteEffect, ...]:
    if outcome.baseline_risks and measure not in (None, *ABSOLUTE_MEASURES):
        raise _error(
            "baseline_not_applicable",
            "baseline_risks apply only to a risk ratio or an odds ratio. A risk difference is "
            "already absolute, and hazard ratios are not converted.",
        )
    if effect is not None and effect.measure == "risk_difference":
        values = (effect.estimate, effect.ci_low, effect.ci_high)
        limited = tuple(min(max(value, -1.0), 1.0) for value in values)
        capped = limited != values
        note = "A limit beyond 1000 per 1000 is shown as 1000." if capped else None
        source = "The difference is the risk difference multiplied by 1000."
        return (
            AbsoluteEffect(
                label=None,
                comparator_per_1000=None,
                basis=effect.basis,
                source=source,
                intervention_per_1000=None,
                difference_per_1000=_per_thousand(*limited),
                capped=capped,
                note=note,
                footnote=notes.mark(source if note is None else f"{source} {note}"),
            ),
        )
    return tuple(
        _absolute(item, effect, analysis, bias, _origin(outcome), notes)
        for item in outcome.baseline_risks
    )


_Finding = tuple[DowngradeDomain, Signal, str, str]


def _inconsistency(effect: OutcomeEffect, analysis: MetaAnalysisResult) -> Iterator[_Finding]:
    spread, interval = analysis.heterogeneity, analysis.prediction_interval
    if spread is None:
        yield (
            "inconsistency",
            "information",
            "Only one study has an estimable effect.",
            "Inconsistency between studies cannot be seen in one study.",
        )
        return
    share = round(spread.i_squared_percent, 9)
    signal: Signal = "concern" if share >= 50 else "no_concern" if share <= 40 else "information"
    yield (
        "inconsistency",
        signal,
        f"I\u00b2 = {share:.1f}% over {len(analysis.studies)} studies.",
        "Rough guide in Cochrane Handbook 10.10.2: 0% to 40% might not be important, 50% to 90% "
        "may be substantial, 75% to 100% considerable. Direction and size of the effects matter "
        "as well.",
    )
    if interval is None:
        return
    crosses = _includes_no_effect(effect.measure, interval.low, interval.high)
    settled = not _includes_no_effect(effect.measure, effect.ci_low, effect.ci_high)
    shown = interval_text(effect.estimate, interval.low, interval.high, effect.measure)
    yield (
        "inconsistency",
        ("concern" if settled else "information") if crosses else "no_concern",
        f"95% prediction interval {'includes' if crosses else 'excludes'} no effect: {shown}.",
        "The prediction interval is the range expected for the true effect in a similar new "
        "study (Handbook 10.10.4.3).",
    )


def _imprecision(
    outcome: OutcomeInput,
    effect: OutcomeEffect,
    absolutes: Sequence[AbsoluteEffect],
    participants: SourcedCount | None,
    events: SourcedCount | None,
) -> Iterator[_Finding]:
    intervals: list[tuple[str, float, float]] = [
        (
            "" if item.label is None else f" ({item.label})",
            item.difference_per_1000.ci_low,
            item.difference_per_1000.ci_high,
        )
        for item in absolutes
        if item.difference_per_1000 is not None
    ]
    unit = " per 1000"
    if effect.measure in CONTINUOUS_MEASURES:
        intervals, unit = [("", effect.ci_low, effect.ci_high)], ""
    shown = interval_text(effect.estimate, effect.ci_low, effect.ci_high, effect.measure)
    crosses = _includes_no_effect(effect.measure, effect.ci_low, effect.ci_high)
    judged: Signal = "concern" if crosses else "no_concern"
    by_threshold = bool(outcome.decision_thresholds and intervals)
    signal: Signal = "information" if by_threshold else judged
    yield (
        "imprecision",
        signal,
        f"95% confidence interval {'includes' if crosses else 'excludes'} no effect: {shown}.",
        "GRADE Guidance 34 compares the interval of the absolute effect with decision thresholds"
        + (
            ", which were supplied, so this line is for information."
            if by_threshold
            else "; none could be used here, so no effect is the only line checked."
        ),
    )
    for threshold in outcome.decision_thresholds:
        amount = f"{threshold:g}{unit}"
        if unit and threshold:
            amount = f"{abs(threshold):g} {'fewer' if threshold < 0 else 'more'}{unit}"
        for where, low, high in intervals:
            inside = _contains(low, threshold, high, 1000.0 if unit else max(abs(low), abs(high)))
            yield (
                "imprecision",
                "concern" if inside else "no_concern",
                f"The interval of the difference{where} {'includes' if inside else 'excludes'} "
                f"the decision threshold of {amount}.",
                "An interval that crosses the chosen threshold is a reason to consider rating "
                "down: by two levels if it includes both important benefit and important harm "
                "(Core GRADE 2, BMJ 2025), by up to three if it is very wide (GRADE Guidance 34).",
            )
    size = [
        _people(item.value, noun)
        for item, noun in ((participants, "participant"), (events, "event"))
        if item is not None
    ]
    if size:
        small = (
            effect.measure in CONTINUOUS_MEASURES
            and participants is not None
            and participants.value < SMALL_CONTINUOUS_SAMPLE
        )
        yield (
            "imprecision",
            "concern" if small else "information",
            f"{' and '.join(size)}.",
            "The GRADE Handbook (5.2.4) says to consider rating down a continuous outcome with "
            "fewer than 400 participants."
            if effect.measure in CONTINUOUS_MEASURES
            else "Compare with the optimal information size for this outcome (Handbook 14.2.2); "
            "this software does not calculate it.",
        )


def _share(weight: float) -> str:
    return "less than 0.1%" if weight < 0.05 else f"{weight:.1f}%"


@dataclass(frozen=True)
class _Bias:
    """``critical_positions`` count through the pooled studies and then the excluded ones."""

    finding: _Finding
    critical: tuple[CriticalStudy, ...]
    critical_positions: frozenset[int]
    unmatched: tuple[str, ...]


def _risk_of_bias(recorded: RecordedRiskOfBias, analysis: MetaAnalysisResult) -> _Bias:
    """How the weight is spread over the judgements; one key may belong to one study only."""
    owners: dict[str, set[int]] = {}
    studies = [
        (item.label, None if item.evidence is None else item.evidence.document_id)
        for item in analysis.studies
    ]
    everyone = [*studies, *((item.label, item.document_id) for item in analysis.excluded)]
    for index, names in enumerate(everyone):
        for name in names:
            if name is not None:
                owners.setdefault(name, set()).add(index)
    judged: dict[int, set[BiasJudgment]] = {}
    for key, judgement in recorded.judgements.items():
        matches = owners.get(key, set())
        if len(matches) > 1:
            raise _error(
                "ambiguous_study_label",
                "A risk-of-bias key matches several studies, by label or document ID. Give each "
                "study its own label, or use a document ID that is not another study's label.",
            )
        for index in matches:
            judged.setdefault(index, set()).add(judgement)
    if any(len(values) > 1 for values in judged.values()):
        raise _error(
            "conflicting_risk_of_bias",
            "One study has two different risk-of-bias judgements, by label and document ID.",
        )
    items: list[StudyResult | ExcludedStudy] = [*analysis.studies, *analysis.excluded]
    positions = [
        index
        for index, item in enumerate(items)
        if item.data is not None and judged.get(index) == {"critical"}
    ]
    critical = tuple(
        CriticalStudy(
            label=everyone[index][0],
            document_id=everyone[index][1],
            in_effect=index < len(analysis.studies),
        )
        for index in positions
    )
    weights: dict[BiasJudgment | None, float] = {}
    for index, study in enumerate(analysis.studies):
        value = next(iter(judged.get(index, ())), None)
        weight = 100.0 if study.weight_percent is None else study.weight_percent
        weights[value] = weights.get(value, 0.0) + weight
    parts = [
        f"{_share(weights[key])} {words}" for key, words in BIAS_WORDS.items() if key in weights
    ]
    if None in weights:
        parts.append(f"{_share(weights[None])} without a judgement")
    guidance = (
        "Core GRADE 4 (BMJ 2025) suggests that high-risk studies dominate above 65% of the weight "
        "and possibly from 55%. Below that, compare their results with those of the other studies."
    )
    if "critical" in weights:
        guidance = (
            "The Cochrane Handbook (25.3.5) says that a study at critical risk of bias should not "
            f"be included in any synthesis, whatever its weight. {guidance}"
        )
    worst = round(sum(weights.get(key, 0.0) for key in ("high", "serious", "critical")), 9)
    signal: Signal = "information"
    if "critical" in weights or worst >= DOMINANT_WEIGHT:
        signal = "concern"
    elif recorded.tool == "rob2" and set(weights) == {"low"}:
        signal = "no_concern"
    return _Bias(
        finding=(
            "risk_of_bias",
            signal,
            f"Share of the weight by study: {', '.join(parts)}.",
            guidance,
        ),
        critical=critical,
        critical_positions=frozenset(positions),
        unmatched=tuple(sorted(set(recorded.judgements) - set(owners))),
    )


def _suggestions(findings: Sequence[_Finding], downgrades: Downgrades) -> tuple[Suggestion, ...]:
    concerned = {domain for domain, signal, _, _ in findings if signal == "concern"}
    rows = []
    for domain, signal, observation, guidance in findings:
        levels = getattr(downgrades, domain).levels
        differs = (signal == "concern" and levels == 0) or (
            signal == "no_concern" and levels < 0 and domain not in concerned
        )
        rows.append(
            Suggestion(
                domain=domain,
                signal=signal,
                observation=observation,
                guidance=guidance,
                reviewer_levels=levels,
                differs=differs,
            )
        )
    return tuple(rows)


def _same(first: str, second: str) -> bool:
    return " ".join(first.split()).casefold() == " ".join(second.split()).casefold()


def _direction(request: SummaryOfFindingsRequest, analysis: MetaAnalysisResult) -> str | None:
    """Refuse a comparison that is the wrong way round; mention labels that differ."""
    arms = (analysis.options.treatment_label, analysis.options.control_label)
    if not _same(request.intervention, request.comparison) and (
        _same(arms[0], request.comparison) or _same(arms[1], request.intervention)
    ):
        raise _error(
            "reversed_comparison",
            "The meta-analysis compares the groups the other way round: its treatment group is "
            "the comparison of this table, or its control group the intervention. Swap the groups "
            "in one of them.",
        )
    defaults = tuple(
        SynthesisOptions.model_fields[name].default for name in ("treatment_label", "control_label")
    )
    if arms == defaults or (
        _same(arms[0], request.intervention) and _same(arms[1], request.comparison)
    ):
        return None
    return (
        f"The meta-analysis compares {arms[0]} with {arms[1]}, and this table "
        f"{request.intervention} with {request.comparison}. Check that both mean the same groups "
        "in the same order."
    )


def _cautions(
    outcome: OutcomeInput,
    effect: OutcomeEffect | None,
    analysis: MetaAnalysisResult | None,
    bias: _Bias | None,
    direction: str | None,
) -> tuple[str, ...]:
    lines = []
    for pooled in (True, False):
        group = [] if bias is None else [item for item in bias.critical if item.in_effect == pooled]
        if not group:
            continue
        them = "it" if len(group) == 1 else "them"
        start, end = (
            ("The effect includes", f"Pool the studies again without {them}: the effect, its ")
            if pooled
            else (
                "The numbers of studies, participants and events include",
                f"Repeat the meta-analysis without {them} to correct these numbers.",
            )
        )
        if pooled:
            end += "direction and this row can change."
        lines.append(
            f"{start} {_study_count(len(group))} at critical risk of bias"
            f"{'' if pooled else ' that could not be pooled'}: {_critical_names(group)}. The "
            "Cochrane Handbook (25.3.5) says that such a study should not be included in any "
            f"synthesis. {end}"
        )
    if direction is not None:
        lines.append(direction)
    down = [getattr(outcome.downgrades, domain).levels for domain in DOWNGRADE_LABELS]
    raised = any(getattr(outcome.upgrades, domain).levels for domain in UPGRADE_LABELS)
    if raised and outcome.study_design == "randomised":
        lines.append(
            "The certainty of randomised evidence was raised. The Handbook (Figure 14.2.a) "
            "reserves this for non-randomised studies, with rare exceptions."
        )
    if raised and any(down):
        lines.append(
            "The certainty was both lowered and raised. The GRADE Handbook (5.3) says rating up "
            "should be rare when there are serious limitations."
        )
    if (
        outcome.study_design == "non_randomised_robins_i"
        and outcome.downgrades.risk_of_bias.levels > -2
    ):
        lines.append(
            "Non-randomised studies start at high because ROBINS-I was used, but risk of bias "
            "lowers the certainty by less than two levels. The Handbook (14.2.1) asks for a "
            "detailed justification of that."
        )
    if outcome.downgrades.publication_bias.levels < -1:
        lines.append(
            "The GRADE Handbook (5.2.5) suggests lowering by at most one level for publication "
            "bias."
        )
    if analysis is not None and analysis.excluded:
        lines.append(
            f"{len(analysis.excluded)} of {len(analysis.studies) + len(analysis.excluded)} "
            "studies are not in the calculation; the meta-analysis result lists the reasons."
        )
    if analysis is not None and effect is None:
        lines.append("No study in the meta-analysis has an estimable effect.")
    if analysis is not None:
        # The first line belongs to the whole table, and exclusions are counted above.
        lines += [
            line
            for line in analysis.cautions
            if line != COMPARABILITY_CAUTION and "are not in the calculation" not in line
        ]
    if bias is not None and bias.unmatched:
        lines.append(f"Risk-of-bias judgements that match no study here: {_names(bias.unmatched)}.")
    return tuple(lines)


def _rated(
    outcome: OutcomeInput, notes: _Footnotes
) -> tuple[tuple[RatedDomain, ...], tuple[RatedDomain, ...]]:
    def rate(domain: DowngradeDomain | UpgradeDomain, label: str, item: Judgement) -> RatedDomain:
        amount = abs(item.levels)
        levels = f"{amount} level" if amount == 1 else f"{amount} levels"
        if domain in UPGRADE_LABELS:
            wording = f"raised by {levels}" if amount else "not applied"
            change = f"raised by {levels}"
        else:
            wording = DOWNGRADE_WORDS[item.levels]
            change = f"lowered by {levels} ({wording})"
        # A reason given for "no concern" is kept as well, so the footnote names the domain.
        text = f"{label}, {change if amount else wording}: {item.reason}"
        return RatedDomain(
            domain=domain,
            label=label,
            levels=item.levels,
            wording=wording,
            reason=item.reason,
            footnote=None if item.reason is None else notes.mark(text),
        )

    return (
        tuple(
            rate(domain, label, getattr(outcome.downgrades, domain))
            for domain, label in DOWNGRADE_LABELS.items()
        ),
        tuple(
            rate(domain, label, getattr(outcome.upgrades, domain))
            for domain, label in UPGRADE_LABELS.items()
        ),
    )


def _outcome(
    outcome: OutcomeInput, request: SummaryOfFindingsRequest, notes: _Footnotes
) -> OutcomeResult:
    analysis = None if outcome.meta_analysis is None else _verified_analysis(outcome.meta_analysis)
    direction = None if analysis is None else _direction(request, analysis)
    bias = None
    if analysis is not None and outcome.risk_of_bias is not None:
        bias = _risk_of_bias(outcome.risk_of_bias, analysis)
    effect = _effect(outcome, analysis, bias, notes)
    studies, participants, events = _sizes(outcome, analysis, effect, notes)
    measure = effect.measure if effect is not None else None
    if analysis is not None:
        measure = analysis.options.measure
    absolutes = _absolutes(outcome, measure, effect, analysis, bias, notes)
    if (
        outcome.decision_thresholds
        and measure not in (*CONTINUOUS_MEASURES, "risk_difference")
        and not (measure in ABSOLUTE_MEASURES and outcome.baseline_risks)
    ):
        raise _error(
            "thresholds_not_applicable",
            "decision_thresholds need an absolute effect: add a baseline risk to a risk ratio or "
            "odds ratio, or use a risk difference or mean difference.",
        )
    findings: list[_Finding] = []
    if bias is not None and effect is not None:
        findings.append(bias.finding)
    if analysis is not None and effect is not None:
        findings += _inconsistency(effect, analysis)
    if effect is not None:
        findings += _imprecision(outcome, effect, absolutes, participants, events)
    downgrades, upgrades = _rated(outcome, notes)
    moved = sum(item.levels for item in (*downgrades, *upgrades))
    start = STARTING_LEVELS[outcome.study_design]
    level = min(max(CERTAINTY_LEVELS.index(start) + moved, 0), len(CERTAINTY_LEVELS) - 1)
    return OutcomeResult(
        name=outcome.name,
        details=outcome.details,
        study_design=outcome.study_design,
        starting_level=start,
        downgrades=downgrades,
        upgrades=upgrades,
        levels_moved=moved,
        certainty=CERTAINTY_LEVELS[level],
        studies=studies,
        participants=participants,
        events=events,
        effect=effect,
        absolute_effects=absolutes,
        suggestions=_suggestions(findings, outcome.downgrades),
        critical_studies=() if bias is None else bias.critical,
        cautions=_cautions(outcome, effect, analysis, bias, direction),
    )


METHODS = (
    "Certainty: start at high for randomised trials and for non-randomised studies assessed "
    "with ROBINS-I, otherwise at low; add the reviewer's levels; stop at high and very low "
    "(Cochrane Handbook 14.2).",
    "Risk with the intervention per 1000: 1000 x RR x baseline risk, or "
    "1000 x OR x baseline / (1 - baseline + OR x baseline). The difference is that risk minus "
    "the baseline risk. Interval limits use the limits of the ratio (Handbook 14.1.5.1, 15.4.4).",
    "Intervals of absolute effects leave out the uncertainty of the baseline risk.",
    "Differences are calculated before rounding, so they can differ by one from the difference "
    "of the printed risks.",
)


def summarize_findings(request: SummaryOfFindingsRequest) -> SummaryOfFindings:
    """Compute certainty, absolute effects and prompts for every outcome."""
    notes = _Footnotes()
    outcomes = tuple(_outcome(outcome, request, notes) for outcome in request.outcomes)
    cautions: tuple[str, ...] = ()
    if any(outcome.meta_analysis is not None for outcome in request.outcomes):
        cautions = (COMPARABILITY_CAUTION,)
    if len(outcomes) > ADVISED_OUTCOMES:
        cautions += (
            f"The table has {len(outcomes)} outcomes; the Handbook (14.1.6.2) allows at most "
            f"{ADVISED_OUTCOMES} in one table.",
        )
    content = json.dumps(request.model_dump(mode="json"), sort_keys=True, ensure_ascii=True)
    return SummaryOfFindings(
        title=request.title,
        population=request.population,
        setting=request.setting,
        intervention=request.intervention,
        comparison=request.comparison,
        outcomes=outcomes,
        footnotes=notes.all(),
        cautions=cautions,
        methods=METHODS,
        notice=NOTICE,
        request_sha256=hashlib.sha256(content.encode("ascii")).hexdigest(),
    )

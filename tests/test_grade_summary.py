"""GRADE certainty, absolute effects per 1000 and prompts, checked against the Cochrane Handbook."""

import csv
import io
import json
from collections.abc import Iterator
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scripts.demo_evidence_export import offline_settings
from scripts.grade_summary import main as run_command

from api.application import create_app
from storage.grade_render import render_csv, render_html, render_markdown
from storage.grade_summary import (
    MAX_REQUEST_BYTES,
    OutcomeResult,
    RecordedRiskOfBias,
    SummaryOfFindings,
    SummaryOfFindingsRequest,
    summarize_findings,
)
from storage.meta_analysis import MetaAnalysisRequest, analyze_studies
from storage.paper_collections import CollectionError
from storage.risk_of_bias import PaperRiskOfBiasSummary, RiskOfBiasSummary

DOMAINS = ("risk_of_bias", "inconsistency", "indirectness", "imprecision", "publication_bias")
URL = "/grade/summary-of-findings"


def _down(**levels: int) -> dict[str, Any]:
    return {
        domain: {"levels": levels[domain], "reason": f"Reason for {domain}."}
        if levels.get(domain)
        else {"levels": 0}
        for domain in DOMAINS
    }


def _effect(measure: str, estimate: float, low: float, high: float) -> dict[str, Any]:
    return {
        "measure": measure,
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "source": "Published review",
    }


def _outcome(**changes: object) -> dict[str, Any]:
    evidence = {} if {"meta_analysis", "effect"} & set(changes) else {"studies": 1}
    row = {"name": "Death", "study_design": "randomised", "downgrades": _down()}
    return {**row, **evidence, **changes}


def _request(*outcomes: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": "Drug A for condition B",
        "population": "Adults",
        "intervention": "drug A",
        "comparison": "placebo",
        "outcomes": list(outcomes),
    }


def _summary(*outcomes: dict[str, Any]) -> SummaryOfFindings:
    return summarize_findings(SummaryOfFindingsRequest.model_validate(_request(*outcomes)))


def _one(**changes: object) -> OutcomeResult:
    return _summary(_outcome(**changes)).outcomes[0]


def _baseline(risk: float, **changes: object) -> dict[str, Any]:
    return {"risk": risk, "source": "Registry", **changes}


def _study(label: str, *counts: int) -> dict[str, Any]:
    names = ("events_treatment", "total_treatment", "events_control", "total_control")
    return {"label": label, "counts": dict(zip(names, counts, strict=True))}


STUDIES = [
    _study("Alpha", 10, 100, 20, 100),
    _study("Beta", 5, 200, 30, 200),
    _study("Gamma", 40, 300, 42, 300),
]
ANALYSIS = {"measure": "risk_ratio", "studies": STUDIES}


def _result(analysis: dict[str, Any]) -> dict[str, Any]:
    pooled = analyze_studies(MetaAnalysisRequest.model_validate(analysis))
    return json.loads(pooled.model_dump_json())


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    path = tmp_path_factory.mktemp("grade") / "grade.sqlite3"
    with TestClient(create_app(offline_settings(path))) as value:
        yield value


@pytest.mark.parametrize(
    ("design", "down", "up", "certainty"),
    [
        ("randomised", {}, {}, "high"),
        ("randomised", {"risk_of_bias": -1, "imprecision": -1}, {}, "low"),
        ("randomised", {"risk_of_bias": -2, "inconsistency": -2}, {}, "very_low"),
        ("randomised", {"imprecision": -3}, {}, "very_low"),
        ("non_randomised", {}, {}, "low"),
        ("non_randomised", {}, {"large_effect": 2}, "high"),
        ("non_randomised", {}, {"large_effect": 2, "dose_response": 1}, "high"),
        ("non_randomised", {"indirectness": -1}, {"plausible_confounding": 1}, "low"),
        ("non_randomised_robins_i", {"risk_of_bias": -3}, {}, "very_low"),
        ("non_randomised_robins_i", {"risk_of_bias": -2}, {}, "low"),
    ],
)
def test_certainty_is_the_sum_of_the_levels(
    design: str, down: dict[str, int], up: dict[str, int], certainty: str
) -> None:
    upgrades = {name: {"levels": value, "reason": "Seen."} for name, value in up.items()}
    result = _one(study_design=design, downgrades=_down(**down), upgrades=upgrades)
    assert result.certainty == certainty
    assert result.levels_moved == sum(down.values()) + sum(up.values())


@pytest.mark.parametrize(
    "changes",
    [
        {"certainty": "high"},
        {"studies": None},
        {"downgrades": {**_down(), "imprecision": {"levels": -1}}},
        {"downgrades": {**_down(), "imprecision": {"levels": -1, "reason": "  "}}},
        {"downgrades": {key: value for key, value in _down().items() if key != "indirectness"}},
        {"downgrades": _down(risk_of_bias=-3)},
        {"downgrades": _down(inconsistency=-3)},
        {"downgrades": _down(indirectness=1)},
        {"upgrades": {"dose_response": {"levels": 2, "reason": "Seen."}}},
        {"upgrades": {"large_effect": {"levels": -1, "reason": "Seen."}}},
        {"baseline_risks": [{"risk": 0.0, "source": "x"}]},
        {"baseline_risks": [{"risk": 1.0, "source": "x"}]},
        {"baseline_risks": [{"risk": 30.0, "source": "x"}]},
        {"baseline_risks": [{"risk": 0.3}]},
        {"baseline_risks": [_baseline(0.1), _baseline(0.2)]},
        {"effect": _effect("risk_ratio", 0.9, 1.1, 0.8)},
        {"effect": _effect("risk_ratio", 0.0, 0.0, 0.8)},
        {"effect": _effect("risk_ratio", 0.9, 0.8, float("nan"))},
        {"participants": 10, "events": 11},
        {"meta_analysis": ANALYSIS, "effect": _effect("risk_ratio", 0.9, 0.8, 1.1)},
    ],
)
def test_impossible_or_unexplained_input_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _one(**changes)


@pytest.mark.parametrize(
    ("measure", "ratio", "baseline", "risks", "differences"),
    [
        # Figure 14.1.a: 1 per 1000 (0 to 3), and 6 per 1000 (2 to 15).
        ("risk_ratio", (0.10, 0.04, 0.26), 0.010, (1, 0, 3), (-9, -10, -7)),
        ("risk_ratio", (0.45, 0.18, 1.13), 0.013, (6, 2, 15), (-7, -11, 2)),
        # 15.4.4.2: 24 fewer per 1000. 15.4.4.3: 62 fewer per 1000.
        ("risk_ratio", (0.92, 0.85, 1.0), 0.3, (276, 255, 300), (-24, -45, 0)),
        ("odds_ratio", (0.73, 0.60, 0.90), 0.3, (238, 205, 278), (-62, -95, -22)),
    ],
)
def test_absolute_effects_match_the_handbook(
    measure: str,
    ratio: tuple[float, float, float],
    baseline: float,
    risks: tuple[int, int, int],
    differences: tuple[int, int, int],
) -> None:
    result = _one(effect=_effect(measure, *ratio), baseline_risks=[_baseline(baseline)])
    absolute = result.absolute_effects[0]
    assert absolute.intervention_per_1000 is not None
    assert absolute.difference_per_1000 is not None
    for item, expected in (
        (absolute.intervention_per_1000, risks),
        (absolute.difference_per_1000, differences),
    ):
        assert (round(item.estimate), round(item.ci_low), round(item.ci_high)) == expected


def test_a_risk_above_1000_per_1000_is_never_reported() -> None:
    beyond = _one(effect=_effect("risk_ratio", 2.5, 1.5, 4), baseline_risks=[_baseline(0.5)])
    assert beyond.absolute_effects[0].intervention_per_1000 is None
    assert "more than 1000" in (beyond.absolute_effects[0].note or "")

    limit = _one(effect=_effect("risk_ratio", 1.5, 1.1, 4), baseline_risks=[_baseline(0.5)])
    absolute = limit.absolute_effects[0]
    assert absolute.capped and absolute.intervention_per_1000 is not None
    assert absolute.intervention_per_1000.ci_high == 1000
    assert absolute.difference_per_1000 is not None
    assert absolute.difference_per_1000.ci_high == 500

    odds = _one(effect=_effect("odds_ratio", 50, 10, 1e9), baseline_risks=[_baseline(0.5)])
    assert odds.absolute_effects[0].intervention_per_1000 is not None
    assert odds.absolute_effects[0].intervention_per_1000.ci_high < 1000
    assert not odds.absolute_effects[0].capped


def test_median_baseline_counts_studies_without_events() -> None:
    empty = [_study("None 1", 0, 50, 0, 50), _study("None 2", 0, 60, 0, 60)]
    derived = [{"derive": "median_comparator_risk"}]
    result = _one(meta_analysis={**ANALYSIS, "studies": [*STUDIES, *empty]}, baseline_risks=derived)
    # Comparator risks 0, 0, 0.14, 0.15 and 0.20: the three pooled studies alone would give 0.15.
    assert result.absolute_effects[0].comparator_per_1000 == pytest.approx(140)
    assert result.studies is not None and result.studies.value == 5
    assert any("2 of 5 studies" in line for line in result.cautions)

    more = [*STUDIES[:1], *empty]
    zero = _one(meta_analysis={**ANALYSIS, "studies": more}, baseline_risks=derived)
    assert zero.absolute_effects[0].comparator_per_1000 == 0
    assert zero.absolute_effects[0].difference_per_1000 is None
    assert "No baseline risk given" not in render_markdown(
        _summary(_outcome(meta_analysis={**ANALYSIS, "studies": more}, baseline_risks=derived))
    )


def test_a_meta_analysis_request_and_its_result_give_the_same_row() -> None:
    evidence = {"baseline_risks": [{"derive": "median_comparator_risk"}]}
    direct = _one(meta_analysis=ANALYSIS, **evidence)
    supplied = _one(meta_analysis=_result(ANALYSIS), **evidence)
    origin = {"basis", "source", "footnote"}
    assert supplied.effect is not None and direct.effect is not None
    assert supplied.effect.model_dump(exclude=origin) == direct.effect.model_dump(exclude=origin)
    first, second = supplied.absolute_effects[0], direct.absolute_effects[0]
    assert first.model_dump(exclude=origin) == second.model_dump(exclude=origin)
    assert supplied.suggestions == direct.suggestions
    assert direct.participants is not None and direct.participants.value == 1200
    assert direct.events is not None and direct.events.value == 147


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("pooled", "ci_high"), 0.5),
        (("pooled", "estimate"), float("nan")),
        (("pooled",), None),
        (("heterogeneity", "i_squared_percent"), 3.0),
        (("prediction_interval",), None),
        (("studies", 0, "weight_percent"), 90.0),
        (("studies", 0, "data", "counts", "events_treatment"), 1),
        (("studies",), []),
    ],
)
def test_an_edited_meta_analysis_result_is_refused(path: tuple[Any, ...], value: object) -> None:
    result = _result(ANALYSIS)
    target = result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(CollectionError) as error:
        _one(meta_analysis=result)
    assert error.value.code == "meta_analysis_mismatch"


def test_a_table_needs_evidence_to_rate() -> None:
    empty = {**_result(ANALYSIS), "studies": [], "pooled": None, "heterogeneity": None}
    with pytest.raises(CollectionError) as error:
        _one(meta_analysis=empty)
    assert error.value.code == "no_evidence"
    # Without events in any arm there are studies to judge, but no effect to report.
    silent = {**ANALYSIS, "studies": [_study("None", 0, 50, 0, 50)]}
    result = _one(meta_analysis=silent, baseline_risks=[_baseline(0.1)])
    assert result.effect is None and result.absolute_effects[0].difference_per_1000 is None
    assert any("estimable effect" in line for line in result.cautions)


def test_prompts_are_shown_beside_the_judgement_and_never_change_it() -> None:
    evidence = {
        "meta_analysis": ANALYSIS,
        "risk_of_bias": {
            "tool": "rob2",
            "judgements": {"Alpha": "high", "Gamma": "high", "Beta": "low", "Typo": "high"},
        },
    }
    relaxed = _one(**evidence)
    strict = _one(**evidence, downgrades=_down(risk_of_bias=-1, inconsistency=-1))
    pooled = _result(ANALYSIS)
    weights = {study["label"]: study["weight_percent"] for study in pooled["studies"]}
    share = weights["Alpha"] + weights["Gamma"]

    assert (relaxed.certainty, strict.certainty) == ("high", "low")
    bias = relaxed.suggestions[0]
    assert bias.signal == "concern" and bias.differs
    assert f"{share:.1f}% at high risk of bias" in bias.observation
    assert not strict.suggestions[0].differs
    inconsistent = [item for item in relaxed.suggestions if item.domain == "inconsistency"]
    assert f"{pooled['heterogeneity']['i_squared_percent']:.1f}%" in inconsistent[0].observation
    assert inconsistent[0].differs
    assert "prediction interval includes no effect" in inconsistent[1].observation
    assert any("Typo" in line for line in relaxed.cautions)


def test_risk_of_bias_matches_document_ids_and_refuses_ambiguity() -> None:
    result = _result(ANALYSIS)
    for number, study in enumerate(result["studies"]):
        study["evidence"] = {
            "document_id": f"doc-{number}",
            "value_source": "consensus",
            "source_text_sha256": "0" * 64,
            "inputs": {},
        }
    recorded = {"tool": "robins_i", "judgements": {"doc-0": "critical", "doc-1": "moderate"}}
    text = _one(meta_analysis=result, risk_of_bias=recorded).suggestions[0].observation
    assert "at critical risk of bias" in text and "without a judgement" in text

    recorded["judgements"]["Alpha"] = "low"
    with pytest.raises(CollectionError) as conflict:
        _one(meta_analysis=result, risk_of_bias=recorded)
    assert conflict.value.code == "conflicting_risk_of_bias"

    twice = {**ANALYSIS, "studies": [STUDIES[0], STUDIES[0], STUDIES[1]]}
    judged = {"tool": "rob2", "judgements": {"Alpha": "high"}}
    with pytest.raises(CollectionError) as repeated:
        _one(meta_analysis=twice, risk_of_bias=judged)
    assert repeated.value.code == "ambiguous_study_label"
    with pytest.raises(ValidationError):
        RecordedRiskOfBias.model_validate({"tool": "rob2", "judgements": {"Alpha": "serious"}})


def test_a_collection_without_final_judgements_leaves_all_weight_unjudged() -> None:
    paper = {
        "document_id": "doc\x001",
        "title": "Paper",
        "status": "unassessed",
        "effective_domains": None,
        "effective_overall": None,
        "reviewers": (),
        "assessments": (),
        "consensus": None,
    }
    summary = RiskOfBiasSummary.model_construct(
        tool="rob2", studies=(PaperRiskOfBiasSummary.model_validate(paper),)
    )
    recorded = RecordedRiskOfBias.from_summary(summary)
    assert recorded.judgements == {}
    row = _one(meta_analysis=ANALYSIS, risk_of_bias=recorded.model_dump())
    assert "100.0% without a judgement" in row.suggestions[0].observation

    judged = {**paper, "status": "single_reviewer", "effective_overall": "high"}
    summary = RiskOfBiasSummary.model_construct(
        tool="rob2", studies=(PaperRiskOfBiasSummary.model_validate(judged),)
    )
    assert RecordedRiskOfBias.from_summary(summary).judgements == {"doc\x001": "high"}


def test_only_recalculated_numbers_are_shown() -> None:
    tiny = {
        "measure": "risk_ratio",
        "studies": [_published("A", 1.5e-9, 0.3), _published("B", 1.4e-9, 0.3)],
    }
    result = _result(tiny)
    result["pooled"]["ci_low"] = -1e-10
    with pytest.raises(CollectionError) as error:
        _one(meta_analysis=result)
    assert error.value.code == "meta_analysis_mismatch"

    close = _result(ANALYSIS)
    exact = close["pooled"]["estimate"]
    close["pooled"]["estimate"] = exact * (1 + 5e-10)
    row = _one(meta_analysis=close)
    assert row.effect is not None and row.effect.estimate == exact


def test_the_comparison_must_run_in_the_same_direction() -> None:
    for arms in (("Placebo", "Drug A"), ("placebo", "Control"), ("Treatment", "drug  a")):
        labels = {"treatment_label": arms[0], "control_label": " ".join(arms[1].split())}
        with pytest.raises(CollectionError) as error:
            _one(meta_analysis={**ANALYSIS, **labels})
        assert error.value.code == "reversed_comparison"
    named = {**ANALYSIS, "treatment_label": "Drug A 5 mg", "control_label": "Placebo"}
    row = _one(meta_analysis=named)
    assert row.effect is not None and "Drug A 5 mg versus Placebo" in row.effect.source
    assert any("same groups in the same order" in line for line in row.cautions)
    for labels in ({}, {"treatment_label": "Drug A", "control_label": "Placebo"}):
        plain = _one(meta_analysis={**ANALYSIS, **labels})
        assert not any("same groups" in line for line in plain.cautions)


def test_cautions_of_the_meta_analysis_are_carried_forward() -> None:
    zero = {**ANALYSIS, "studies": [*STUDIES, _study("Zero", 0, 50, 5, 50)]}
    for analysis in (zero, {**_result(zero), "cautions": []}):
        summary = _summary(_outcome(meta_analysis=analysis))
        assert any("continuity correction" in line for line in summary.outcomes[0].cautions)
        assert any("similar enough" in line for line in summary.cautions)


def test_decision_thresholds_use_the_absolute_effect() -> None:
    row = {
        "effect": _effect("risk_ratio", 0.9, 0.8, 1.05),
        "baseline_risks": [_baseline(0.1)],
    }
    without = _one(**row).suggestions[0]
    assert "includes no effect" in without.observation and without.differs

    # The difference is 10 fewer per 1000, from 20 fewer to 5 more.
    result = _one(**row, decision_thresholds=[-15.0, 10.0])
    null, lower, upper = result.suggestions
    assert null.signal == "information"
    assert "includes the decision threshold of 15 fewer per 1000" in lower.observation
    assert lower.differs and upper.signal == "no_concern"
    for changes in (
        {"effect": row["effect"]},
        {"effect": _effect("hazard_ratio", 0.9, 0.8, 1.05)},
    ):
        with pytest.raises(CollectionError) as error:
            _one(**changes, decision_thresholds=[-15.0])
        assert error.value.code == "thresholds_not_applicable"


def test_other_measures_are_shown_without_a_conversion() -> None:
    difference = _one(effect=_effect("risk_difference", -0.05, -0.09, -0.01))
    absolute = difference.absolute_effects[0].difference_per_1000
    assert absolute is not None and absolute.estimate == pytest.approx(-50)
    risk_table = render_markdown(
        _summary(_outcome(effect=_effect("risk_difference", -0.05, -0.09, -0.01)))
    )
    # Footnote a is the source of the effect, b the multiplication by 1000.
    assert "50 fewer per 1000 (90 fewer to 10 fewer) (a, b)" in risk_table

    small = _one(effect=_effect("mean_difference", -4.7, -4.9, -4.5), participants=246)
    assert [item.signal for item in small.suggestions] == ["no_concern", "concern"]
    table = render_markdown(
        _summary(
            _outcome(effect=_effect("mean_difference", -4.7, -4.9, -4.5)),
            _outcome(name="Survival", effect=_effect("hazard_ratio", 0.42, 0.25, 0.72)),
            _outcome(name="Harms"),
        )
    )
    assert "MD \u22124.70 (\u22124.90 to \u22124.50)" in table and "HR 0.42 (0.25 to 0.72)" in table
    for measure in ("hazard_ratio", "mean_difference"):
        with pytest.raises(CollectionError) as error:
            _one(effect=_effect(measure, 0.5, 0.4, 0.6), baseline_risks=[_baseline(0.1)])
        assert error.value.code == "baseline_not_applicable"


def test_counts_come_from_the_studies_unless_they_are_missing_there() -> None:
    with pytest.raises(CollectionError) as error:
        _one(meta_analysis=ANALYSIS, participants=1199)
    assert error.value.code == "conflicting_count"
    published = {"measure": "risk_ratio", "estimate": 0.8, "standard_error": 0.1}
    mixed = {**ANALYSIS, "studies": [*STUDIES, {"label": "Delta", "effect": published}]}
    assert _one(meta_analysis=mixed).participants is None
    means = {
        "mean_treatment": 1.0,
        "sd_treatment": 1.0,
        "total_treatment": 20,
        "mean_control": 2.0,
        "sd_control": 1.0,
        "total_control": 20,
    }
    continuous = {"measure": "mean_difference", "studies": [{"label": "M", "continuous": means}]}
    with pytest.raises(CollectionError):
        _one(meta_analysis=continuous, events=41)
    filled = _one(meta_analysis=mixed, participants=1500).participants
    assert filled is not None and (filled.value, filled.basis) == (1500, "supplied")


def test_unusual_ratings_get_a_caution() -> None:
    raised = _one(
        downgrades=_down(publication_bias=-2),
        upgrades={"large_effect": {"levels": 1, "reason": "RR 0.2."}},
    )
    assert len(raised.cautions) == 3
    assert any("ROBINS-I" in line for line in _one(study_design="non_randomised_robins_i").cautions)
    many = _summary(*(_outcome(name=f"Outcome {number}") for number in range(8)))
    assert many.cautions


def _published(label: str, estimate: float, error: float) -> dict[str, Any]:
    effect = {"measure": "risk_ratio", "estimate": estimate, "standard_error": error}
    return {"label": label, "effect": effect}


def test_a_study_at_critical_risk_is_reported_apart_at_any_weight() -> None:
    # Without "Large" the pooled risk ratio is 0.84; with it the direction turns to harm.
    studies = [_published("Small", 0.84, 0.036), _published("Large", 1.2445, 0.0402)]
    recorded = {"tool": "robins_i", "judgements": {"Small": "serious", "Large": "critical"}}
    row = _outcome(
        study_design="non_randomised_robins_i",
        downgrades=_down(risk_of_bias=-2),
        meta_analysis={"measure": "risk_ratio", "studies": studies},
        risk_of_bias=recorded,
    )
    summary = _summary(row)
    result = summary.outcomes[0]
    bias = result.suggestions[0]
    assert "at serious risk of bias" in bias.observation
    assert "at critical risk of bias" in bias.observation and bias.signal == "concern"
    warning = next(line for line in result.cautions if "critical risk of bias" in line)
    assert "Large" in warning and "should not be included in any synthesis" in warning
    assert "Pool the studies again without" in warning
    # The number itself carries the warning, not only a list under the table.
    assert result.effect is not None and "critical risk of bias" in result.effect.source

    tiny = [_published("Main", 0.8, 0.01), _published("Tiny", 0.8, 1.0)]
    light = _one(
        meta_analysis={"measure": "risk_ratio", "model": "fixed", "studies": tiny},
        risk_of_bias={"tool": "robins_i", "judgements": {"Main": "low", "Tiny": "critical"}},
    )
    assert light.suggestions[0].signal == "concern"
    assert "less than 0.1%" in light.suggestions[0].observation
    assert any("Tiny" in line for line in light.cautions)


def _with_ids(result: dict[str, Any], names: list[str]) -> dict[str, Any]:
    for study, name in zip(result["studies"], names, strict=True):
        study["evidence"] = {
            "document_id": name,
            "value_source": "consensus",
            "source_text_sha256": "0" * 64,
            "inputs": {},
        }
    return result


@pytest.mark.parametrize("from_result", [False, True])
def test_a_critical_study_outside_the_effect_is_not_silent(from_result: bool) -> None:
    alone: dict[str, Any] = {**ANALYSIS, "studies": STUDIES[:1]}
    both = {**ANALYSIS, "studies": [STUDIES[0], _study("Silent", 0, 100, 0, 100)]}
    row = {
        "study_design": "non_randomised_robins_i",
        "baseline_risks": [{"derive": "median_comparator_risk"}],
        "decision_thresholds": [-60.0],
    }
    judged = {"tool": "robins_i", "judgements": {"Alpha": "low", "Silent": "critical"}}
    clean = _one(**row, meta_analysis=alone)
    result = _one(**row, meta_analysis=_result(both) if from_result else both, risk_of_bias=judged)

    # The derived baseline ignores the critical study, so nothing calculated from it moves.
    absolute, expected = result.absolute_effects[0], clean.absolute_effects[0]
    assert absolute.comparator_per_1000 == expected.comparator_per_1000 == pytest.approx(200)
    assert absolute.difference_per_1000 == expected.difference_per_1000
    assert "leaves out 1 study at critical risk of bias" in absolute.source
    crossing = [item.signal for item in result.suggestions if "threshold of" in item.observation]
    assert crossing == ["concern"]

    # Its participants are still counted, and that is said.
    assert result.participants is not None and result.participants.value == 400
    warning = next(line for line in result.cautions if "critical risk of bias" in line)
    assert "numbers of studies, participants and events" in warning and "Silent" in warning
    assert [(item.label, item.in_effect) for item in result.critical_studies] == [("Silent", False)]


def test_a_baseline_needs_a_study_that_is_not_at_critical_risk() -> None:
    judged = {"tool": "robins_i", "judgements": {"Alpha": "critical"}}
    with pytest.raises(CollectionError) as error:
        _one(
            meta_analysis={**ANALYSIS, "studies": STUDIES[:1]},
            risk_of_bias=judged,
            baseline_risks=[{"derive": "median_comparator_risk"}],
        )
    assert error.value.code == "baseline_not_derivable"


def test_every_critical_study_can_be_identified() -> None:
    studies = [_study("Smith 2025", 10 + n, 100, 20, 100) for n in range(8)]
    names = [f"doc-{n}" for n in range(8)]
    result = _with_ids(_result({**ANALYSIS, "studies": studies}), names)
    judgements = {name: "critical" if n < 6 else "low" for n, name in enumerate(names)}
    summary = _summary(
        _outcome(meta_analysis=result, risk_of_bias={"tool": "robins_i", "judgements": judgements})
    )
    row = summary.outcomes[0]
    assert [item.document_id for item in row.critical_studies] == names[:6]
    assert {item.label for item in row.critical_studies} == {"Smith 2025"}
    for text in (render_markdown(summary), render_html(summary), render_csv(summary)):
        assert all(name in text for name in names[:6]) and "doc-6" not in text


def test_numbers_from_a_supplied_result_are_not_called_computed() -> None:
    studies = [_study("One", 0, 100, 10, 100), _study("Two", 8, 100, 16, 100)]
    analysis = {"measure": "risk_difference", "studies": studies}
    direct = _one(meta_analysis=analysis)
    assert direct.participants is not None and direct.participants.basis == "computed"

    result = _result(analysis)
    # An arm without events has no variance, so this change leaves every pooled number alone.
    result["studies"][0]["data"]["counts"]["total_treatment"] = 1000
    summary = _summary(_outcome(meta_analysis=result))
    row = summary.outcomes[0]
    assert row.participants is not None and row.studies is not None and row.events is not None
    assert row.effect is not None
    assert {row.participants.basis, row.studies.basis, row.events.basis, row.effect.basis} == {
        "supplied"
    }
    source = next(note for note in summary.footnotes if note.mark == row.participants.footnote)
    assert "study data in it were not checked" in source.text
    derived = [{"derive": "median_comparator_risk"}]
    baseline = _one(meta_analysis=_result(ANALYSIS), baseline_risks=derived).absolute_effects[0]
    assert baseline.basis == "supplied"


def test_studies_without_events_keep_their_participants() -> None:
    # Handbook Figure 14.1.a keeps 2821 participants in 9 studies for an outcome without events.
    sizes = [(150, 150)] * 8 + [(210, 211)]
    silent = {
        "measure": "risk_ratio",
        "studies": [_study(f"S{n}", 0, a, 0, b) for n, (a, b) in enumerate(sizes)],
    }
    row = _outcome(meta_analysis=silent, studies=9, participants=2821, events=0)
    result = _summary(row).outcomes[0]
    assert result.effect is None
    counts = (result.studies, result.participants, result.events)
    assert [item and item.value for item in counts] == [9, 2821, 0]
    assert "2821, 0 with the event (9 studies)" in render_markdown(_summary(row))

    mixed = {**ANALYSIS, "studies": [*STUDIES, _study("None", 0, 50, 0, 50)]}
    partly = _one(meta_analysis=mixed)
    assert partly.studies is not None and partly.studies.value == 4
    assert partly.participants is not None and partly.participants.value == 1300
    assert partly.effect is not None and "3 studies" in partly.effect.source


def test_a_result_without_any_study_data_cannot_be_rated() -> None:
    absent = {"label": "Paper", "code": "not_extracted", "reason": "No extracted values."}
    empty = {
        **_result(ANALYSIS),
        "studies": [],
        "excluded": [absent],
        "pooled": None,
        "heterogeneity": None,
        "prediction_interval": None,
    }
    with pytest.raises(CollectionError) as error:
        _one(meta_analysis=empty)
    assert error.value.code == "no_evidence"


@pytest.mark.parametrize(
    "supplied",
    [
        {"participants": 1},
        {"participants": 199, "events": 30},
        {"participants": 5000, "events": 0},
        {"events": 29},
        # 210 people with 100 events leave 110 without one; the known study alone has 170.
        {"participants": 210, "events": 100},
        # The other study has two groups, so at least two people.
        {"participants": 201},
    ],
)
def test_totals_below_what_the_known_studies_hold_are_refused(supplied: dict[str, int]) -> None:
    known = _study("Known", 10, 100, 20, 100)
    analysis = {"measure": "risk_ratio", "studies": [known, _published("Other", 0.8, 0.1)]}
    with pytest.raises(CollectionError) as error:
        _one(meta_analysis=analysis, **supplied)
    assert error.value.code == "conflicting_count"
    assert _one(meta_analysis=analysis, participants=400, events=50).events is not None
    assert _one(meta_analysis=analysis, participants=202).participants is not None


def test_a_study_that_reports_only_an_effect_has_participants() -> None:
    only = {"measure": "risk_ratio", "studies": [_published("A", 0.8, 0.1)]}
    pooled = _effect("risk_ratio", 0.8, 0.7, 0.9)
    for evidence, least in (
        ({"meta_analysis": only}, 2),
        ({"effect": pooled}, 2),
        ({"effect": pooled, "studies": 9}, 18),
        ({"studies": 3}, 3),
    ):
        for people in (0, least - 1):
            with pytest.raises(CollectionError) as error:
                _one(**evidence, participants=people)
            assert error.value.code == "conflicting_count"
        assert _one(**evidence, participants=least).participants is not None


def test_one_risk_of_bias_key_belongs_to_one_study() -> None:
    for keys in (("A", " A "), (" A ", "A")):
        with pytest.raises(ValidationError):
            RecordedRiskOfBias.model_validate(
                {"tool": "rob2", "judgements": {keys[0]: "high", keys[1]: "low"}}
            )

    result = _result(ANALYSIS)
    for study, name in zip(result["studies"], ("Beta", "doc-2", "doc-3"), strict=True):
        study["evidence"] = {
            "document_id": name,
            "value_source": "consensus",
            "source_text_sha256": "0" * 64,
            "inputs": {},
        }
    # Keys are never rewritten: only the exact label counts, whatever the order.
    spaced = {**ANALYSIS, "studies": [{**STUDIES[0], "label": "A b"}]}
    for order in (("A b", "A  b"), ("A  b", "A b")):
        judgements = {key: "high" if key == "A b" else "low" for key in order}
        row = _one(meta_analysis=spaced, risk_of_bias={"tool": "rob2", "judgements": judgements})
        assert "100.0% at high risk" in row.suggestions[0].observation
        assert any("match no study" in line for line in row.cautions)

    # "Beta" is the document ID of Alpha and the label of the second study.
    with pytest.raises(CollectionError) as error:
        _one(
            meta_analysis=result,
            risk_of_bias={"tool": "rob2", "judgements": {"Beta": "high"}},
        )
    assert error.value.code == "ambiguous_study_label"


@pytest.mark.parametrize(
    ("tool", "judgement", "words"),
    [
        ("rob2", "some_concerns", "with some concerns"),
        ("robins_i", "no_information", "without enough information"),
        ("robins_i", "moderate", "at moderate risk of bias"),
    ],
)
def test_unclear_risk_of_bias_never_contradicts_the_reviewer(
    tool: str, judgement: str, words: str
) -> None:
    result = _one(
        meta_analysis={**ANALYSIS, "studies": STUDIES[:1]},
        downgrades=_down(risk_of_bias=-1),
        risk_of_bias={"tool": tool, "judgements": {"Alpha": judgement}},
    )
    bias = result.suggestions[0]
    assert (bias.signal, bias.differs) == ("information", False)
    assert words in bias.observation and "100.0%" in bias.observation


def test_limits_that_touch_a_line_include_it_despite_rounding() -> None:
    # 1000 * (0.8 * 0.1 - 0.1) is -19.99999999999999 in floating point.
    result = _one(
        effect=_effect("risk_ratio", 0.9, 0.8, 1.05),
        baseline_risks=[_baseline(0.1)],
        decision_thresholds=[-20.0, 5.0, -20.1, 5.1],
    )
    assert ["includes" in item.observation for item in result.suggestions[1:]] == [
        True,
        True,
        False,
        False,
    ]
    # The limits go through logarithms here, which leaves the upper one a hair below 1.
    exact = {"measure": "risk_ratio", "estimate": 0.7, "ci_low": 0.49, "ci_high": 1.0}
    single = _one(
        meta_analysis={"measure": "risk_ratio", "studies": [{"label": "A", "effect": exact}]}
    )
    assert single.effect is not None and single.effect.ci_high == pytest.approx(1)
    null = next(item for item in single.suggestions if item.domain == "imprecision")
    assert "includes no effect" in null.observation


@pytest.mark.parametrize(
    ("effect", "baseline", "shown"),
    [
        (
            _effect("risk_ratio", 0.99, 0.98, 0.999),
            0.01,
            [
                "10.00 per 1000",
                "9.90 per 1000 (9.80 to 9.99)",
                "0.10 fewer per 1000 (0.20 fewer to 0.01 fewer)",
            ],
        ),
        (
            _effect("risk_ratio", 0.92, 0.85, 1.0),
            0.3,
            ["276 per 1000 (255 to 300)", "24 fewer per 1000 (45 fewer to 0 fewer)"],
        ),
        (
            _effect("risk_ratio", 0.9999999999, 0.8, 1.2),
            0.3,
            ["less than 1 fewer per 1000 (60 fewer to 60 more)"],
        ),
        (
            _effect("risk_ratio", 1.00003, 0.975, 1.024),
            0.0148,
            ["less than 0.1 more per 1000 (0.4 fewer to 0.4 more)"],
        ),
        (
            _effect("risk_difference", 0.0, -0.01, 0.01),
            None,
            ["0 fewer per 1000 (10 fewer to 10 more)"],
        ),
        (
            _effect("risk_difference", -0.0002, -0.0004, 0.02),
            None,
            ["0.2 fewer per 1000 (0.4 fewer to 20.0 more)"],
        ),
    ],
)
def test_rounding_never_hides_an_effect(
    effect: dict[str, Any], baseline: float | None, shown: list[str]
) -> None:
    risks = [] if baseline is None else [_baseline(baseline)]
    table = render_markdown(_summary(_outcome(effect=effect, baseline_risks=risks)))
    assert all(text in table for text in shown), table


class _Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.seen.append((tag, dict(attrs)))


def test_supplied_text_stays_text_in_every_format() -> None:
    hostile = '=HYPERLINK("x")|<script>alert(1)</script>[a](b)'
    row = _outcome(
        name=hostile,
        downgrades={**_down(), "imprecision": {"levels": -1, "reason": hostile}},
        effect=_effect("risk_ratio", 0.5, 0.4, 0.6),
        baseline_risks=[_baseline(0.0004, label=hostile)],
    )
    result = _summary(row)

    table = next(line for line in render_markdown(result).splitlines() if "per 1000" in line)
    assert table.replace("\\|", "").count("|") == 8
    assert "<script>" not in render_markdown(result).replace("\\<", "")
    assert "0.40 per 1000" in table and "0.20 per 1000 (0.16 to 0.24)" in table

    tags = _Tags()
    tags.feed(render_html(result))
    names = [tag for tag, _ in tags.seen]
    assert "script" not in names and names.count("caption") == 2
    links = {attrs["href"] for tag, attrs in tags.seen if tag == "a"}
    assert links == {f"#{attrs['id']}" for tag, attrs in tags.seen if tag == "li" and attrs}

    rows = list(csv.DictReader(io.StringIO(render_csv(result), newline="")))
    assert rows[0]["outcome"] == "'" + hostile
    assert float(rows[0]["intervention_per_1000"]) == pytest.approx(0.2)
    assert all(not cell.startswith(("=", "+", "@")) for cell in rows[0].values())
    assert "not an automatic GRADE assessment" in rows[0]["notice"]
    assert (rows[0]["intervention"], rows[0]["comparison"]) == ("'drug A", "'placebo")
    counted = _summary(_outcome(meta_analysis=ANALYSIS))
    row = next(csv.DictReader(io.StringIO(render_csv(counted), newline="")))
    assert (row["participants"], row["participants_basis"]) == ("1200", "'computed")
    assert "Meta-analysis of 3 studies" in row["counts_source"]


def test_footnote_marks_continue_after_z_and_repeat_for_equal_text() -> None:
    rows = []
    for number in range(20):
        reasons = {domain: {"levels": -1, "reason": f"Reason {number}."} for domain in DOMAINS[:2]}
        rows.append(_outcome(name=f"Outcome {number}", downgrades={**_down(), **reasons}))
    marks = [note.mark for note in _summary(*rows).footnotes]
    assert (marks[0], marks[25], marks[26], marks[39]) == ("a", "z", "aa", "an")
    same = _summary(
        _outcome(downgrades=_down(imprecision=-1)), rows[0] | {"downgrades": _down(imprecision=-1)}
    )
    # The shared reason, and the number of studies that both outcomes supply.
    assert len(same.footnotes) == 2


def test_endpoint_formats_and_errors(client: TestClient) -> None:
    body = _request(_outcome(meta_analysis=_result(ANALYSIS)))
    answer = client.post(URL, json=body)
    assert answer.status_code == 200 and answer.json()["outcomes"][0]["certainty"] == "high"
    for format, media in (
        ("markdown", "text/markdown"),
        ("html", "text/html"),
        ("csv", "text/csv"),
    ):
        download = client.post(URL, params={"format": format}, json=body)
        assert download.headers["content-type"].startswith(media)
        assert download.headers["content-disposition"].startswith("attachment")
        assert "sandbox" in download.headers["content-security-policy"]

    secret = _request(_outcome(downgrades={**_down(), "imprecision": {"levels": "PRIVATE"}}))
    refused = client.post(URL, json=secret)
    assert refused.status_code == 422 and "PRIVATE" not in refused.text
    assert refused.json()["detail"]["errors"][0]["loc"][-2:] == ["imprecision", "levels"]
    text = json.dumps(_request(_outcome()))
    repeated = text.replace('"levels": 0', '"levels": 0, "levels": 0', 1)
    assert "repeats a key" in client.post(URL, content=repeated).text
    assert client.post(URL, content="{").status_code == 422
    large = client.post(URL, content=b" " * (MAX_REQUEST_BYTES + 1))
    assert large.status_code == 413
    assert large.json()["detail"]["code"] == "grade_request_too_large"


def test_command_writes_the_same_table_as_the_endpoint(
    client: TestClient, tmp_path: Path, capfdbinary: pytest.CaptureFixture[bytes]
) -> None:
    body = _request(_outcome(meta_analysis=ANALYSIS))
    path = tmp_path / "request.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    for format in ("markdown", "csv", "html", "json"):
        run_command([str(path), "--format", format])
        expected = client.post(URL, params={"format": format}, json=body).content
        assert capfdbinary.readouterr().out == expected

    broken = deepcopy(body)
    broken["outcomes"][0]["downgrades"]["imprecision"]["levels"] = -1
    for text in (json.dumps(broken), "{", '{"title": 1, "title": 2}', "[" * 100_000):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit) as stopped:
            run_command([str(path)])
        assert stopped.value.code == 2 and capfdbinary.readouterr().out == b""

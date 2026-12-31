# GRADE summary of findings guide

After pooling studies, a systematic review has to say how far each result can be trusted. GRADE
is the usual method. For every outcome, a reviewer starts from the study design, considers five
reasons to lower the certainty and three to raise it, and ends at one of four levels: high,
moderate, low or very low. A **Summary of Findings** table shows the levels next to the effects,
including how many people per 1000 are affected with and without the intervention.

This feature adds up the reviewer's judgements, calculates the effects per 1000 and writes the
table.

> **It supports a human judgement. It is not an automatic GRADE rating.** You judge every domain
> and give the reasons. The software adds the levels up and shows what the data say beside each
> judgement. It never changes a judgement, and it cannot tell whether a concern is serious.

![Summary of Findings table in a browser, followed by four panels of measured demo output](../assets/grade-summary.gif)

*Generated from an executed offline run of `scripts/demo_grade_summary.py`. The first frame is a
browser rendering of the demo's own HTML table; the [transcript](../assets/grade-summary.txt) is
the text alternative.*

- [Quick start](#quick-start)
- [Judge the domains](#judge-the-domains)
- [Supply the effect](#supply-the-effect)
- [Effects per 1000 people](#effects-per-1000-people)
- [Points to check against the data](#points-to-check-against-the-data)
- [Output](#output)
- [How it was checked](#how-it-was-checked)
- [Comparison with other tools](#comparison-with-other-tools)
- [Errors](#errors)
- [Limits](#limits)

## Quick start

Save this as `request.json`. It holds two rows of Figure 14.1.a in the
[Cochrane Handbook, chapter 14](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-14).

```json
{
  "title": "Compression stockings on long flights",
  "population": "Anyone taking a flight of more than six hours",
  "setting": "International air travel",
  "intervention": "stockings",
  "comparison": "no stockings",
  "outcomes": [
    {
      "name": "Symptomless deep vein thrombosis",
      "study_design": "randomised",
      "downgrades": {
        "risk_of_bias": {"levels": 0},
        "inconsistency": {"levels": 0},
        "indirectness": {"levels": 0},
        "imprecision": {"levels": 0},
        "publication_bias": {"levels": 0}
      },
      "effect": {
        "measure": "risk_ratio",
        "estimate": 0.1,
        "ci_low": 0.04,
        "ci_high": 0.26,
        "source": "Cochrane Handbook, Figure 14.1.a"
      },
      "studies": 9,
      "participants": 2637,
      "baseline_risks": [
        {
          "label": "Low risk population",
          "risk": 0.01,
          "source": "Handbook Figure 14.1.a, low risk population"
        }
      ]
    },
    {
      "name": "Superficial vein thrombosis",
      "study_design": "randomised",
      "downgrades": {
        "risk_of_bias": {"levels": 0},
        "inconsistency": {"levels": 0},
        "indirectness": {"levels": 0},
        "imprecision": {
          "levels": -1,
          "reason": "The interval includes no difference and a small increase."
        },
        "publication_bias": {"levels": 0}
      },
      "effect": {
        "measure": "risk_ratio",
        "estimate": 0.45,
        "ci_low": 0.18,
        "ci_high": 1.13,
        "source": "Cochrane Handbook, Figure 14.1.a"
      },
      "studies": 8,
      "participants": 1804,
      "baseline_risks": [
        {
          "risk": 0.013,
          "source": "Handbook Figure 14.1.a"
        }
      ]
    }
  ]
}
```

Write the table with the command (after `pip install -e .`; in a checkout without it, use
`PYTHONPATH=src:. python scripts/grade_summary.py`):

```bash
scholar-rag-grade request.json > table.md
scholar-rag-grade request.json --format html > table.html
```

With the API running (see the [quickstart](../../QUICKSTART.md)):

```bash
curl -s -X POST "http://localhost:8000/grade/summary-of-findings?format=markdown" \
  -H "Content-Type: application/json" -d @request.json
```

From Python, without a server (`PYTHONPATH=src` in a checkout):

```python
from pathlib import Path

from storage.grade_render import render_markdown
from storage.grade_summary import SummaryOfFindingsRequest, summarize_findings

request = SummaryOfFindingsRequest.model_validate_json(Path("request.json").read_text())
result = summarize_findings(request)
print(result.outcomes[1].certainty)  # moderate
print(render_markdown(result))
```

All three give the same table:

| Outcome | Participants (studies) | Relative effect (95% CI) | Risk with no stockings | Risk with stockings (95% CI) | Difference (95% CI) | Certainty of the evidence (GRADE) |
| --- | --- | --- | --- | --- | --- | --- |
| Symptomless deep vein thrombosis \[Low risk population\] | 2637 (9 studies) (a) | RR 0.10 (0.04 to 0.26) (a) | 10 per 1000 (b) | 1 per 1000 (0 to 3) | 9 fewer per 1000 (10 fewer to 7 fewer) | ⊕⊕⊕⊕ High |
| Superficial vein thrombosis | 1804 (8 studies) (a) | RR 0.45 (0.18 to 1.13) (a) | 13 per 1000 (c) | 6 per 1000 (2 to 15) | 7 fewer per 1000 (11 fewer to 2 more) | ⊕⊕⊕◯ Moderate (d) |

The Handbook prints the same risks (1 per 1000, 0 to 3; and 6 per 1000, 2 to 15) and the same
certainty. The letters refer to footnotes with your reasons and the source of each number.

## Judge the domains

`study_design` sets the starting level:

| `study_design` | Start | Use for |
| --- | --- | --- |
| `randomised` | High | Randomised trials |
| `non_randomised` | Low | Other studies of interventions |
| `non_randomised_robins_i` | High | The same, if risk of bias was assessed with ROBINS-I |

ROBINS-I already counts the lack of randomisation as a bias, so the Handbook (14.2.1) lets such
evidence start at high. It also says that this evidence should generally be lowered by two levels
for risk of bias, and the table shows a caution if you lower it by less. The newer Core GRADE
series starts all non-randomised studies at low.

`downgrades` must contain all five domains, so that a forgotten one cannot pass as "no concern".
`upgrades` may be left out.

| Domain | Allowed levels |
| --- | --- |
| `risk_of_bias` | 0, -1, -2; also -3 with `non_randomised_robins_i` |
| `imprecision` | 0, -1, -2, -3 |
| `inconsistency`, `indirectness`, `publication_bias` | 0, -1, -2 |
| `large_effect` | 0, 1, 2 |
| `dose_response`, `plausible_confounding` | 0, 1 |

Every level other than 0 needs a `reason`. A reason for 0 is optional and is printed too.

Three levels are allowed only where the guidance we read names them. The Handbook (14.2.2) does so
for non-randomised studies assessed with ROBINS-I, and
[GRADE Guidance 34](https://pubmed.ncbi.nlm.nih.gov/35934265/) for imprecision. The word for it is
["extremely serious"](https://pubmed.ncbi.nlm.nih.gov/31866468/).

The certainty is the start plus all levels, stopped at high and at very low. A request that
contains a `certainty` is refused. The table adds a caution, without changing anything, if you:

- raise the certainty of randomised evidence, which the Handbook reserves for rare exceptions;
- both lower and raise the certainty of one outcome;
- lower by two levels for publication bias, where the
  [GRADE Handbook](https://gdt.gradepro.org/app/handbook/handbook.html) (5.2.5) suggests at most one;
- list more than seven outcomes, the Handbook's maximum for one table.

## Supply the effect

Each outcome takes one of these. If nothing could be pooled, give the number of `studies` instead;
an outcome without any evidence is refused, because there is nothing to rate.

| Field | Content |
| --- | --- |
| `meta_analysis` | The request you sent to `POST /meta-analysis` (preferred), or the JSON result of either [meta-analysis route](META_ANALYSIS_GUIDE.md) |
| `effect` | A pooled effect calculated elsewhere: `measure`, `estimate`, `ci_low`, `ci_high` (95%) and its `source` |

Ratios are written as ratios and risk differences as proportions, as in the meta-analysis guide.

Send the meta-analysis request if you have it: everything is then calculated here, and marked
`computed`. A result is needed for a collection, whose numbers are not in the request. The studies
in a result are pooled again, and it is refused with `meta_analysis_mismatch` if the effect,
interval, weights, I² or prediction interval do not follow from them. That does not show that the
study data are unchanged: with no events in an arm, for example, a different arm size can leave
every pooled number the same. All numbers from a result are therefore marked `supplied`, and the
footnote says so. To put a saved result into a request:

```bash
jq --slurpfile m result.json '.outcomes[0].meta_analysis = $m[0]' request.json > full.json
```

The meta-analysis must compare the same groups in the same order as the table. Its
`treatment_label` and `control_label` appear in the footnote. If they are the table's comparison and
intervention, the request is refused as `reversed_comparison`; if they are worded differently, a
caution asks you to check. Cautions of the meta-analysis, for example about zero cells, are repeated
below the table.

Studies, participants and events are counted from every study in the meta-analysis that has data.
That includes studies without events, which cannot be pooled; a footnote then says how many. An
outcome with no event in any study shows its participants and studies, but no effect. If no study
has any data, for example because nothing was extracted, the request is refused.

If some studies have no counts, supply `participants` or `events` yourself; the footnote then says
so. A number that differs from complete study data is refused, and so is one that is too small: the
studies with counts already add up to more, or a study that reports only an effect would be left
with fewer than two participants.

## Effects per 1000 people

A ratio says little without the risk it applies to. Give one or more `baseline_risks`, the risk
without the intervention, for a risk ratio or odds ratio:

```json
{"label": "High risk population", "risk": 0.03, "source": "National registry, 5 years"}
```

`risk` is a proportion: 0.03 means 30 per 1000. It must lie between 0 and 1 and needs a `source`.
Alternatively, `{"derive": "median_comparator_risk"}` takes the median risk in the comparator
groups of the meta-analysis, as Handbook 14.1.6.3 suggests when baseline risk varies little. The
median includes studies without events, although they cannot be pooled, and leaves out studies that
you judged to be at critical risk of bias.

With baseline risk *B* (Handbook 14.1.5.1 and
[15.4.4](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-15)):

| Pooled effect | Risk with the intervention | Difference |
| --- | --- | --- |
| Risk ratio | RR × B | That risk minus B |
| Odds ratio | OR × B / (1 − B + OR × B) | That risk minus B |

The interval uses the same formula with the limits of the ratio. It leaves out the uncertainty of
the baseline risk.

| Case | What happens |
| --- | --- |
| A limit of the risk ratio implies more than 1000 per 1000 | The limit is shown as 1000, with a note |
| The risk ratio itself implies more than 1000 per 1000 | No absolute effect, with a note: this ratio cannot hold at this baseline |
| The supplied baseline risk is 0 or 1 | Refused |
| The derived median is 0 or 1 | The baseline is shown, but no absolute effect |
| Protective effect | The interval runs from the larger to the smaller reduction, for example "10 fewer to 7 fewer" |
| Risk difference | Multiplied by 1000; no baseline risk is needed or accepted |
| Mean difference, standardized mean difference | Shown in the difference column in its own unit |
| Hazard ratio | Shown as a ratio only |

Tables print whole people, or two significant digits if the baseline risk is below 10 per 1000. A
row gets up to three more decimals if rounding would make an estimate and its limits look equal, or
make an effect look like none. An estimate that is still too close to zero is printed as, for
example, "less than 1 fewer"; "0 fewer" means exactly none. JSON and CSV keep the unrounded values.
The difference is calculated before rounding, so it can be one off from the difference of the two
printed risks.

## Points to check against the data

A second table puts observations next to your judgements. Each one is marked "in line with the
judgement", "differs from the judgement" or "for information". Nothing is enforced.

| Domain | What is shown | Marked as a concern when |
| --- | --- | --- |
| Risk of bias | Share of the weight for each judgement, and without a judgement | Any study is at critical risk, or the share at high, serious or critical risk is at least 55% ([Core GRADE 4](https://www.bmj.com/content/389/bmj-2024-083864): possibly dominating from 55%, dominating above 65%) |
| Inconsistency | I² | It is at least 50% ([Handbook 10.10.2](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-10): may be substantial). Up to 40% counts as no concern |
| Inconsistency | Prediction interval | It includes no effect although the confidence interval does not |
| Imprecision | Whether the confidence interval includes no effect | It does, and no decision threshold could be used |
| Imprecision | Whether the interval of the difference includes a decision threshold | It does ([Core GRADE 2](https://www.bmj.com/content/389/bmj-2024-081904), GRADE Guidance 34) |
| Imprecision | Participants and events | A continuous outcome has fewer than 400 participants (GRADE Handbook 5.2.4) |

Nothing is suggested for indirectness or publication bias. For the latter, the
[sensitivity analysis](META_ANALYSIS_SENSITIVITY_GUIDE.md) draws a funnel plot and gives Egger's
test; judge them yourself.

`decision_thresholds` are the differences that would change a decision, for example
`[-10, 10]` for 10 fewer and 10 more per 1000. For mean differences, use the unit of the outcome.
An interval that ends on a threshold or on no effect counts as including it.

For risk of bias, give the overall judgement per study, by exact study label or document ID:

```json
{"risk_of_bias": {"tool": "rob2", "judgements": {"Aronson 1948": "high", "Stein & Aronson 1953": "some_concerns"}}}
```

**Critical risk of bias is different.** The Handbook
([25.3.5](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-25))
says that a study at critical risk "should not be included in any synthesis". One such study can
turn a benefit into a harm. If the pooled effect contains one, whatever its weight, the row's
footnote and a caution say so. The caution names every such study with its document ID and tells you
to pool again without it; the software does not do that for you. A critical study without events is
not in the effect, but its participants are counted, so it gets the same caution. The JSON lists all
of them under `critical_studies`.

"Some concerns", "moderate" and "no information" are listed with their weight. They neither
support nor contradict a judgement, so they are for information. If you recorded judgements with
the [risk-of-bias feature](RISK_OF_BIAS_GUIDE.md) and pooled the same collection, convert them:

```bash
curl -s "http://localhost:8000/collections/$C/risk-of-bias?tool=rob2" | jq '{tool,
  judgements: (.studies | map(select(.effective_overall)
    | {key: .document_id, value: .effective_overall}) | from_entries)}' > rob.json
```

In Python, `RecordedRiskOfBias.from_summary(summary)` does the same. Papers without a final
judgement are left out and appear as weight without a judgement. A judgement that matches no study
is named in a caution, so a misspelt label is visible. A key that matches two studies is refused.

## Output

| `format` | Content |
| --- | --- |
| `json` (API default) | Everything: judgements, reasons, unrounded effects, observations, cautions, methods and footnotes |
| `markdown` (command default) | The table, footnotes, the sum for each rating, points to check, cautions and methods |
| `html` | The same as one file with header cells and captions for screen readers; no scripts or external resources |
| `csv` | One row per outcome and baseline risk, unrounded, with the comparison, the basis of each number and the notice. Text cells start with an apostrophe, as in the other CSV exports, so a spreadsheet cannot run them as formulas |

Each number has a basis: `computed` by this software from study data in the request, or `supplied`
by you, directly or in a meta-analysis result, with its source. `request_sha256` identifies the validated request, defaults included. Nothing is saved, no
model is called and no network request is made, so keep the request file with the table.

## How it was checked

The [tests](../../tests/test_grade_summary.py) compare the arithmetic with numbers printed in the
Cochrane Handbook:

| Handbook | Input | Printed there and calculated here |
| --- | --- | --- |
| Figure 14.1.a, symptomless deep vein thrombosis | RR 0.10 (0.04 to 0.26), baseline 10 per 1000 | 1 per 1000 (0 to 3) |
| Figure 14.1.a, superficial vein thrombosis | RR 0.45 (0.18 to 1.13), baseline 13 per 1000 | 6 per 1000 (2 to 15) |
| 15.4.4.2 | RR 0.92, baseline 300 per 1000 | 24 fewer per 1000 |
| 15.4.4.3 | OR 0.73, baseline 300 per 1000 | 62 fewer per 1000 |

Two rows of the Handbook's figures cannot be reproduced from the inputs printed beside them. The
high-risk row of Figure 14.1.a shows 2 per 1000 (1 to 8) at 20 per 1000, where the ratio gives 2
(1 to 5). Figure 14.1.b shows 8.9% for a risk ratio of 0.41 at 22.3%, where the product is 9.1%. We
follow the formulas.

## Comparison with other tools

| Tool | What it offers | This feature |
| --- | --- | --- |
| [GRADEpro GDT](https://www.gradepro.org/) | Web platform for evidence tables, certainty ratings, recommendations and work in panels; imports from RevMan | One table from a JSON file, offline. No recommendations and no collaboration |
| [pmatools](https://github.com/ykfrkw/pmatools) (R) | Rates the domains by algorithms after the Core GRADE series, which the reviewer can override; Word, HTML and PDF output | The reviewer rates; observations are only shown. No R needed |

## Errors

Errors have the shape `{"detail": {"code", "message"}}` with status 422, or 413 for a request of more
than 20 MB (`grade_request_too_large`). For
`invalid_grade_request`, `errors` lists the location and the problem. Submitted values are not
repeated, except for the location. The command prints the same messages and exits with status 2.

| Code | Meaning |
| --- | --- |
| `invalid_grade_request` | A domain or reason is missing, a level is not allowed, a number is impossible, or a key is repeated |
| `meta_analysis_mismatch` | The pooled numbers in a result do not follow from its studies |
| `reversed_comparison` | The meta-analysis has the table's comparison as its treatment group, or the intervention as its control group |
| `no_evidence` | No study in a meta-analysis result has any data |
| `conflicting_count` | A supplied number of studies, participants or events differs from the study data, or is too small for the studies that report it |
| `baseline_not_applicable` | A baseline risk was given for a measure other than a risk ratio or odds ratio |
| `baseline_not_derivable` | No study has event counts to take a median from |
| `thresholds_not_applicable` | Decision thresholds were given without an absolute effect |
| `ambiguous_study_label`, `conflicting_risk_of_bias` | A judgement matches several studies by label or document ID, or a study has two different judgements |

Codes of the [meta-analysis guide](META_ANALYSIS_GUIDE.md#errors) can also occur, because the
studies are pooled again.

## Limits

- The software cannot check that a reason is sound or that a judgement fits it.
- It does not calculate the optimal information size, and it does not use the funnel plot, Egger's
  test or leave-one-out results of a meta-analysis.
- It does not compare results between low-risk and high-risk studies, which Core GRADE 4 asks for
  when neither group dominates.
- Hazard ratios are not converted to risks. The Handbook (14.1.5.2) gives the formulas; supply the
  result in the text if you need it.
- The study data in a meta-analysis result are not compared with the collection or request they came
  from. An edit that keeps the pooled numbers consistent is not noticed.
- Studies at critical risk of bias are named, not removed.
- It covers pairwise comparisons of interventions. GRADE for diagnostic tests, prognosis and network
  meta-analysis works differently.
- At most 20 outcomes per request, five baseline risks and four thresholds per outcome.
- There is no browser form, and results are not saved.

## Run the demo again

```bash
PYTHONPATH=src:. python scripts/demo_grade_summary.py --output-dir grade-demo
```

The directory must not exist. The demo writes the request above, its table as HTML, Markdown and
CSV, and the transcript. It also rates the 13 BCG vaccine trials with illustrative judgements to
show how observations differ from a judgement. To rebuild the GIF, rasterize `table.html` with a
browser and run `scripts/create_grade_summary_gif.py`; its docstring has the command.

# Meta-analysis guide

A meta-analysis combines the results of several studies of the same question into one
weighted average. This guide covers the pairwise kind: each study compares two groups, for
example treatment and control. The feature computes each study's effect, pools the effects,
measures how much the studies disagree, and draws a forest plot (one line per study, with
the pooled result as a diamond).

It never decides whether your studies are similar enough to pool. That is a judgement about
populations, interventions, comparators, outcomes and designs, and it stays with you. Every
result repeats this.

![Forest plot of 13 BCG trials, followed by four panels of measured demo output](../assets/meta-analysis.gif)

*Generated from an executed offline run of `scripts/demo_meta_analysis.py`. The first frame is
a browser rendering of the demo's own [SVG](../assets/meta-analysis-forest-plot.svg); the
[transcript](../assets/meta-analysis.txt) is the text alternative.*

- [Two ways to supply numbers](#two-ways-to-supply-numbers)
- [Quick start](#quick-start)
- [Pool extracted values with their quotes](#pool-extracted-values-with-their-quotes)
- [Study data](#study-data)
- [Options](#options)
- [Reading the result](#reading-the-result)
- [Zero events and other special cases](#zero-events-and-other-special-cases)
- [Methods and how they were checked](#methods-and-how-they-were-checked)
- [Comparison with other tools](#comparison-with-other-tools)
- [Errors](#errors)
- [Limits](#limits)

## Two ways to supply numbers

| Route | Numbers come from | Use it when |
| --- | --- | --- |
| `POST /meta-analysis` | The request | You already have a table of results |
| `POST /collections/{collection_id}/meta-analysis` | Final values in the collection's [evidence table](DATA_EXTRACTION_GUIDE.md) | You extracted the numbers here and want each one tied to its quote |

Both accept `?format=json` (default), `svg` or `csv`. Both only compute: nothing is saved, no
model is called and no network request is made, so keep the request file with the output.
`request_sha256` identifies the validated request, defaults included: sending the same request
again gives the same value. It is not the checksum of your file.

## Quick start

Save this as `request.json`. The numbers are the first three trials of the BCG vaccine data
distributed with the R package metadat.

```json
{
  "title": "BCG vaccine, three trials",
  "measure": "risk_ratio",
  "treatment_label": "BCG",
  "control_label": "No BCG",
  "left_label": "Fewer cases with BCG",
  "right_label": "More cases with BCG",
  "studies": [
    {"label": "Aronson 1948", "counts": {"events_treatment": 4, "total_treatment": 123, "events_control": 11, "total_control": 139}},
    {"label": "Ferguson & Simes 1949", "counts": {"events_treatment": 6, "total_treatment": 306, "events_control": 29, "total_control": 303}},
    {"label": "Rosenthal et al 1960", "counts": {"events_treatment": 3, "total_treatment": 231, "events_control": 11, "total_control": 220}}
  ]
}
```

With the API running (see the [quickstart](../../QUICKSTART.md)):

```bash
curl -s -X POST "http://localhost:8000/meta-analysis" \
  -H "Content-Type: application/json" -d @request.json | jq '.pooled, .heterogeneity'
curl -s -X POST "http://localhost:8000/meta-analysis?format=svg" \
  -H "Content-Type: application/json" -d @request.json -o forest.svg
curl -s -X POST "http://localhost:8000/meta-analysis?format=csv" \
  -H "Content-Type: application/json" -d @request.json -o result.csv
```

`format=funnel` draws a funnel plot; see the [sensitivity guide](META_ANALYSIS_SENSITIVITY_GUIDE.md).

The same from Python, without a server (`PYTHONPATH=src` in a checkout):

```python
from pathlib import Path

from storage.meta_analysis import MetaAnalysisRequest, analyze_studies
from storage.meta_render import render_svg

request = MetaAnalysisRequest.model_validate_json(Path("request.json").read_text())
result = analyze_studies(request)
print(result.pooled.estimate, result.pooled.ci_low, result.pooled.ci_high)
Path("forest.svg").write_text(render_svg(result), encoding="utf-8")
```

## Pool extracted values with their quotes

If the numbers were recorded with [data extraction](DATA_EXTRACTION_GUIDE.md), tell the
collection route which form field holds each one. This assumes a form with four integer
fields named `tb_vaccinated`, `n_vaccinated`, `tb_control` and `n_control`:

```bash
curl -s -X POST "http://localhost:8000/collections/$C/meta-analysis" \
  -H "Content-Type: application/json" -d '{
    "collection_revision": 1,
    "measure": "risk_ratio",
    "fields": {
      "events_treatment": "tb_vaccinated",
      "total_treatment": "n_vaccinated",
      "events_control": "tb_control",
      "total_control": "n_control"
    }
  }'
```

- Only papers with a final include decision are considered, exactly as in the evidence table.
- Only final values are used: a current consensus, an agreement between extractors, or a
  single completed record when the form needs only one.
- Each study in the result has an `evidence` object with the document ID, the SHA-256 of the
  text, and for every number its form field, its origin and its verified quotes. A study excluded
  because it has no events or lacks a value has the same object with the numbers that were found.
- An included paper without usable numbers is not dropped silently. It appears under
  `excluded` as `not_extracted`, `missing_value`, or `source_changed` when the stored text
  changed after extraction.
- `form_version` selects an earlier form version. `label_field` names a text field to use as
  the study label instead of the paper title.
- Means and SDs, or an estimate with its limits or standard error, must come from fields that
  state the same unit. The standard error of a ratio is exempt, because it belongs to the logarithm.
- A field whose unit is a percentage is refused for events, totals, risk differences and ratios.
  Other rates, such as events per 1,000, are not recognised, so map only numbers of participants.
- `confidence_level` states the level of the extracted intervals, for example `0.9` for 90%
  intervals. One value applies to all papers, and 0.95 is assumed if you leave it out. If your
  papers report different levels, send the numbers to `POST /meta-analysis`, where each study can
  have its own.

`fields` must be one complete set: events and totals per arm; mean, SD and total per arm;
`estimate` and `standard_error`; or `estimate`, `ci_low` and `ci_high`. Each needs its own form
field, except that the two arm totals may share one, for trials with equal arms.

## Study data

Give each study a `label` and exactly one of these objects.

| Object | Fields | Gives |
| --- | --- | --- |
| `counts` | `events_treatment`, `total_treatment`, `events_control`, `total_control` | `risk_ratio`, `odds_ratio`, `risk_difference` |
| `continuous` | `mean_`, `sd_` and `total_` for `treatment` and `control` | `mean_difference`, `standardized_mean_difference` |
| `effect` | `measure`, `estimate`, and either `standard_error` or `ci_low` with `ci_high` | The named measure, including `hazard_ratio` |

For a supplied ratio, write the ratio and its limits as ratios (0.72, not its logarithm), but give
`standard_error` as the standard error of the **natural logarithm** of the ratio, which is what
statistical software prints. Write a risk difference as a proportion between -1 and 1 (0.05, not 5
percentage points); only its limits may go beyond that range. If the interval is not a 95% one,
set `confidence_level`, for example `0.9`. A standard error derived from an interval assumes the
interval used a normal quantile; for small studies whose interval used a t quantile, it is
slightly too large.

`sd_*` must be standard deviations. Papers often print standard errors instead; mixing them up
makes a study look far too precise. The result flags standardized mean differences above 2,
which is a common symptom.

All studies must give the same effect measure. A supplied odds ratio among risk ratios is
rejected with `mixed_effect_measures`; it is not converted.

## Options

| Field | Values | Default |
| --- | --- | --- |
| `measure` | See the table above | Required |
| `model` | `random`: true effects may differ between studies. `fixed`: all studies estimate one common effect | `random` |
| `tau2_method` | How the variance of true effects between studies (tau²) is estimated: `REML`, `DL` (DerSimonian-Laird) or `PM` (Paule-Mandel) | `REML` |
| `interval_method` | `wald` (normal), or `hksj`: the Hartung-Knapp-Sidik-Jonkman interval, which allows for the uncertainty in tau²; random model only | `wald` |
| `continuity_correction` | 0.001 to 1, used only for tables with a zero cell | `0.5` |
| `title`, `treatment_label`, `control_label` | Text for the plot | Generic names |
| `left_label`, `right_label` | Text under the axis on each side of "no effect" | None |
| `sensitivity` | `true` adds the result without each study and Egger's test; see the [sensitivity guide](META_ANALYSIS_SENSITIVITY_GUIDE.md) | `false` |

`REML` with a Wald interval is also RevMan's default according to the
[Cochrane Handbook, chapter 10](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-10).
The Handbook says RevMan prompts users towards HKSJ when tau² is above zero and there are more
than two studies. Decide on the method before you see the results.

Which direction is good depends on the outcome, so the plot does not write "favours
treatment" by itself. Use `left_label` and `right_label`.

## Reading the result

| Field | Meaning |
| --- | --- |
| `studies[]` | Input numbers, effect with 95% interval, weight in percent, notes and evidence |
| `excluded[]` | Studies left out, with a code and a reason |
| `pooled` | Pooled effect, 95% interval, test statistic and p-value; `null` with a `pooling_note` if fewer than two studies have an effect |
| `heterogeneity` | Q, its degrees of freedom and p-value, I² (the share of the observed variation beyond what chance would explain), tau² and tau |
| `prediction_interval` | The range expected to hold the true effect of a similar new study; random model with at least three studies |
| `methods` | Every method used, in words |
| `cautions` | What to check before relying on the number |
| `sensitivity` | Only on request: [leave-one-out results and Egger's test](META_ANALYSIS_SENSITIVITY_GUIDE.md) |

For ratios, `estimate` and the interval limits are ratios, while `analysis_effect` and
`standard_error` are on the natural-log scale used for the arithmetic.

In the BCG demo the pooled risk ratio is 0.49 with a 95% interval of 0.34 to 0.70, but the
prediction interval runs from 0.14 to 1.76 and I² is 92%. The average effect is clear; the
effect in the next setting is not. Reporting only the diamond would hide that.

In the forest plot, the area of each square is proportional to the study's weight (a short tick
marks a square too small to see), ratios use a logarithmic axis, an arrowhead marks an interval that continues beyond the axis, and an asterisk
marks a study that needed a continuity correction. Notes about single studies appear under the
plot. Effects are printed with two decimals (three for risk differences), or more where two would
hide the width of an interval or the side of "no effect" it ends on. The SVG has no scripts or
external fonts, and its description contains all the numbers and notes for screen readers.

The CSV has one row per study, exclusion, pooled result and prediction interval. The cautions are
in the `note` of the `pooled` row, or of the `not_pooled` row when nothing was pooled. Text cells
start with an apostrophe, as in the other CSV exports, so a spreadsheet cannot run a label as a
formula. It does not include quotes; use the JSON for those.

## Zero events and other special cases

| Situation | What happens |
| --- | --- |
| One cell of the 2x2 table is zero (RR, OR) | `continuity_correction` is added to all four cells of that table only. The study is marked, and a caution notes that inverse-variance pooling is unreliable for rare events |
| No events in either arm (RR, OR) | Excluded as `no_events_in_either_arm`: the ratio is undefined and says nothing about direction or size |
| Everyone had the event in both arms (RR, OR) | Excluded as `all_events_in_both_arms`, treated as uninformative like metafor's [`drop00`](https://wviechtb.github.io/metafor/reference/escalc.html) option does |
| Risk difference with no variance, for example 0/50 versus 0/48 | Kept. The difference is the observed one; only its standard error uses the correction |
| One study left | Its own result is shown; nothing is pooled |
| No study left | All studies are listed under `excluded`; nothing is pooled |
| Events above the total, negative or zero SD, SE of zero, risk difference beyond -1 or 1, NaN, infinity | The whole request is rejected; nothing is computed |

## Methods and how they were checked

Study effects: log risk ratio and log odds ratio with their usual large-sample variances; risk
difference with the binomial variance; mean difference without assuming equal variances;
standardized mean difference as Hedges' g with the exact gamma-function correction. Weights are
`1 / (variance + tau²)`. Q uses fixed-effect weights and `I² = 1 - df / Q`, never below 0. The
prediction interval is `M ± t(k - 1) · sqrt(tau² + SE²)`, the formula in Handbook section
10.10.4.3.

The normal, t and chi-square distributions are implemented in
[`meta_statistics.py`](../../src/storage/meta_statistics.py) without NumPy or SciPy. The
[tests](../../tests/test_meta_statistics.py) compare the code with values copied from these
pages, to the last digit printed there (within two units of the sixth digit for statsmodels, whose
printed inputs are already rounded):

| Source | What is compared |
| --- | --- |
| [metadat `dat.bcg`](https://wviechtb.github.io/metadat/reference/dat.bcg.html) and [metafor `rma.uni`](https://wviechtb.github.io/metafor/reference/rma.uni.html) | 13 log risk ratios and variances; REML and fixed-effect pooling, Q, I² |
| [metadat `dat.nielweise2007`](https://wviechtb.github.io/metadat/reference/dat.nielweise2007.html) | Odds ratios with zero cells and one double-zero study dropped |
| [metadat `dat.normand1999`](https://wviechtb.github.io/metadat/reference/dat.normand1999.html) | Mean differences and Hedges' g, REML |
| [metafor: Normand (1999)](https://www.metafor-project.org/doku.php/analyses:normand1999) | Risk differences |
| [metafor: DerSimonian and Kacker (2007)](https://www.metafor-project.org/doku.php/analyses:dersimonian2007) | tau by DL, PM and REML |
| [metafor: Raudenbush (2009)](https://www.metafor-project.org/doku.php/analyses:raudenbush2009) | DL with Wald and HKSJ intervals, I² |
| [statsmodels `combine_effects`](https://www.statsmodels.org/stable/examples/notebooks/generated/metaanalysis1.html) | DL, PM, HKSJ and weights to six digits |
| NIST/SEMATECH critical values for [t](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm) and [chi-square](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3674.htm) | Distribution functions |

Two of these examples in full. "BCG" is the 13-trial data set of the demo, as log risk ratios
([REML output](https://wviechtb.github.io/metadat/reference/dat.bcg.html),
[fixed-effect output](https://wviechtb.github.io/metafor/reference/rma.uni.html)). "Teachers" is
the example in Raudenbush (2009), 19 studies of how teachers' expectations affect pupils' test
scores, as standardized mean differences
([output](https://www.metafor-project.org/doku.php/analyses:raudenbush2009)). Every number is
copied from metafor's printed output, and this feature gives the same digits, except for I² in the
last two columns:

| Data | Model | tau² | Q | Pooled effect [95% CI] | I², metafor | I², here |
| --- | --- | --- | --- | --- | --- | --- |
| BCG | fixed | none | 152.2330 | -0.4303 [-0.5097, -0.3509] | 92.12% | 92.12% |
| BCG | random, REML | 0.3132 | 152.2330 | -0.7145 [-1.0669, -0.3622] | 92.22% | 92.12% |
| Teachers | fixed | none | 35.830 | 0.060 [-0.011, 0.132] | 49.76% | 49.76% |
| Teachers | random, REML | 0.019 | 35.830 | 0.084 [-0.018, 0.185] | 41.86% | 49.76% |
| Teachers | random, DL | 0.026 | 35.830 | 0.089 [-0.020, 0.199] | 49.76% | 49.76% |

The two I² columns differ for REML because metafor computes I² from tau² while this feature uses
the more common `(Q - df) / Q`. The two definitions agree for the other models.

Published examples have ordinary numbers, so extreme ones were checked separately: when one study
is far more precise than the rest, or all estimates are large and nearly equal, a textbook formula
such as `sum(w) - sum(w²) / sum(w)` loses the small studies to rounding. The code adds instead of
subtracting there, and tests compare it with cases solved by hand or in 80-digit arithmetic. REML
looks for the best tau² over the whole plausible range before refining it, so one very imprecise
study cannot stop the search early.

Three differences from other software are deliberate or worth knowing:

- metafor's default prediction interval uses a normal quantile (0.1546 to 1.5490 for BCG); this
  feature uses t with k - 1 degrees of freedom, so its interval is wider (0.14 to 1.76).
- metafor computes I² from tau², so its REML output differs from the Q-based formula used here, as
  the table shows.
- RevMan uses a slightly different variance for the standardized mean difference.

## Comparison with other tools

| Tool | What it offers | This feature |
| --- | --- | --- |
| [metafor](https://wviechtb.github.io/metafor/reference/rma.uni.html) (R) | Many effect measures and tau² estimators, meta-regression, multilevel models, several asymmetry tests | The common two-group measures, three estimators, leave-one-out and Egger's test, checked against its output; no R needed |
| RevMan, as described in the [Cochrane Handbook](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-10) | Inverse-variance, Mantel-Haenszel and Peto methods inside the Cochrane review workflow | Inverse-variance only; numbers can be traced to quotes in the stored text |
| [statsmodels](https://www.statsmodels.org/stable/examples/notebooks/generated/metaanalysis1.html) `combine_effects` | Fixed and random effects and a Matplotlib forest plot; the API is labelled experimental | Same results without NumPy or SciPy, plus exclusions and stated methods |
| [PythonMeta](https://pypi.org/project/PythonMeta/) | OR, RR, RD, MD and SMD, subgroups, forest and funnel plots | No subgroups; adds REML, HKSJ, prediction intervals and an API |
| [robvis](https://github.com/mcguinlu/robvis) (R) | Risk-of-bias plots, which are often shown beside a forest plot | Use the separate [risk-of-bias export](RISK_OF_BIAS_GUIDE.md) |

## Errors

Errors have the shape `{"detail": {"code", "message"}}`. For `invalid_meta_analysis_request`,
`errors` lists the location and the problem, for example `["body", "studies", "0", "counts"]`.
Submitted values are not repeated.

| Status | Code | Meaning |
| --- | --- | --- |
| 422 | `invalid_meta_analysis_request` | A field is missing, unknown, impossible or not finite |
| 422 | `mixed_effect_measures` | A study gives a different effect measure |
| 422 | `invalid_study_data` | An extraction field has the wrong type or unit, or a paper's extracted numbers are impossible (the message names the paper), or an interval is narrower than a trillionth of its estimate, which floating-point numbers cannot represent |
| 422 | `hksj_interval_undefined` | The estimates are equal, or differ by less than about a millionth of their standard errors, so this interval has practically no width |
| 422 | `funnel_plot_unavailable` | `format=funnel` was requested, but nothing was pooled |
| 413 | `too_many_studies` | More than 200 included papers |
| 404, 409, 503 | Collection and extraction codes | As in the [data extraction guide](DATA_EXTRACTION_GUIDE.md), for example a revision conflict or blind screening |

## Limits

- Inverse-variance pooling only. For rare events the Handbook (10.4.4) recommends other methods
  such as Peto or Mantel-Haenszel; use metafor or RevMan for those.
- No meta-regression, subgroups or network meta-analysis. Leave-one-out, the funnel plot and
  Egger's test have [their own limits](META_ANALYSIS_SENSITIVITY_GUIDE.md#limits).
- No cluster-randomised, crossover or multi-arm corrections. A control group that appears in
  two rows is counted twice; the only check is a caution for repeated labels.
- No conversion between measures, and no recovery of SDs from medians, ranges or p-values.
- Intervals are 95% only. At most 200 studies per request.
- Risk-of-bias judgements do not change the weights or exclude studies.
- There is no browser page yet; use the API or Python. Results are not saved.

## Run the demo again

```bash
PYTHONPATH=src:. python scripts/demo_meta_analysis.py --output-dir meta-analysis-demo
```

The directory must not exist. The demo loads the 13 BCG trials into a temporary database,
extracts their counts with quotes, pools them through the API, and writes the JSON, CSV, SVG,
the equivalent `request.json` and the transcript. To rebuild the GIF, rasterize
`forest-plot.svg` with a browser and run `scripts/create_meta_analysis_gif.py`; its docstring
has the command.

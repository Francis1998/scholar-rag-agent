# Meta-analysis sensitivity guide

A pooled result can depend on a single study, or on small studies that differ systematically
from the large ones. This guide covers three checks for a [meta-analysis](META_ANALYSIS_GUIDE.md):

- **Leave-one-out**: the analysis is repeated without each study in turn. It shows which studies
  the conclusion depends on.
- **Funnel plot**: a picture of each study's effect against its standard error (its statistical
  uncertainty). Without missing studies or other disturbances, the points form a symmetric funnel
  around the pooled effect.
- **Egger's test**: a regression that measures how asymmetric the funnel is.

All three are optional. A request that does not ask for them gets the same bytes as before.

![Funnel plot of 16 magnesium trials with one trial marked, then measured demo output](../assets/meta-sensitivity.gif)

The first frame is the demo's own [SVG funnel plot](../assets/meta-sensitivity-funnel-plot.svg) in a
browser. The other frames show its [recorded transcript](../assets/meta-sensitivity.txt). The data
are 16 published trials of intravenous magnesium after a heart attack
([`dat.egger2001`](https://wviechtb.github.io/metadat/reference/dat.egger2001.html)). With fixed
effects the pooled odds ratio is 1.01 and its 95% interval, 0.96 to 1.08, includes 1. Without the
largest trial, ISIS-4, it is 0.57, and the interval, 0.46 to 0.72, lies entirely below 1. That trial
is the red diamond at the top.

## Ask for it

Add `"sensitivity": true` to any meta-analysis request. Save this as `request.json`:

```json
{
  "title": "Magnesium after a heart attack: 5 of 16 trials",
  "measure": "odds_ratio",
  "model": "fixed",
  "treatment_label": "Magnesium",
  "control_label": "Control",
  "sensitivity": true,
  "studies": [
    {"label": "Rasmussen 1986", "counts": {"events_treatment": 9, "total_treatment": 135, "events_control": 23, "total_control": 135}},
    {"label": "Feldstedt 1988", "counts": {"events_treatment": 10, "total_treatment": 150, "events_control": 8, "total_control": 148}},
    {"label": "Shechter 1991", "counts": {"events_treatment": 2, "total_treatment": 89, "events_control": 12, "total_control": 80}},
    {"label": "LIMIT-2 1992", "counts": {"events_treatment": 90, "total_treatment": 1159, "events_control": 118, "total_control": 1157}},
    {"label": "ISIS-4 1995", "counts": {"events_treatment": 2216, "total_treatment": 29011, "events_control": 2103, "total_control": 29039}}
  ]
}
```

With the API running (see the [quickstart](../../QUICKSTART.md)):

```bash
curl -s -X POST "http://localhost:8000/meta-analysis" \
  -H "Content-Type: application/json" -d @request.json | jq '.sensitivity'
curl -s -X POST "http://localhost:8000/meta-analysis?format=funnel" \
  -H "Content-Type: application/json" -d @request.json -o funnel.svg
```

The same from Python, without a server (`PYTHONPATH=src` in a checkout):

```python
from pathlib import Path

from storage.meta_analysis import MetaAnalysisRequest, analyze_studies
from storage.meta_render import render_funnel_svg

request = MetaAnalysisRequest.model_validate_json(Path("request.json").read_text())
result = analyze_studies(request)
for row in result.sensitivity.leave_one_out:
    print(row.label, row.pooled.estimate, row.changes_interval_conclusion, row.changes_direction)
Path("funnel.svg").write_text(render_funnel_svg(result), encoding="utf-8")
```

`POST /collections/{collection_id}/meta-analysis` takes the same field and the same format, so
extracted values keep their quotes, and each leave-one-out row has the `document_id` of the paper
that was left out.

`format=funnel` also works without `sensitivity`. You then get the plot without Egger's test and
without marked studies.

## Reading the result

The answer has one new object, `sensitivity`. All other fields keep their values, except
`request_sha256`, because it is a digest of a different request.

| Field | Meaning |
| --- | --- |
| `leave_one_out[]` | One row per study that was left out, in the order of `studies` |
| `.study_index`, `.label`, `.document_id` | Which study was left out; `study_index` counts from 0 and tells repeated labels apart |
| `.pooled`, `.heterogeneity` | The result without it: effect, 95% interval, test and p-value; Q, I² and tau². Same shape as in the main result |
| `.changes_interval_conclusion` | `true` if the 95% interval includes no effect in one of the two analyses and not in the other |
| `.changes_direction` | `true` if the estimate moves to the other side of no effect |
| `.note` | Why this row has no numbers, when it has none |
| `egger_test` | `studies`, `intercept`, `standard_error`, `statistic` (t), `df` and `p_value`; on the log scale for ratios |
| `leave_one_out_note`, `egger_note` | Why that part is `null` |
| `methods`, `cautions` | What was calculated, and what to check before relying on it |

A negative intercept means that less precise studies tend to lie further to the left than precise
ones, a positive one further to the right. An intercept near 0 means only that no linear relation
between effect and standard error was seen. The funnel can still be asymmetric in another way, so
look at the plot too.

The two flags describe the interval and the estimate, nothing more. An interval that includes no
effect does not show that there is none, and one that excludes it says nothing about importance. A
difference from no effect that floating-point rounding alone can produce counts as none, so an
interval that ends exactly at 1 includes it.

**Leave-one-out is not a rule for excluding studies.** Dropping the study that disagrees is how a
result becomes biased. If one study decides the conclusion, say so, and look for the reason in its
design, population or risk of bias. In the example, ISIS-4 has more patients than the other 15
trials together, so it is not the study to drop.

**Asymmetry is not proof of publication bias.** The Cochrane Handbook
([13.3.4](https://training.cochrane.org/handbook/current/chapter-13)) lists several causes:
selective reporting, weaker methods in small studies, real differences between small and large
studies, artefacts of the effect measure, and chance. The software reports the test and these
causes. It never names one, and it applies no significance threshold.

### In the funnel plot

- The vertical axis is the standard error, with 0 at the top. Precise studies are at the top.
- The red line is the pooled effect of the requested model. The dashed lines are 1.96 standard
  errors away from it. If all studies estimated one effect and none were missing, about 95% of
  them would lie between the lines. They do not include tau², so with real differences between
  studies more points lie outside.
- Ratios use a logarithmic axis, so 0.5 and 2 are equally far from 1.
- With `sensitivity`, a red diamond marks a study whose removal "changes the conclusion": one of
  the two flags is `true` for it.
- The grey line is "no effect". It is left out, and the key says so, when showing it would shrink
  the funnel to less than half of the axis.
- The SVG has no scripts or external fonts, and its description contains every study with its
  place in the list, effect and standard error for screen readers. Where two studies have the same
  label, the notes add the place, for example "Smith 1986 (study 3)".

The same lines about leave-one-out and Egger's test appear under the forest plot (`format=svg`)
when `sensitivity` is on. The CSV gets one `leave_one_out` row per study and one `egger_test` row.
The intercept is in the `note` of that row, because it is not an effect estimate.

## When Egger's test should not be used

These rules come from the Cochrane Handbook,
[section 13.3.4.4](https://training.cochrane.org/handbook/current/chapter-13) in version 6.5. The
result repeats the ones that apply.

| Situation | What happens here |
| --- | --- |
| Fewer than 3 studies | Refused: the regression has no degrees of freedom left |
| Fewer than 10 studies | Calculated, with a caution: the power is too low to tell chance from real asymmetry |
| All standard errors equal | Refused: there is no slope to estimate |
| Similar standard errors | Calculated; a caution gives the ratio of the largest to the smallest |
| Odds ratios | Calculated, with a caution: the standard error depends on the odds ratio itself, most strongly for large effects, so the test can report an artefact. The Handbook names the Harbord and Peters tests instead; use metafor or Stata for them |
| Standardized mean differences | Calculated, with a caution for the same reason |
| Risk ratios and risk differences | Calculated, with a caution that part of the asymmetry can be an artefact |

## Special cases

| Situation | What happens |
| --- | --- |
| Two studies | `leave_one_out` is `null` with a reason: one study would be left, and one study is never presented as pooled |
| No study, or one study, with an effect | Both parts are `null` with a reason; `format=funnel` answers 422 `funnel_plot_unavailable` |
| A study excluded from the main result | It has no row, because leaving it out changes nothing |
| The remaining estimates are equal and `interval_method` is `hksj` | That row has a `note` and no numbers; the others are complete |
| Estimates exactly on a line, apart from floating-point rounding | Egger's test is refused, because its standard error would be 0 |
| Zero or infinite standard errors | Rejected with the whole request, as in the main analysis |

Leave-one-out repeats the full calculation for every study. On an Apple laptop that was busy with
other work, 200 ordinary studies (the most a request accepts) took about 1.5 seconds with REML, 0.4
with PM and 0.02 with a fixed effect; 50 studies took 0.1 seconds with REML. REML needs far more
steps when the standard errors differ enormously or one is tiny beside the differences between the
estimates. All re-fits of a request share a limit of 20 million steps, about 5 seconds. Beyond it,
leave-one-out is skipped with a reason and Egger's test is still given. `tau2_method` `DL` or `PM`
has no such limit.

## Methods and how they were checked

**Leave-one-out** calls the same code as the main result with one study removed: the same model,
tau² estimator and interval method. Continuity corrections are per study, so they do not change.

**Egger's test** is a linear regression of the estimates on their standard errors with weights
`1 / SE²` and a residual variance estimated from the data. This is what metafor calculates for
[`regtest(model="lm", predictor="sei")`](https://wviechtb.github.io/metafor/reference/regtest.html).
Its coefficient is the *intercept* of Egger's original regression, `estimate / SE` on `1 / SE`,
hence the name of the field. The p-value uses Student's t with k - 2 degrees of freedom.

The [tests](../../tests/test_meta_sensitivity.py) compare the code with numbers copied from
metafor's documentation:

| Source | What is compared |
| --- | --- |
| [metafor `leave1out`](https://wviechtb.github.io/metafor/reference/leave1out.html), 13 BCG trials | All 13 rows to the last printed digit: estimate, SE, z, p, both limits, Q and tau² |
| [metafor `regtest`](https://wviechtb.github.io/metafor/reference/regtest.html), 15 magnesium trials | t = -3.1783, df = 13, p = 0.0073; also REML pooling without ISIS-4 |
| [metafor vignette](https://cran.r-project.org/web/packages/metafor/vignettes/metafor.pdf), page 30, 13 BCG trials | t = -1.4013, df = 11, p = 0.1887 |

metafor's page does not print the intercept and its standard error. The tests check those against
Egger's original form in 60-digit arithmetic, including one study that is a billion times more
precise than the rest.

I² can differ from metafor's, as explained in the
[meta-analysis guide](META_ANALYSIS_GUIDE.md#methods-and-how-they-were-checked): metafor derives it
from tau², this feature from Q.

## Comparison with other tools

| Tool | What it offers | This feature |
| --- | --- | --- |
| [metafor](https://wviechtb.github.io/metafor/) (R) | `leave1out`, also by cluster; `funnel` with contour shading; `regtest` with several models and predictors; rank test, trim and fill, selection models | One study at a time, a plain funnel plot and the classical Egger test, checked against its output |
| [Stata `meta`](https://www.stata.com/features/overview/meta-analysis/) | `meta summarize, leaveoneout`; `meta funnelplot` with contours; [`meta bias`](https://www.stata.com/manuals/metametabias.pdf) with the Egger, Harbord, Peters and Begg tests | The same basics without a licence; no Harbord or Peters test |
| RevMan | The [Handbook](https://training.cochrane.org/handbook/current/chapter-13) states that none of the recommended asymmetry tests is implemented in RevMan | Egger's test with the Handbook's restrictions in the result |

## Limits

- No contour-enhanced funnel plot, trim and fill, selection model, or Harbord, Peters or Begg test.
  An "adjusted" effect is not reported, because these methods can mislead when studies disagree.
- Leave-one-out removes one study at a time. Two similar studies can hide each other's influence.
  It does not group several reports of one trial.
- The two flags compare the 95% interval with "no effect". They do not know which difference
  matters to patients.
- The funnel plot does not label its points. Labels are in the tooltips and in the description.
- One study with a very large standard error squeezes all others into the top of the plot.
- There is no browser page and no command; use the API or Python, as for the meta-analysis.

## Run the demo again

```bash
PYTHONPATH=src:. python scripts/demo_meta_sensitivity.py --output-dir meta-sensitivity-demo
```

The directory must not exist. The demo sends both data sets to the API without network access and
writes the JSON, CSV, funnel plot, `request.json` and transcript. To rebuild the GIF, rasterize
`funnel-plot.svg` with a browser and run `scripts/create_meta_analysis_gif.py`; its docstring has
the command.

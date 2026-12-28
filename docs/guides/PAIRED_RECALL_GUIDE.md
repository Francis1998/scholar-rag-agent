# Catch per-query recall regressions

Before switching from BM25 to hybrid, check whether **any labeled case loses
recall**. A new hit on one case can hide a miss on another in the mean. The
paired gate compares two retrievers in **one** `BenchmarkReport`, with the
same corpus, labels and cutoff. To check a code change instead, [compare with
an earlier run](#compare-with-an-earlier-run). Neither gate calls a model.

![At k=1 both means are 0.70, but hybrid loses images and gains checks. At k=2 neither case loses recall.](../assets/paired-recall.gif)

## Try the gate

From the checkout root with Python 3.11+ and `uv`:

```bash
uv sync --locked --extra dev --python 3.12
uv run scholar-rag-eval --demo --k 1 --guard-recall bm25 hybrid
```

Expect **exit 1** on this four-case tutorial. BM25 finds the relevant `images`
chunk first; hybrid returns `review` instead. The JSON on stdout includes:

```json
{
  "baseline": "bm25",
  "candidate": "hybrid",
  "lost_case_ids": ["images"],
  "gained_case_ids": [],
  "passed": false
}
```

This is the `recall_gate` field, not the whole report. To try a passing run,
use `--k 2` instead. To evaluate a switch **from** hybrid **to** BM25, use
`--guard-recall hybrid bm25`. Direction comes from the two arguments, not
from the order of the scores in the report.

## Reproduce the equal-means example

The animation is a Pillow rendering of **measured synthetic results**, not a
screen recording. The script adds a fifth case, `checks`, to the tutorial in
memory. It prints a text walkthrough and writes the input, two JSON reports
and `paired-recall.gif` to a **new** directory. It refuses an existing one.

```bash
demo="$(mktemp -d)/paired"
uv run python -m scripts.demo_paired_recall --output-dir "$demo"
uv run scholar-rag-eval --dataset "$demo/dataset.json" --k 1 \
  --min-recall 0.7 --guard-recall bm25 hybrid
```

| Report | BM25 mean | Hybrid mean | Lost | Gained | Overall |
| --- | ---: | ---: | --- | --- | --- |
| `k1.json` | 0.70 | 0.70 | `images` | `checks` | Fail |
| `k2.json` | 0.90 | 0.90 | None | None | Pass |

At the first cutoff both means meet the inclusive threshold, but `images`
drops from 1 to 0. The gain on `checks` cannot cancel it. The second run
illustrates a different retrieval budget, not a repair. Choose the cutoff
that matches your application before evaluating held-out cases.

## Gate your own dataset in CI

Use the [labeled JSON format and complete example](RETRIEVAL_BENCHMARK_GUIDE.md#bring-your-own-labeled-passages).
Give each case an opaque, unique ID and list all relevant chunk IDs. For
example, to require both retrievers to average at least 0.8 recall and
prevent any case from getting worse:

```bash
uv run scholar-rag-eval --dataset my-retrieval.json --retriever both --k 5 \
  --min-recall 0.8 --guard-recall bm25 hybrid --output paired-report.json
```

| Exit | Action |
| --- | --- |
| 0 | All requested gates passed. Without a mean threshold, two equally poor retrievers can pass. |
| 1 | Keep the report. Inspect `recall_gate.lost_case_ids` and each retriever's `passed` flag. |
| 2 | Correct the input or output path. Select both retrievers (the default), name each once and use a new output file in an existing directory. |

On exit 0 or 1, stdout and `--output` contain the same JSON. Diagnostics go
to stderr. Let CI propagate the exit code and collect the report even on
failure. A retriever's own `passed` covers only mean thresholds; top-level
`passed` requires those **and** the paired gate. Omit `--guard-recall` to
keep the original output and behavior.

Match each lost ID to `retrievers[].cases[].case_id` and compare
`retrieved_chunk_ids` with the labels. Recall is the fraction of relevant
chunks returned in the first `k` results. A drop from two of two chunks to
one of two fails even though both rankings register a hit. Comparisons use
unrounded scores. Ties appear in neither list; changes follow baseline case
order. This does not detect a rank change or a swapped relevant chunk if
the fraction stays equal.

## Compare with an earlier run

The paired gate has a blind spot. Hybrid contains BM25, so a bug in the BM25
code can hurt **both** retrievers on the same case. Neither loses to the other
and the gate passes. `--baseline-report` closes that gap: it compares each
retriever with **its own** scores in a report you saved earlier.

![A simulated BM25 bug lowers both means from 0.90 to 0.70 and passes the paired gate. The baseline comparison exits 1 and names the lost case. A re-chunked dataset exits 2.](../assets/recall-baseline.gif)

Save a report before you change retrieval code, then compare after:

```bash
uv run scholar-rag-eval --demo --k 2 --output baseline.json
# ...change the retrieval code...
uv run scholar-rag-eval --demo --k 2 --baseline-report baseline.json
```

Without a code change the second command exits 0. The report gains one field:

```json
"baseline_gate": {
  "retrievers": [
    {"name": "bm25", "lost_case_ids": [], "gained_case_ids": [], "passed": true},
    {"name": "hybrid", "lost_case_ids": [], "gained_case_ids": [], "passed": true}
  ],
  "passed": true
}
```

A case is lost when its unrounded recall is lower than in the baseline, even
if other cases gained. Each retriever with a loss also gets one line on stderr,
with case IDs and never query text.

To see a real failure without editing code, run the demo. It simulates a BM25
tokenizer bug in memory, calls the actual command four times and writes the
datasets, reports and animation to a **new** directory:

```bash
uv run python -m scripts.demo_recall_baseline --output-dir "$(mktemp -d)/baseline"
```

### When the command refuses to compare

Exit 2 means "not comparable". It is not a regression, and no report is
written. Comparability is checked before retrieval starts.

| Message mentions | Cause and fix |
| --- | --- |
| `dataset fingerprint differs` | Passages, chunking, queries, labels, their order or the dataset name changed. Save a new baseline. |
| `k differs` | Use the `--k` of the baseline. |
| `retrievers differ` | Select the same `--retriever` in both runs. A baseline with both retrievers does not silently accept a run with one. |
| `case IDs` or `scores are invalid` | The baseline is incomplete or was edited. Save it again. |
| `cannot use the baseline report` | The file is missing, over 64 MiB, not a version-one report, or has duplicate JSON keys or scores that are not finite numbers from 0 to 1. |

**Changing how you chunk documents changes the fingerprint**, because the
passages are part of the dataset. The labels point at chunk IDs, so recall
before and after re-chunking counts different things. Such runs are not
comparable case by case. Label the new chunks and start a new baseline.

The recorded `configuration` text and the baseline's own thresholds or verdict
are not compared: a changed configuration is often what you want to test. A
baseline that failed its own gates is still accepted, so check what you save.

### Combine the gates

`passed` and the exit code require **every** gate you request:

| Option | Question it answers |
| --- | --- |
| `--min-recall`, `--min-hit-rate` | Is each retriever good enough on average? |
| `--guard-recall bm25 hybrid` | Does switching retriever lose a case, within this run? |
| `--baseline-report previous.json` | Did either retriever lose a case since that run? |

### CI recipe: a reviewed baseline file

Commit the dataset and the baseline report together. A pull request that
accepts a loss on purpose must replace the baseline file, so reviewers see it.

```yaml
name: Retrieval recall
on: pull_request
permissions:
  contents: read
jobs:
  recall:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e .
      - name: Compare recall with the committed baseline
        run: |
          scholar-rag-eval --dataset eval/my-retrieval.json --k 5 \
            --min-recall 0.8 --guard-recall bm25 hybrid \
            --baseline-report eval/recall-baseline.json --output recall-report.json
      - uses: actions/upload-artifact@v4
        if: ${{ !cancelled() }}
        with:
          name: recall-report
          path: recall-report.json
          if-no-files-found: ignore
```

To accept new scores, delete `eval/recall-baseline.json`, run the same command
without `--baseline-report` and with `--output eval/recall-baseline.json`, and
commit the result. Do not refresh the baseline automatically after each merge:
that would accept every loss that slipped through.

If the dataset changes often, score the base commit in the same job instead.
Both runs then read the same dataset file and there is no baseline to maintain:

```bash
git worktree add --detach ../base "$BASE_SHA"
uv run --project ../base scholar-rag-eval --dataset eval/my-retrieval.json --k 5 \
  --output ../baseline.json
uv run scholar-rag-eval --dataset eval/my-retrieval.json --k 5 \
  --baseline-report ../baseline.json
```

In GitHub Actions, set `BASE_SHA` to `${{ github.event.pull_request.base.sha }}`
and check out with `fetch-depth: 0`.

### How other tools compare runs

| Tool | What it offers | Difference here |
| --- | --- | --- |
| [trec_eval](https://github.com/usnistgov/trec_eval) | `-q` prints scores for individual queries as well as averages | One run per call; you join and compare two outputs yourself |
| [ranx `compare`](https://amenra.github.io/ranx/compare/) | Several runs on the same labels, with significance tests | Tests differences in the mean. Its optional `make_comparable` fills in missing queries; this command refuses |
| [BEIR](https://github.com/beir-cellar/beir) | Averages at several cutoffs, and saved run files | No comparison with an earlier run in its evaluator |
| [Ragas experiments](https://docs.ragas.io/en/stable/concepts/experimentation/) | One result file per experiment, for generated answers too | You compare the result files |

This command has no significance test. It answers "did any labeled case get
worse?", not "is the new version better on average?". On a large, noisy dataset
a harmless change can flip a few cases; use ranx for the second question.

## Python: run a gate or inspect an existing report

```python
import asyncio
from evaluation.benchmark import BenchmarkOptions, load_demo_dataset, run_benchmark

options = BenchmarkOptions(k=1, guard_recall=("bm25", "hybrid"))
report = asyncio.run(run_benchmark(load_demo_dataset(), options))
print(report.passed, report.recall_gate)  # False, with "images" lost
reverse = report.compare_recall("hybrid", "bm25")
print(reverse.gained_case_ids)  # ['images']
```

`compare_recall` also works on a two-retriever report created without a gate.
It returns a separate result without changing the original verdict or running
retrieval again. It pairs by exact ID, not query text or row position, and
raises `ValueError` for absent or repeated selections, duplicate or mismatched
case IDs, or incomplete scores.

To compare with a saved report, load it and pass it as the third argument:

```python
from pathlib import Path
from evaluation.benchmark import load_report

options = BenchmarkOptions(k=2)
earlier = load_report(Path("baseline.json"))
report = asyncio.run(run_benchmark(load_demo_dataset(), options, earlier))
print(report.passed, report.baseline_gate)
```

Reports you already have can be compared with `report.compare_baseline(earlier)`.
Both raise `BaselineError`, a `ValueError`, when the runs are not comparable.

After installation this runs locally without a server, provider keys or
learned embeddings. Reports omit query and passage text, but **the source
dataset contains both**. Reports expose IDs, dataset name and fingerprint;
keep sensitive labels out of IDs and CI logs. A passing gate measures only
relative retrieval recall, not answer correctness or scientific validity.

Related reading: [LlamaIndex's ensemble retrieval example](https://developers.llamaindex.ai/python/framework/integrations/retrievers/ensemble_retrieval/)
compares retrieval strategies. This gate uses Scholar's existing local
retrievers and explicit relevance labels, not a new ensemble or dependency.

# Catch per-query recall regressions

Before switching from BM25 to hybrid, check whether **any labeled case loses
recall**. A new hit on one case can hide a miss on another in the mean. The
paired gate compares two retrievers in **one** `BenchmarkReport`, with the
same corpus, labels and cutoff. It never compares two runs or calls a model.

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

After installation this runs locally without a server, provider keys or
learned embeddings. Reports omit query and passage text, but **the source
dataset contains both**. Reports expose IDs, dataset name and fingerprint;
keep sensitive labels out of IDs and CI logs. A passing gate measures only
relative retrieval recall, not answer correctness or scientific validity.

Related reading: [LlamaIndex's ensemble retrieval example](https://developers.llamaindex.ai/python/framework/integrations/retrievers/ensemble_retrieval/)
compares retrieval strategies. This gate uses Scholar's existing local
retrievers and explicit relevance labels, not a new ensemble or dependency.

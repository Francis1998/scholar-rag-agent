"""Run the real command before and after a simulated BM25 bug, then render the output."""

import argparse
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evaluation.benchmark import BenchmarkCase, load_demo_dataset
from scripts.create_evidence_gif import render_panels
from scripts.evaluate_retrieval import main


def split_without_stripping(text: str) -> list[str]:
    """Simulate a BM25 tokenizer bug: "embeddings." no longer matches "embeddings"."""
    return text.lower().split()


def run_command(*arguments: str) -> tuple[int, str, str]:
    """Return the exit code, stdout and stderr of one in-process scholar-rag-eval run."""
    stdout, stderr = io.StringIO(), io.StringIO()
    code = 0
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            main(list(arguments))
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, stdout.getvalue(), stderr.getvalue()


def means(output: str) -> str:
    """Format the measured mean recall of each retriever in a report."""
    return "     ".join(
        f"{score['name']}: {score['mean_recall_at_k']:.2f}"
        for score in json.loads(output)["retrievers"]
    )


def run_demo(output_dir: Path) -> None:
    """Write both datasets, both reports and a four-panel illustration to a new directory."""
    dataset = load_demo_dataset()
    dataset.name = "Synthetic recall baseline tutorial"
    dataset.cases.append(
        BenchmarkCase(
            case_id="embeddings", query="embeddings frequencies", relevant_chunk_ids=["sparse"]
        )
    )
    output_dir.mkdir(parents=True)
    paths = {
        name: str(output_dir / f"{name}.json")
        for name in ("dataset", "rechunked", "baseline", "changed")
    }
    Path(paths["dataset"]).write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
    first = dataset.chunks[0]
    first.text, rest = first.text.split(". ", 1)
    dataset.chunks.append(first.model_copy(update={"chunk_id": "hybrid-2", "text": rest}))
    Path(paths["rechunked"]).write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")

    options = ("--k", "2", "--min-recall", "0.7", "--guard-recall", "bm25", "hybrid")
    compare = ("--baseline-report", paths["baseline"])
    saved = run_command("--dataset", paths["dataset"], *options, "--output", paths["baseline"])
    with patch("retrieval.sparse.tokenize", split_without_stripping):
        without = run_command("--dataset", paths["dataset"], *options)
        changed = run_command(
            "--dataset", paths["dataset"], *options, *compare, "--output", paths["changed"]
        )
    refused = run_command("--dataset", paths["rechunked"], *options, *compare)
    if (saved[0], without[0], changed[0], refused[0]) != (0, 0, 1, 2):
        raise RuntimeError("Synthetic rankings changed; inspect the reports before rendering.")

    panels = [
        "1. Save a report before you change retrieval code\n"
        "scholar-rag-eval --dataset dataset.json --k 2 --min-recall 0.7 "
        "--guard-recall bm25 hybrid --output baseline.json\n"
        f"Mean recall@2     {means(saved[1])}\n"
        f"Exit {saved[0]}",
        "2. Break BM25: stop stripping punctuation from words\n"
        "Same command, same dataset, no baseline.\n"
        f"Mean recall@2     {means(without[1])}\n"
        "Hybrid contains BM25, so both fall together. Neither lost to the other,\n"
        "and both still reach the 0.7 mean.\n"
        f"Exit {without[0]}: the regression passes.",
        "3. Compare each retriever with its own earlier scores\n"
        "Same command plus --baseline-report baseline.json\n" + changed[2] + f"Exit {changed[0]}",
        "4. Refuse a comparison that would mean nothing\n"
        "Split one passage in two, then compare with the old baseline.\n"
        + refused[2].splitlines()[-1].partition("error: ")[2]
        + f"\nExit {refused[0]}",
    ]
    render_panels(
        panels,
        output_dir / "recall-baseline.gif",
        banner="SCHOLAR RAG / RECALL BASELINE / OFFLINE",
    )
    print("\n\n".join(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run_demo(parser.parse_args().output_dir)

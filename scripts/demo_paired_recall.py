"""Render a real, offline example where equal mean recall hides a lost case."""

import argparse
import asyncio
from pathlib import Path

from evaluation.benchmark import BenchmarkCase, BenchmarkOptions, load_demo_dataset, run_benchmark
from scripts.create_evidence_gif import render_panels


def run_demo(output_dir: Path) -> None:
    """Write the synthetic input, both measured reports and a four-panel illustration."""
    dataset = load_demo_dataset()
    dataset.name = "Synthetic paired recall tutorial"
    dataset.cases.append(
        BenchmarkCase(case_id="checks", query="checks evidence", relevant_chunk_ids=["review"])
    )
    first, second = [
        asyncio.run(
            run_benchmark(
                dataset, BenchmarkOptions(k=k, guard_recall=("bm25", "hybrid"), min_recall_at_k=0.7)
            )
        )
        for k in (1, 2)
    ]
    baseline, candidate = first.retrievers
    gate = first.recall_gate
    if (
        gate is None
        or gate.passed
        or not gate.gained_case_ids
        or baseline.mean_recall_at_k != candidate.mean_recall_at_k
        or not baseline.passed
        or not second.passed
        or second.recall_gate is None
    ):
        raise RuntimeError("Synthetic rankings changed; inspect the paired cases before rendering.")

    after = {case.case_id: case.recall_at_k for case in candidate.cases}
    panels = [
        "1. Would you switch from BM25 to hybrid?\n"
        f"{first.chunk_count} passages, {first.case_count} labeled cases, one shared cutoff.\n"
        f"Mean recall@{first.k} must reach {first.min_recall_at_k}.\n"
        f"BM25: {baseline.mean_recall_at_k:.2f}     Hybrid: {candidate.mean_recall_at_k:.2f}\n"
        "Both pass the mean threshold. Did the same cases succeed?",
        "2. Pair each case by ID\nRecall@1: BM25 -> hybrid\n"
        + "\n".join(
            f"{case.case_id}: {case.recall_at_k:.2f} -> {after[case.case_id]:.2f}"
            for case in baseline.cases
        ),
        "3. Reject the hidden regression\n"
        "scholar-rag-eval --dataset dataset.json --k 1 --min-recall 0.7 "
        "--guard-recall bm25 hybrid\n"
        f"Lost: {', '.join(gate.lost_case_ids)}\n"
        f"Gained: {', '.join(gate.gained_case_ids)}\n"
        f"Report passed: {first.passed}. A gain cannot cancel a loss.",
        "4. Inspect a separate run at a deeper cutoff\n"
        f"Recall@{second.k} losses: {len(second.recall_gate.lost_case_ids)}\n"
        f"Report passed: {second.passed}. Same labels, different retrieval budget.\n"
        "Choose k before evaluation. A tie does not guarantee complete recall.",
    ]
    output_dir.mkdir(parents=True)
    for name, artifact in (("dataset", dataset), ("k1", first), ("k2", second)):
        with (output_dir / f"{name}.json").open("x", encoding="utf-8") as destination:
            destination.write(artifact.model_dump_json(indent=2) + "\n")
    render_panels(
        panels, output_dir / "paired-recall.gif", banner="SCHOLAR RAG / PAIRED RECALL / OFFLINE"
    )
    print("\n\n".join(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run_demo(parser.parse_args().output_dir)

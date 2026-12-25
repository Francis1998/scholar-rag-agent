"""Test the benchmark's public Python API and actual retriever wiring."""

import asyncio
import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import ValidationError

from evaluation.benchmark import (
    BaselineError,
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkOptions,
    BenchmarkReport,
    dataset_fingerprint,
    load_demo_dataset,
    parse_dataset,
    run_benchmark,
)
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.hyde import HyDEExpander
from retrieval.models import Chunk, SearchResult
from retrieval.sparse import BM25Retriever


def _tiny_dataset() -> BenchmarkDataset:
    return parse_dataset(
        json.dumps(
            {
                "schema_version": 1,
                "name": "tiny",
                "chunks": [
                    {
                        "chunk_id": "apple",
                        "document_id": "fruit",
                        "title": "Fruit",
                        "text": "apple apple fruit",
                        "source": "synthetic:fruit",
                    },
                    {
                        "chunk_id": "ocean",
                        "document_id": "water",
                        "title": "Water",
                        "text": "ocean blue water",
                        "source": "synthetic:water",
                    },
                ],
                "cases": [
                    {"case_id": "a", "query": "apple", "relevant_chunk_ids": ["apple"]},
                    {"case_id": "b", "query": "ocean", "relevant_chunk_ids": ["ocean"]},
                ],
            }
        ).encode("utf-8")
    )


@pytest.mark.parametrize("name", ["bm25", "hybrid"])
async def test_uses_the_existing_retrievers_with_the_recorded_cutoff(name: str) -> None:
    dataset = load_demo_dataset()
    options = BenchmarkOptions.model_validate({"k": 2, "retrievers": (name,)})
    report = await run_benchmark(dataset, options)
    retriever = (
        BM25Retriever()
        if name == "bm25"
        else HybridRetriever(DenseRetriever(), BM25Retriever(), HyDEExpander())
    )
    retriever.add_chunks([Chunk(**chunk.model_dump()) for chunk in dataset.chunks])
    for case, score in zip(dataset.cases, report.retrievers[0].cases, strict=True):
        expected = await retriever.retrieve(case.query, limit=2)
        assert score.retrieved_chunk_ids == [result.chunk.chunk_id for result in expected]
        overlap = set(score.retrieved_chunk_ids) & set(case.relevant_chunk_ids)
        assert score.hit_at_k == float(bool(overlap))
        assert score.recall_at_k == len(overlap) / len(case.relevant_chunk_ids)


async def test_one_passing_retriever_cannot_mask_another_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_results(
        _self: HybridRetriever, _query: str, limit: int = 10
    ) -> list[SearchResult]:
        return []

    monkeypatch.setattr(HybridRetriever, "retrieve", no_results)
    report = await run_benchmark(
        _tiny_dataset(), BenchmarkOptions(k=1, min_hit_at_k=1.0, min_recall_at_k=1.0)
    )
    assert report.retrievers[0].passed is True
    assert report.retrievers[1].passed is False
    assert report.passed is False
    assert report.retrievers[1].mean_recall_at_k == 0


async def test_identical_queries_reuse_rankings_but_keep_distinct_labels() -> None:
    data = _tiny_dataset().model_dump()
    data["cases"] = [
        {"case_id": "correct", "query": "apple", "relevant_chunk_ids": ["apple"]},
        {"case_id": "incorrect", "query": "apple", "relevant_chunk_ids": ["ocean"]},
    ]
    report = await run_benchmark(
        BenchmarkDataset.model_validate(data), BenchmarkOptions(k=1, retrievers=("bm25",))
    )
    assert report.retrievers[0].mean_hit_at_k == 0.5
    assert [case.hit_at_k for case in report.retrievers[0].cases] == [1.0, 0.0]


@pytest.mark.parametrize("gains", [1, 2])
async def test_paired_gate_catches_losses_despite_equal_or_better_mean(gains: int) -> None:
    dataset = load_demo_dataset()
    for i in range(gains):
        dataset.cases.append(
            BenchmarkCase(
                case_id=f"check-{i}", query="checks evidence", relevant_chunk_ids=["review"]
            )
        )
    report = await run_benchmark(
        dataset,
        BenchmarkOptions(k=1, min_recall_at_k=0.5, guard_recall=("bm25", "hybrid")),
    )
    baseline, candidate = report.retrievers
    assert baseline.passed and candidate.passed
    assert candidate.mean_recall_at_k >= baseline.mean_recall_at_k
    assert (candidate.mean_recall_at_k == baseline.mean_recall_at_k) == (gains == 1)
    assert not report.passed
    gate = report.recall_gate
    assert gate is not None and not gate.passed
    assert gate.lost_case_ids == ["images"]
    assert gate.gained_case_ids == [f"check-{i}" for i in range(gains)]
    assert "checks evidence" not in report.model_dump_json()
    candidate.cases.reverse()
    assert report.compare_recall("bm25", "hybrid") == gate


async def test_paired_gate_detects_partial_recall_loss_and_rejects_unpaired_cases() -> None:
    report = await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2))
    assert "recall_gate" not in report.model_dump()
    baseline, candidate = report.retrievers
    baseline.cases[0].recall_at_k = 1.0
    assert baseline.cases[0].hit_at_k == candidate.cases[0].hit_at_k == 1
    assert report.compare_recall("bm25", "hybrid").lost_case_ids == ["fusion"]
    assert report.compare_recall("hybrid", "bm25").passed
    with pytest.raises(ValueError, match="distinct"):
        report.compare_recall("bm25", "bm25")
    candidate.cases[0].case_id = "other"
    with pytest.raises(ValueError, match="case IDs"):
        report.compare_recall("bm25", "hybrid")


async def test_passing_pair_cannot_override_a_failed_mean_gate() -> None:
    report = await run_benchmark(
        load_demo_dataset(),
        BenchmarkOptions(k=1, guard_recall=("hybrid", "bm25"), min_recall_at_k=0.8),
    )
    assert report.recall_gate is not None and report.recall_gate.passed
    assert not report.passed


async def test_baseline_catches_a_bm25_bug_that_hurts_both_retrievers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = load_demo_dataset()
    dataset.cases.append(
        BenchmarkCase(
            case_id="embeddings", query="embeddings frequencies", relevant_chunk_ids=["sparse"]
        )
    )
    options = BenchmarkOptions(k=2, min_recall_at_k=0.7, guard_recall=("bm25", "hybrid"))
    earlier = await run_benchmark(dataset, options)
    assert earlier.passed

    monkeypatch.setattr("retrieval.sparse.tokenize", lambda text: text.lower().split())
    unguarded = await run_benchmark(dataset, options)
    assert unguarded.passed
    assert unguarded.recall_gate is not None and unguarded.recall_gate.passed

    report = await run_benchmark(dataset, options, earlier)
    assert not report.passed
    assert all(score.passed for score in report.retrievers)
    gate = report.baseline_gate
    assert gate is not None and not gate.passed
    assert {change.name: change.lost_case_ids for change in gate.retrievers} == {
        "bm25": ["embeddings"],
        "hybrid": ["embeddings"],
    }
    assert "embeddings frequencies" not in report.model_dump_json()
    recovered = earlier.compare_baseline(report)
    assert recovered.passed
    assert [change.gained_case_ids for change in recovered.retrievers] == [["embeddings"]] * 2


async def test_baseline_pairs_by_id_and_a_gain_cannot_cancel_a_partial_loss() -> None:
    report = await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2))
    earlier = report.model_copy(deep=True)
    bm25 = earlier.retrievers[0]
    assert [case.case_id for case in bm25.cases] == ["fusion", "graph", "batteries", "images"]
    assert bm25.cases[0].recall_at_k == 0.5
    bm25.cases[0].recall_at_k = 1.0
    bm25.cases[1].recall_at_k = bm25.cases[3].recall_at_k = 0.0
    bm25.cases.reverse()
    earlier.retrievers.reverse()
    gate = report.compare_baseline(earlier)
    assert [change.name for change in gate.retrievers] == ["bm25", "hybrid"]
    assert gate.retrievers[0].lost_case_ids == ["fusion"]
    assert gate.retrievers[0].gained_case_ids == ["graph", "images"]
    assert gate.retrievers[1].passed and not gate.passed


def _drop_retriever(report: BenchmarkReport) -> None:
    report.retrievers.pop()


def _repeat_retriever(report: BenchmarkReport) -> None:
    report.retrievers[1] = report.retrievers[0]


def _drop_case(report: BenchmarkReport) -> None:
    report.retrievers[1].cases.pop()


def _drop_case_everywhere(report: BenchmarkReport) -> None:
    for score in report.retrievers:
        score.cases = score.cases[:-1]
    report.case_count -= 1


def _repeat_case(report: BenchmarkReport) -> None:
    report.retrievers[0].cases[1].case_id = report.retrievers[0].cases[0].case_id


def _rename_case(report: BenchmarkReport) -> None:
    report.retrievers[0].cases[0].case_id = "private question text"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda report: setattr(report, "dataset_sha256", "0" * 64), "fingerprint differs"),
        (lambda report: setattr(report, "k", 3), "k differs"),
        (_drop_retriever, "retrievers differ"),
        (_repeat_retriever, "more than once"),
        (_drop_case, "hybrid scores are invalid"),
        (_drop_case_everywhere, "case IDs do not match"),
        (_repeat_case, "bm25 scores are invalid"),
        (_rename_case, "case IDs do not match"),
    ],
)
async def test_incomparable_baseline_is_refused_before_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[BenchmarkReport], None],
    message: str,
) -> None:
    report = await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2))
    earlier = report.model_copy(deep=True)
    damage(earlier)

    async def fail(_self: BM25Retriever, _query: str, limit: int = 10) -> list[SearchResult]:
        pytest.fail("retrieval must not start")

    monkeypatch.setattr(BM25Retriever, "retrieve", fail)
    with pytest.raises(BaselineError, match=message) as caught:
        await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2), earlier)
    assert "private question text" not in str(caught.value)
    with pytest.raises(BaselineError, match=message):
        report.compare_baseline(earlier)


async def test_repeated_retriever_in_the_current_report_cannot_hide_a_loss() -> None:
    earlier = await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2, retrievers=("bm25",)))
    current = earlier.model_copy(deep=True)
    current.retrievers[0].cases[1].recall_at_k = 0.0
    assert not current.compare_baseline(earlier).passed
    current.retrievers.append(earlier.retrievers[0])
    with pytest.raises(BaselineError, match="exactly once"):
        current.compare_baseline(earlier)


@pytest.mark.parametrize(
    "damage",
    [lambda report: report.retrievers.clear(), _drop_case, _repeat_case, _rename_case],
    ids=["no-retrievers", "missing-case", "repeated-case", "different-cases"],
)
async def test_damaged_current_report_is_not_comparable(
    damage: Callable[[BenchmarkReport], None],
) -> None:
    earlier = await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2))
    current = earlier.model_copy(deep=True)
    damage(current)
    with pytest.raises(BaselineError, match="this run"):
        current.compare_baseline(earlier)


async def test_baseline_with_an_unselected_retriever_is_refused() -> None:
    earlier = await run_benchmark(load_demo_dataset(), BenchmarkOptions(k=2))
    with pytest.raises(BaselineError, match="this run: bm25"):
        await run_benchmark(
            load_demo_dataset(), BenchmarkOptions(k=2, retrievers=("bm25",)), earlier
        )


async def test_snapshots_inputs_before_await_and_isolates_repeated_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _tiny_dataset()
    options = BenchmarkOptions(k=1, retrievers=("bm25",))
    fingerprint = dataset_fingerprint(dataset)
    started = asyncio.Event()
    release = asyncio.Event()
    original = BM25Retriever.retrieve

    async def pause(self: BM25Retriever, query: str, limit: int = 10) -> list[SearchResult]:
        started.set()
        await release.wait()
        return await original(self, query, limit=limit)

    monkeypatch.setattr(BM25Retriever, "retrieve", pause)
    task = asyncio.create_task(run_benchmark(dataset, options))
    await asyncio.wait_for(started.wait(), timeout=2)
    dataset.chunks.clear()
    dataset.cases.clear()
    options.k = 100
    release.set()
    report = await asyncio.wait_for(task, timeout=2)
    assert report.dataset_sha256 == fingerprint
    assert report.k == 1
    assert report.chunk_count == report.case_count == 2
    assert report.retrievers[0].mean_recall_at_k == 1
    repeated = await run_benchmark(_tiny_dataset(), BenchmarkOptions(k=1, retrievers=("bm25",)))
    assert repeated == report


async def test_no_http_clients_even_with_provider_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid_client(*_args: object, **_kwargs: object) -> None:
        pytest.fail("benchmark must not construct HTTP clients")

    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MOONSHOT_API_KEY"):
        monkeypatch.setenv(key, "unused-test-key")
    monkeypatch.setenv("SCHOLAR_RAG_MAX_HOPS", "invalid-but-irrelevant")
    monkeypatch.setattr(httpx.Client, "__init__", forbid_client)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", forbid_client)
    report = await run_benchmark(
        load_demo_dataset(), BenchmarkOptions(guard_recall=("bm25", "hybrid"))
    )
    assert report.passed


async def test_retrieval_errors_propagate_without_success_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(_self: BM25Retriever, _query: str, limit: int = 10) -> list[SearchResult]:
        raise RuntimeError("synthetic retrieval failure")

    monkeypatch.setattr(BM25Retriever, "retrieve", fail)
    with pytest.raises(RuntimeError, match="synthetic retrieval failure"):
        await run_benchmark(_tiny_dataset())


@pytest.mark.parametrize(
    "options",
    [
        {"k": True},
        {"k": 1.0},
        {"k": "1"},
        {"k": 0},
        {"k": 101},
        {"retrievers": ()},
        {"retrievers": ("bm25", "bm25")},
        {"retrievers": ("unknown",)},
        {"guard_recall": ("bm25", "bm25")},
        {"guard_recall": ("bm25", "unknown")},
        {"guard_recall": ("bm25", "hybrid"), "retrievers": ("bm25",)},
        {"min_hit_at_k": float("nan")},
        {"min_recall_at_k": float("inf")},
        {"min_recall_at_k": True},
    ],
)
def test_python_options_have_the_same_strict_bounds(options: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        BenchmarkOptions.model_validate(options)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_id", " apple"),
        ("document_id", "fruit "),
        ("text", ""),
        ("title", " "),
        ("source", 42),
        ("text", "x" * 32769),
    ],
    ids=["padded-chunk", "padded-document", "empty-text", "blank-title", "bad-source", "long-text"],
)
def test_chunk_validation_is_strict_and_bounded(field: str, value: object) -> None:
    data = _tiny_dataset().model_dump()
    data["chunks"][0][field] = value
    with pytest.raises(ValidationError):
        BenchmarkDataset.model_validate(data)


def test_non_ascii_ids_and_text_survive_validation_and_fingerprinting() -> None:
    data = _tiny_dataset().model_dump()
    label = "paper-\u00e9"
    data["chunks"][0]["chunk_id"] = label
    data["chunks"][0]["text"] = "caf\u00e9 evidence"
    data["cases"][0]["relevant_chunk_ids"] = [label]
    dataset = parse_dataset(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    assert dataset.chunks[0].chunk_id == label
    assert dataset.chunks[0].text == "caf\u00e9 evidence"
    assert len(dataset_fingerprint(dataset)) == 64

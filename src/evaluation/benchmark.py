"""Bounded, model-free retrieval benchmarks over explicitly labeled chunks."""

from __future__ import annotations

import hashlib
import json
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from evaluation.harness import EvalCase, EvaluationHarness
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.hyde import HyDEExpander
from retrieval.models import Chunk, SearchResult
from retrieval.sparse import BM25Retriever

MAX_DATASET_BYTES = 8 * 1024 * 1024
MAX_REPORT_BYTES = 64 * 1024 * 1024
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128)]
RetrieverName = Literal["bm25", "hybrid"]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class BaselineError(ValueError):
    """An earlier report cannot be compared with this run; this is not a recall loss."""


def _check_pair(
    baseline: RetrieverName, candidate: RetrieverName, names: tuple[RetrieverName, ...]
) -> None:
    if baseline == candidate or names.count(baseline) != 1 or names.count(candidate) != 1:
        raise ValueError("recall gate requires two distinct retrievers selected exactly once")


class BenchmarkModel(BaseModel):
    """Reject ambiguous fields/types and avoid echoing source text in validation errors."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class BenchmarkChunk(BenchmarkModel):
    """An already-chunked passage; its supplied ID is the evaluation unit."""

    chunk_id: Identifier
    document_id: Identifier
    title: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1, max_length=32768)
    source: str = Field(min_length=1, max_length=1024)

    @field_validator("chunk_id", "document_id", "title", "text", "source")
    @classmethod
    def nonblank(cls, value: str) -> str:
        """Keep supplied content intact, but reject blank passages and identifiers."""
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("chunk_id", "document_id")
    @classmethod
    def unpadded_identifier(cls, value: str) -> str:
        """Require exact, unambiguous labels rather than silently trimming IDs."""
        if value != value.strip():
            raise ValueError("IDs must not have surrounding whitespace")
        return value


class BenchmarkCase(BenchmarkModel):
    """A query with binary relevance judgments against this dataset's chunk IDs."""

    case_id: Identifier
    query: str = Field(min_length=1, max_length=4096)
    relevant_chunk_ids: list[Identifier] = Field(min_length=1, max_length=10000)

    @field_validator("case_id", "query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        """Reject empty evaluation questions and labels."""
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("case_id")
    @classmethod
    def unpadded_identifier(cls, value: str) -> str:
        """Reject padded case labels."""
        if value != value.strip():
            raise ValueError("IDs must not have surrounding whitespace")
        return value

    @field_validator("relevant_chunk_ids")
    @classmethod
    def unique_relevance(cls, value: list[str]) -> list[str]:
        """Do not silently deduplicate or normalize relevance judgments."""
        if any(not item.strip() or item != item.strip() for item in value):
            raise ValueError("relevant chunk IDs must be nonblank and unpadded")
        if len(set(value)) != len(value):
            raise ValueError("relevant chunk IDs must be unique")
        return value


class BenchmarkDataset(BenchmarkModel):
    """Versioned, bounded local dataset; no URLs are fetched or code executed."""

    schema_version: int = Field(ge=1, le=1)
    name: str = Field(min_length=1, max_length=128)
    chunks: list[BenchmarkChunk] = Field(min_length=1, max_length=10000)
    cases: list[BenchmarkCase] = Field(min_length=1, max_length=1000)

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        """Reject unnamed datasets."""
        if not value.strip():
            raise ValueError("dataset name must not be blank")
        return value

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        """Fail closed on duplicate labels or gold IDs absent from the corpus."""
        chunk_ids = {chunk.chunk_id for chunk in self.chunks}
        if len(chunk_ids) != len(self.chunks):
            raise ValueError("chunk IDs must be unique")
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("case IDs must be unique")
        if any(not set(case.relevant_chunk_ids) <= chunk_ids for case in self.cases):
            raise ValueError("every relevant chunk ID must exist in the dataset")
        return self


class BenchmarkOptions(BenchmarkModel):
    """Validated options shared by Python and command-line callers."""

    k: int = Field(default=5, ge=1, le=100)
    retrievers: tuple[RetrieverName, ...] = ("bm25", "hybrid")
    min_hit_at_k: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    min_recall_at_k: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    guard_recall: tuple[RetrieverName, RetrieverName] | None = None

    @field_validator("retrievers")
    @classmethod
    def nonempty_unique_retrievers(
        cls, value: tuple[RetrieverName, ...]
    ) -> tuple[RetrieverName, ...]:
        """Reject empty runs and repeated configurations."""
        if not value or len(set(value)) != len(value):
            raise ValueError("retrievers must be a nonempty, unique selection")
        return value

    @model_validator(mode="after")
    def check_recall_pair(self) -> Self:
        """Reject invalid comparisons before building either index."""
        if self.guard_recall is not None:
            _check_pair(*self.guard_recall, self.retrievers)
        return self


class BenchmarkCaseScore(BenchmarkModel):
    """Retrieval-only results without source text, queries, or generated answers."""

    case_id: str
    hit_at_k: Score
    recall_at_k: Score
    retrieved_chunk_ids: list[str]


class RetrieverScore(BenchmarkModel):
    """One real retriever configuration and its independently applied thresholds."""

    name: RetrieverName
    configuration: str
    mean_hit_at_k: Score
    mean_recall_at_k: Score
    passed: bool
    cases: list[BenchmarkCaseScore]


class RecallGate(BenchmarkModel):
    """Directional changes in recall, in baseline case order."""

    baseline: RetrieverName
    candidate: RetrieverName
    lost_case_ids: list[str]
    gained_case_ids: list[str]
    passed: bool


class RecallChange(BenchmarkModel):
    """One retriever's changes since an earlier run, in current case order."""

    name: RetrieverName
    lost_case_ids: list[str]
    gained_case_ids: list[str]
    passed: bool


class BaselineGate(BenchmarkModel):
    """Every retriever compared with its own scores in an earlier report."""

    retrievers: list[RecallChange]
    passed: bool


def _recalls(cases: list[BenchmarkCaseScore], case_count: int) -> dict[str, float]:
    values = {case.case_id: case.recall_at_k for case in cases}
    if not cases or len(values) != len(cases) or len(values) != case_count:
        raise ValueError("recall gate requires complete, unique case IDs")
    if not all(0 <= value <= 1 for value in values.values()):
        raise ValueError("recall values must be between 0 and 1")
    return values


def _changed(before: dict[str, float], after: dict[str, float]) -> tuple[list[str], list[str]]:
    lost = [key for key, value in before.items() if after[key] < value]
    gained = [key for key, value in before.items() if after[key] > value]
    return lost, gained


class BenchmarkReport(BenchmarkModel):
    """Deterministic, versioned benchmark artifact suitable for a local CI gate."""

    schema_version: int = Field(default=1, ge=1, le=1)
    dataset_name: str
    dataset_sha256: str
    chunk_count: int
    case_count: int
    k: int
    min_hit_at_k: Score | None
    min_recall_at_k: Score | None
    passed: bool
    retrievers: list[RetrieverScore]
    recall_gate: RecallGate | None = None
    baseline_gate: BaselineGate | None = None

    @model_serializer(mode="wrap")
    def serialize_report(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Preserve the original JSON shape unless a recall gate was requested."""
        fields: dict[str, object] = handler(self)
        for name in ("recall_gate", "baseline_gate"):
            if getattr(self, name) is None:
                fields.pop(name, None)
        return fields

    def compare_recall(self, baseline: RetrieverName, candidate: RetrieverName) -> RecallGate:
        """Pair scores by exact case ID within this report, without rerunning retrieval."""
        _check_pair(baseline, candidate, tuple(score.name for score in self.retrievers))
        scores = {score.name: score.cases for score in self.retrievers}
        before = _recalls(scores[baseline], self.case_count)
        after = _recalls(scores[candidate], self.case_count)
        if before.keys() != after.keys():
            raise ValueError("recall gate requires matching case IDs")
        lost, gained = _changed(before, after)
        return RecallGate(
            baseline=baseline,
            candidate=candidate,
            lost_case_ids=lost,
            gained_case_ids=gained,
            passed=not lost,
        )

    def compare_baseline(self, previous: BenchmarkReport) -> BaselineGate:
        """Pair each retriever with its own scores in an earlier report of the same dataset."""
        names = [score.name for score in self.retrievers]
        if not names or len(set(names)) != len(names):
            raise BaselineError("this run must contain each retriever exactly once")
        try:
            after = {
                score.name: _recalls(score.cases, self.case_count) for score in self.retrievers
            }
        except ValueError as exc:
            raise BaselineError(f"scores in this run are invalid: {exc}") from exc
        case_ids = list(after[names[0]])
        if any(values.keys() != set(case_ids) for values in after.values()):
            raise BaselineError("retrievers in this run have different case IDs")
        before = _baseline_recalls(
            previous,
            dataset_sha256=self.dataset_sha256,
            k=self.k,
            names=names,
            case_ids=case_ids,
        )
        changes = []
        for name, values in after.items():
            lost, gained = _changed(before[name], values)
            changes.append(
                RecallChange(name=name, lost_case_ids=lost, gained_case_ids=gained, passed=not lost)
            )
        return BaselineGate(retrievers=changes, passed=all(change.passed for change in changes))


def _baseline_recalls(
    previous: BenchmarkReport,
    *,
    dataset_sha256: str,
    k: int,
    names: list[RetrieverName],
    case_ids: list[str],
) -> dict[RetrieverName, dict[str, float]]:
    """Return earlier scores in current case order, or explain why they are not comparable."""
    if previous.dataset_sha256 != dataset_sha256:
        raise BaselineError(
            "the dataset fingerprint differs; passages, chunking, labels, their order and the "
            "dataset name must all match, so save a new baseline for this dataset"
        )
    if previous.k != k:
        raise BaselineError(f"k differs (baseline {previous.k}, this run {k})")
    earlier = [score.name for score in previous.retrievers]
    if len(set(earlier)) != len(earlier):
        raise BaselineError("a retriever appears more than once in the baseline")
    if set(earlier) != set(names):
        raise BaselineError(
            f"retrievers differ (baseline: {', '.join(sorted(earlier)) or 'none'}; "
            f"this run: {', '.join(sorted(names))})"
        )
    result: dict[RetrieverName, dict[str, float]] = {}
    for score in previous.retrievers:
        try:
            values = _recalls(score.cases, previous.case_count)
        except ValueError as exc:
            raise BaselineError(f"baseline {score.name} scores are invalid: {exc}") from exc
        if values.keys() != set(case_ids):
            raise BaselineError(f"baseline {score.name} case IDs do not match this dataset")
        result[score.name] = {case_id: values[case_id] for case_id in case_ids}
    return result


def _unique_object(kind: str, pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"{kind} JSON must not contain duplicate object keys")
        result[key] = value
    return result


def _reject_constant(kind: str, value: str) -> object:
    raise ValueError(f"{kind} JSON cannot contain {value}")


def _parse_json(data: bytes, kind: str, limit: int) -> object:
    if len(data) > limit:
        raise ValueError(f"{kind} exceeds the {limit}-byte limit")
    parsed: object = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=partial(_unique_object, kind),
        parse_constant=partial(_reject_constant, kind),
    )
    return parsed


def parse_dataset(data: bytes) -> BenchmarkDataset:
    """Validate UTF-8 JSON, file size, schema, and complete relevance judgments."""
    return BenchmarkDataset.model_validate(_parse_json(data, "dataset", MAX_DATASET_BYTES))


def load_dataset(path: Path) -> BenchmarkDataset:
    """Read at most the accepted file size plus one byte, without changing the input."""
    with path.open("rb") as source:
        return parse_dataset(source.read(MAX_DATASET_BYTES + 1))


def load_report(path: Path) -> BenchmarkReport:
    """Read a saved version-one report; errors never repeat its field names or values."""
    with path.open("rb") as source:
        data = source.read(MAX_REPORT_BYTES + 1)
    try:
        return BenchmarkReport.model_validate(_parse_json(data, "report", MAX_REPORT_BYTES))
    except RecursionError:
        raise BaselineError("report JSON is nested too deeply") from None
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_input=False)[0]
        known = [str(part) for part in first["loc"] if first["type"] != "extra_forbidden"]
        where = f" at {'.'.join(known)}" if known else ""
        raise BaselineError(
            f"not a version-one benchmark report: {first['msg']}{where} "
            f"({exc.error_count()} problem(s))"
        ) from None


def load_demo_dataset() -> BenchmarkDataset:
    """Load the packaged, explicitly synthetic fixture, including from a wheel."""
    return parse_dataset(files("evaluation").joinpath("data/retrieval_benchmark.json").read_bytes())


def dataset_fingerprint(dataset: BenchmarkDataset) -> str:
    """Hash canonical validated JSON; list order is retained because it breaks ranking ties."""
    canonical = json.dumps(
        dataset.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _cached_results(
    ranked: dict[str, list[SearchResult]], query: str, _limit: int
) -> list[SearchResult]:
    return ranked[query]


async def run_benchmark(
    dataset: BenchmarkDataset,
    options: BenchmarkOptions | None = None,
    baseline: BenchmarkReport | None = None,
) -> BenchmarkReport:
    """Benchmark fresh BM25/default-hybrid indexes, never generation or the full agent.

    With an earlier report as ``baseline``, also fail when any retriever loses recall on
    any case. Raises BaselineError before retrieval if the two runs are not comparable.
    """
    dataset = BenchmarkDataset.model_validate(dataset.model_dump())
    selected = BenchmarkOptions.model_validate((options or BenchmarkOptions()).model_dump())
    fingerprint = dataset_fingerprint(dataset)
    if baseline is not None:
        baseline = BenchmarkReport.model_validate(baseline.model_dump())
        _baseline_recalls(
            baseline,
            dataset_sha256=fingerprint,
            k=selected.k,
            names=list(selected.retrievers),
            case_ids=[case.case_id for case in dataset.cases],
        )
    chunks = [Chunk(**chunk.model_dump()) for chunk in dataset.chunks]
    harness = EvaluationHarness(
        [
            EvalCase(
                case_id=case.case_id,
                query=case.query,
                relevant_chunk_ids=frozenset(case.relevant_chunk_ids),
            )
            for case in dataset.cases
        ]
    )
    scores: list[RetrieverScore] = []
    for name in selected.retrievers:
        retriever: BM25Retriever | HybridRetriever
        if name == "bm25":
            retriever = BM25Retriever()
            configuration = "BM25 k1=1.5 b=0.75; supplied queries; supplied corpus order"
        else:
            retriever = HybridRetriever(DenseRetriever(), BM25Retriever(), HyDEExpander())
            configuration = (
                "64-dimensional lexical hash vectors + BM25 + deterministic HyDE template + RRF; "
                "no graph expansion, reranker, learned embeddings, or LLM"
            )
        retriever.add_chunks(chunks)
        ranked: dict[str, list[SearchResult]] = {}
        for case in dataset.cases:
            if case.query not in ranked:
                ranked[case.query] = await retriever.retrieve(case.query, limit=selected.k)
        report = harness.evaluate(partial(_cached_results, ranked), k=selected.k)
        passed = (
            selected.min_hit_at_k is None or report.mean_hit_at_k >= selected.min_hit_at_k
        ) and (
            selected.min_recall_at_k is None or report.mean_recall_at_k >= selected.min_recall_at_k
        )
        scores.append(
            RetrieverScore(
                name=name,
                configuration=configuration,
                mean_hit_at_k=report.mean_hit_at_k,
                mean_recall_at_k=report.mean_recall_at_k,
                passed=passed,
                cases=[
                    BenchmarkCaseScore(
                        case_id=case.case_id,
                        hit_at_k=case.hit_at_k,
                        recall_at_k=case.recall_at_k,
                        retrieved_chunk_ids=list(case.retrieved_chunk_ids),
                    )
                    for case in report.cases
                ],
            )
        )
    result = BenchmarkReport(
        dataset_name=dataset.name,
        dataset_sha256=fingerprint,
        chunk_count=len(chunks),
        case_count=len(dataset.cases),
        k=selected.k,
        min_hit_at_k=selected.min_hit_at_k,
        min_recall_at_k=selected.min_recall_at_k,
        passed=all(score.passed for score in scores),
        retrievers=scores,
    )
    if selected.guard_recall is not None:
        result.recall_gate = result.compare_recall(*selected.guard_recall)
        result.passed = result.passed and result.recall_gate.passed
    if baseline is not None:
        result.baseline_gate = result.compare_baseline(baseline)
        result.passed = result.passed and result.baseline_gate.passed
    return result

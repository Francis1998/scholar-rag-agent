"""Cochrane Risk-of-Bias assessment (RoB 2 and ROBINS-I) for systematic review collections.

Provides structured, offline human appraisal for included papers using the two standard
Cochrane Handbook instruments:

- **RoB 2** (Sterne et al., BMJ 2019): 5 domains for randomized controlled trials,
  judgments ``low``, ``some_concerns``, ``high``.
- **ROBINS-I** (Sterne et al., BMJ 2016): 7 domains for non-randomized studies of
  interventions, judgments ``low``, ``moderate``, ``serious``, ``critical``,
  ``no_information``.

Overall judgments follow the deterministic Cochrane worst-domain derivation rules (with
optional documented reviewer override). Optional verbatim quotes cited per domain are
verified as exact substrings of the paper's stored text before persistence. Two additive
SQLite tables are created at startup; existing collection and screening data is never
modified.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StringConstraints,
    model_validator,
)

from storage.document_catalog import Identity
from storage.paper_collections import CollectionError, CollectionId, SQLitePaperCollections
from storage.screening_agreement import AgreementStatistics, agreement_statistics

RiskOfBiasTool = Literal["rob2", "robins_i"]
Rob2Judgment = Literal["low", "some_concerns", "high"]
RobinsIJudgment = Literal["low", "moderate", "serious", "critical", "no_information"]
BiasJudgment = Literal[
    "low", "some_concerns", "high", "moderate", "serious", "critical", "no_information"
]

ROB2_DOMAINS: tuple[tuple[str, str], ...] = (
    ("d1_randomization", "Bias arising from the randomization process"),
    ("d2_deviations", "Bias due to deviations from intended interventions"),
    ("d3_missing_data", "Bias due to missing outcome data"),
    ("d4_measurement", "Bias in measurement of the outcome"),
    ("d5_selection", "Bias in selection of the reported result"),
)
ROBINS_I_DOMAINS: tuple[tuple[str, str], ...] = (
    ("d1_confounding", "Bias due to confounding"),
    ("d2_selection", "Bias in selection of participants into the study"),
    ("d3_classification", "Bias in classification of interventions"),
    ("d4_deviations", "Bias due to deviations from intended interventions"),
    ("d5_missing_data", "Bias due to missing data"),
    ("d6_measurement", "Bias in measurement of outcomes"),
    ("d7_reporting", "Bias in selection of the reported result"),
)
TOOL_DOMAINS: Mapping[RiskOfBiasTool, tuple[tuple[str, str], ...]] = {
    "rob2": ROB2_DOMAINS,
    "robins_i": ROBINS_I_DOMAINS,
}
TOOL_JUDGMENTS: Mapping[RiskOfBiasTool, tuple[BiasJudgment, ...]] = {
    "rob2": ("low", "some_concerns", "high"),
    "robins_i": ("low", "moderate", "serious", "critical", "no_information"),
}
MAX_RATIONALE_CHARS = 1000
MAX_QUOTE_CHARS = 1000


def _clean_text(value: str) -> str:
    if "\x00" in value:
        raise ValueError("Text cannot contain NUL.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Text must be nonblank.")
    return cleaned


ReviewerName = Annotated[
    str,
    StringConstraints(
        strict=True, min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$"
    ),
]
NonBlankText = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_RATIONALE_CHARS),
    AfterValidator(_clean_text),
]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DomainAssessment(_Model):
    """One domain's risk-of-bias judgment, rationale, and optional verbatim quote."""

    judgment: BiasJudgment
    rationale: NonBlankText
    quote: (
        Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_QUOTE_CHARS)]
        | None
    ) = None


class AssessmentInput(_Model):
    """Payload to record or update one reviewer's risk-of-bias appraisal for a paper."""

    tool: RiskOfBiasTool = "rob2"
    reviewer: ReviewerName
    domains: dict[str, DomainAssessment]
    overall_override: BiasJudgment | None = None
    overall_rationale: NonBlankText | None = None

    @model_validator(mode="after")
    def _validate_tool_domains(self) -> Self:
        expected = [key for key, _ in TOOL_DOMAINS[self.tool]]
        allowed_judgments = set(TOOL_JUDGMENTS[self.tool])
        if set(self.domains) != set(expected):
            raise ValueError(
                f"{self.tool} requires exact domains {', '.join(expected)}; "
                f"got {', '.join(sorted(self.domains))}."
            )
        for domain_key, assessment in self.domains.items():
            if assessment.judgment not in allowed_judgments:
                raise ValueError(
                    f"Domain '{domain_key}' judgment '{assessment.judgment}' is invalid for "
                    f"{self.tool}; allowed: {', '.join(TOOL_JUDGMENTS[self.tool])}."
                )
        if self.overall_override is not None:
            if self.overall_override not in allowed_judgments:
                raise ValueError(
                    f"overall_override '{self.overall_override}' is invalid for {self.tool}."
                )
            if self.overall_rationale is None:
                raise ValueError("overall_rationale is required when overriding overall judgment.")
        return self


class ConsensusInput(_Model):
    """Payload to record a named consensus risk-of-bias judgment for a paper."""

    tool: RiskOfBiasTool = "rob2"
    resolved_by: ReviewerName
    domains: dict[str, DomainAssessment]
    rationale: NonBlankText
    overall_override: BiasJudgment | None = None

    @model_validator(mode="after")
    def _validate_consensus_domains(self) -> Self:
        expected = [key for key, _ in TOOL_DOMAINS[self.tool]]
        allowed = set(TOOL_JUDGMENTS[self.tool])
        if set(self.domains) != set(expected):
            raise ValueError(f"{self.tool} consensus requires exact domains {', '.join(expected)}.")
        for key, item in self.domains.items():
            if item.judgment not in allowed:
                raise ValueError(
                    f"Invalid judgment '{item.judgment}' for {self.tool} domain '{key}'."
                )
        if self.overall_override is not None and self.overall_override not in allowed:
            raise ValueError(f"Invalid overall_override '{self.overall_override}' for {self.tool}.")
        return self


class RiskOfBiasRecord(_Model):
    """Persisted single-reviewer risk-of-bias assessment for one paper."""

    collection_id: CollectionId
    document_id: Identity
    tool: RiskOfBiasTool
    reviewer: ReviewerName
    domains: dict[str, DomainAssessment]
    derived_overall: BiasJudgment
    overall: BiasJudgment
    overall_rationale: str | None = None
    updated_at: AwareDatetime


class ConsensusRecord(_Model):
    """Persisted consensus resolution across reviewers for one paper."""

    collection_id: CollectionId
    document_id: Identity
    tool: RiskOfBiasTool
    resolved_by: ReviewerName
    domains: dict[str, DomainAssessment]
    derived_overall: BiasJudgment
    overall: BiasJudgment
    rationale: str
    updated_at: AwareDatetime


PaperRobStatus = Literal["unassessed", "single_reviewer", "agreed", "conflict", "consensus"]


class PaperRiskOfBiasSummary(_Model):
    """Resolved risk-of-bias status and per-domain judgments for one study."""

    document_id: Identity
    title: str
    status: PaperRobStatus
    effective_domains: dict[str, BiasJudgment] | None
    effective_overall: BiasJudgment | None
    reviewers: tuple[str, ...]
    assessments: tuple[RiskOfBiasRecord, ...]
    consensus: ConsensusRecord | None


class RiskOfBiasSummary(_Model):
    """Collection-level Cochrane Risk-of-Bias summary with counts, agreement, and digest."""

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    collection_name: str
    tool: RiskOfBiasTool
    domain_labels: dict[str, str]
    judgment_scale: tuple[BiasJudgment, ...]
    total_studies: int
    assessed_studies: int
    status_counts: dict[PaperRobStatus, int]
    domain_distribution: dict[str, dict[str, int]]
    overall_distribution: dict[str, int]
    inter_rater_agreement: AgreementStatistics | None
    studies: tuple[PaperRiskOfBiasSummary, ...]
    summary_digest: str


def derive_overall_judgment(
    tool: RiskOfBiasTool, domains: Mapping[str, DomainAssessment]
) -> BiasJudgment:
    """Compute the deterministic Cochrane overall risk-of-bias judgment from domain ratings.

    - **RoB 2**: any ``high`` -> ``high``; else any ``some_concerns`` -> ``some_concerns``;
      else ``low``.
    - **ROBINS-I**: worst-domain order ``critical`` > ``serious`` > ``moderate`` > ``low``;
      if all judged domains are ``low`` and any is ``no_information`` -> ``no_information``.
    """
    judgments = [item.judgment for item in domains.values()]
    if tool == "rob2":
        if "high" in judgments:
            return "high"
        if "some_concerns" in judgments:
            return "some_concerns"
        return "low"
    for severity in ("critical", "serious", "moderate"):
        if severity in judgments:
            return severity
    if "no_information" in judgments:
        return "no_information"
    return "low"


def _summary_digest(
    collection_id: str,
    tool: RiskOfBiasTool,
    studies: Sequence[PaperRiskOfBiasSummary],
) -> str:
    payload = {
        "collection_id": collection_id,
        "tool": tool,
        "studies": [
            {
                "document_id": study.document_id,
                "status": study.status,
                "overall": study.effective_overall,
                "domains": study.effective_domains,
            }
            for study in studies
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class SQLiteRiskOfBias:
    """Durable SQLite store for Cochrane RoB 2 and ROBINS-I appraisals."""

    def __init__(self, database_path: Path, collections: SQLitePaperCollections) -> None:
        self._database_path = database_path
        self._collections = collections
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._database_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS risk_of_bias_assessments (
                    collection_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    domains_json TEXT NOT NULL,
                    derived_overall TEXT NOT NULL,
                    overall TEXT NOT NULL,
                    overall_rationale TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (collection_id, document_id, tool, reviewer)
                );
                CREATE TABLE IF NOT EXISTS risk_of_bias_consensus (
                    collection_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    resolved_by TEXT NOT NULL,
                    domains_json TEXT NOT NULL,
                    derived_overall TEXT NOT NULL,
                    overall TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (collection_id, document_id, tool)
                );
                """
            )

    def _verify_member_and_quotes(
        self,
        collection_id: CollectionId,
        document_id: Identity,
        domains: Mapping[str, DomainAssessment],
    ) -> None:
        collection = self._collections.get(collection_id)
        if document_id not in set(collection.document_ids):
            raise CollectionError(
                "document_not_in_collection",
                f"Paper '{document_id}' is not a member of collection '{collection_id}'.",
                status_code=404,
            )
        quotes = [(key, item.quote) for key, item in domains.items() if item.quote is not None]
        if not quotes:
            return
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT title, text FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            corpus = ""
            if row is not None:
                corpus = f"{row['title'] or ''}\n{row['text'] or ''}"
            else:
                chunk_rows = conn.execute(
                    "SELECT text FROM chunks WHERE document_id = ? ORDER BY chunk_id ASC",
                    (document_id,),
                ).fetchall()
                corpus = "\n".join(str(item["text"]) for item in chunk_rows)
        for domain_key, quote in quotes:
            if quote is not None and quote not in corpus:
                raise CollectionError(
                    "quote_not_found",
                    f"Domain '{domain_key}' quote was not found verbatim in stored text for "
                    f"paper '{document_id}'.",
                    status_code=422,
                )

    def record_assessment(
        self,
        collection_id: CollectionId,
        document_id: Identity,
        payload: AssessmentInput,
    ) -> RiskOfBiasRecord:
        """Persist or update one reviewer's risk-of-bias appraisal for a study."""
        self._verify_member_and_quotes(collection_id, document_id, payload.domains)
        derived = derive_overall_judgment(payload.tool, payload.domains)
        overall = payload.overall_override or derived
        now = datetime.now(UTC)
        domains_json = json.dumps(
            {k: v.model_dump(mode="json") for k, v in payload.domains.items()},
            sort_keys=True,
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO risk_of_bias_assessments (
                    collection_id, document_id, tool, reviewer,
                    domains_json, derived_overall, overall, overall_rationale, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(collection_id, document_id, tool, reviewer)
                DO UPDATE SET
                    domains_json = excluded.domains_json,
                    derived_overall = excluded.derived_overall,
                    overall = excluded.overall,
                    overall_rationale = excluded.overall_rationale,
                    updated_at = excluded.updated_at
                """,
                (
                    collection_id,
                    document_id,
                    payload.tool,
                    payload.reviewer,
                    domains_json,
                    derived,
                    overall,
                    payload.overall_rationale,
                    now.isoformat(),
                ),
            )
        return RiskOfBiasRecord(
            collection_id=collection_id,
            document_id=document_id,
            tool=payload.tool,
            reviewer=payload.reviewer,
            domains=dict(payload.domains),
            derived_overall=derived,
            overall=overall,
            overall_rationale=payload.overall_rationale,
            updated_at=now,
        )

    def record_consensus(
        self,
        collection_id: CollectionId,
        document_id: Identity,
        payload: ConsensusInput,
    ) -> ConsensusRecord:
        """Persist a consensus risk-of-bias resolution for a study."""
        self._verify_member_and_quotes(collection_id, document_id, payload.domains)
        derived = derive_overall_judgment(payload.tool, payload.domains)
        overall = payload.overall_override or derived
        now = datetime.now(UTC)
        domains_json = json.dumps(
            {k: v.model_dump(mode="json") for k, v in payload.domains.items()},
            sort_keys=True,
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO risk_of_bias_consensus (
                    collection_id, document_id, tool, resolved_by,
                    domains_json, derived_overall, overall, rationale, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(collection_id, document_id, tool)
                DO UPDATE SET
                    resolved_by = excluded.resolved_by,
                    domains_json = excluded.domains_json,
                    derived_overall = excluded.derived_overall,
                    overall = excluded.overall,
                    rationale = excluded.rationale,
                    updated_at = excluded.updated_at
                """,
                (
                    collection_id,
                    document_id,
                    payload.tool,
                    payload.resolved_by,
                    domains_json,
                    derived,
                    overall,
                    payload.rationale,
                    now.isoformat(),
                ),
            )
        return ConsensusRecord(
            collection_id=collection_id,
            document_id=document_id,
            tool=payload.tool,
            resolved_by=payload.resolved_by,
            domains=dict(payload.domains),
            derived_overall=derived,
            overall=overall,
            rationale=payload.rationale,
            updated_at=now,
        )

    def summarize(
        self,
        collection_id: CollectionId,
        *,
        tool: RiskOfBiasTool = "rob2",
    ) -> RiskOfBiasSummary:
        """Build a collection-level Risk-of-Bias summary with distributions and agreement."""
        collection = self._collections.get(collection_id)
        domain_pairs = TOOL_DOMAINS[tool]
        scale = TOOL_JUDGMENTS[tool]
        with closing(self._connect()) as conn:
            titles = {
                str(row["document_id"]): str(row["title"])
                for row in conn.execute("SELECT document_id, title FROM documents").fetchall()
            }
            raw_assessments = conn.execute(
                """
                SELECT collection_id, document_id, tool, reviewer,
                       domains_json, derived_overall, overall, overall_rationale, updated_at
                FROM risk_of_bias_assessments
                WHERE collection_id = ? AND tool = ?
                ORDER BY document_id ASC, reviewer ASC
                """,
                (collection_id, tool),
            ).fetchall()
            raw_consensus = conn.execute(
                """
                SELECT collection_id, document_id, tool, resolved_by,
                       domains_json, derived_overall, overall, rationale, updated_at
                FROM risk_of_bias_consensus
                WHERE collection_id = ? AND tool = ?
                """,
                (collection_id, tool),
            ).fetchall()

        by_doc: dict[str, list[RiskOfBiasRecord]] = {}
        for row in raw_assessments:
            domains = {
                k: DomainAssessment.model_validate(v)
                for k, v in json.loads(str(row["domains_json"])).items()
            }
            record = RiskOfBiasRecord(
                collection_id=str(row["collection_id"]),
                document_id=str(row["document_id"]),
                tool=row["tool"],
                reviewer=str(row["reviewer"]),
                domains=domains,
                derived_overall=row["derived_overall"],
                overall=row["overall"],
                overall_rationale=row["overall_rationale"],
                updated_at=datetime.fromisoformat(str(row["updated_at"])),
            )
            by_doc.setdefault(record.document_id, []).append(record)

        consensus_by_doc: dict[str, ConsensusRecord] = {}
        for row in raw_consensus:
            domains = {
                k: DomainAssessment.model_validate(v)
                for k, v in json.loads(str(row["domains_json"])).items()
            }
            consensus = ConsensusRecord(
                collection_id=str(row["collection_id"]),
                document_id=str(row["document_id"]),
                tool=row["tool"],
                resolved_by=str(row["resolved_by"]),
                domains=domains,
                derived_overall=row["derived_overall"],
                overall=row["overall"],
                rationale=str(row["rationale"]),
                updated_at=datetime.fromisoformat(str(row["updated_at"])),
            )
            consensus_by_doc[consensus.document_id] = consensus

        studies: list[PaperRiskOfBiasSummary] = []
        status_counts: dict[PaperRobStatus, int] = {
            "unassessed": 0,
            "single_reviewer": 0,
            "agreed": 0,
            "conflict": 0,
            "consensus": 0,
        }
        domain_dist: dict[str, dict[str, int]] = {
            key: dict.fromkeys(scale, 0) for key, _ in domain_pairs
        }
        overall_dist: dict[str, int] = dict.fromkeys(scale, 0)
        reviewer_pairs: dict[str, dict[str, BiasJudgment]] = {}

        for doc_id in collection.document_ids:
            records = tuple(by_doc.get(doc_id, ()))
            doc_consensus = consensus_by_doc.get(doc_id)
            for rec in records:
                reviewer_pairs.setdefault(rec.reviewer, {})[doc_id] = rec.overall
            effective_domains: dict[str, BiasJudgment] | None = None
            effective_overall: BiasJudgment | None = None
            status: PaperRobStatus
            if doc_consensus is not None:
                status = "consensus"
                effective_domains = {k: v.judgment for k, v in doc_consensus.domains.items()}
                effective_overall = doc_consensus.overall
            elif not records:
                status = "unassessed"
            elif len(records) == 1:
                status = "single_reviewer"
                effective_domains = {k: v.judgment for k, v in records[0].domains.items()}
                effective_overall = records[0].overall
            else:
                first_map = {k: v.judgment for k, v in records[0].domains.items()}
                if all(
                    {k: v.judgment for k, v in r.domains.items()} == first_map
                    and r.overall == records[0].overall
                    for r in records[1:]
                ):
                    status = "agreed"
                    effective_domains = first_map
                    effective_overall = records[0].overall
                else:
                    status = "conflict"

            status_counts[status] += 1
            if effective_domains is not None and effective_overall is not None:
                for key, _ in domain_pairs:
                    domain_dist[key][effective_domains[key]] += 1
                overall_dist[effective_overall] += 1

            studies.append(
                PaperRiskOfBiasSummary(
                    document_id=doc_id,
                    title=titles.get(doc_id, doc_id),
                    status=status,
                    effective_domains=effective_domains,
                    effective_overall=effective_overall,
                    reviewers=tuple(r.reviewer for r in records),
                    assessments=records,
                    consensus=doc_consensus,
                )
            )

        # Compute exact two-reviewer Cohen's kappa on RoB 2 overall judgments (3-category scale).
        agreement: AgreementStatistics | None = None
        if tool == "rob2" and len(reviewer_pairs) == 2:
            r1_name, r2_name = sorted(reviewer_pairs)
            shared = sorted(set(reviewer_pairs[r1_name]) & set(reviewer_pairs[r2_name]))
            if shared:
                index = {label: pos for pos, label in enumerate(scale)}
                matrix = [[0 for _ in scale] for _ in scale]
                for doc_id in shared:
                    matrix[index[reviewer_pairs[r1_name][doc_id]]][
                        index[reviewer_pairs[r2_name][doc_id]]
                    ] += 1
                agreement = agreement_statistics(scale, matrix)

        assessed_studies = sum(1 for item in studies if item.effective_overall is not None)
        return RiskOfBiasSummary(
            collection_id=collection.collection_id,
            collection_name=collection.name,
            tool=tool,
            domain_labels=dict(domain_pairs),
            judgment_scale=scale,
            total_studies=len(studies),
            assessed_studies=assessed_studies,
            status_counts=status_counts,
            domain_distribution=domain_dist,
            overall_distribution=overall_dist,
            inter_rater_agreement=agreement,
            studies=tuple(studies),
            summary_digest=_summary_digest(collection.collection_id, tool, studies),
        )

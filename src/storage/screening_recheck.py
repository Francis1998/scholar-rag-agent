"""Order existing human exclusions for a second look, without changing any decision."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from retrieval.scope import MAX_DOCUMENT_IDS
from storage.document_catalog import MAX_TITLE_CHARACTERS, Identity
from storage.paper_collections import CollectionId, CollectionName, Revision
from storage.paper_screening import ScreeningCounts, SQLitePaperScreening
from storage.screening_priority import (
    TIE_DECIMALS,
    TOP_TERMS,
    check_priority_size,
    feature_text,
    read_priority_snapshot,
    tfidf_vectors,
    tokenize,
)


class RecheckPaper(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: Identity
    title: str = Field(max_length=MAX_TITLE_CHARACTERS)
    title_truncated: bool
    decision_revision: Revision


class ExclusionItem(RecheckPaper):
    """A current exclusion and its closest positively overlapping current inclusion."""

    similarity: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    match: RecheckPaper | None
    shared_terms: tuple[str, ...] = Field(max_length=TOP_TERMS)


class ExclusionRecheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    collection_id: CollectionId
    collection_name: CollectionName
    collection_revision: Revision
    counts: ScreeningCounts
    method: Literal["tfidf-nearest-include-v1"] = "tfidf-nearest-include-v1"
    comparable_inclusions: int = Field(ge=0, le=MAX_DOCUMENT_IDS)
    items: tuple[ExclusionItem, ...] = Field(max_length=MAX_DOCUMENT_IDS)
    note: str = (
        "Current single-reviewer exclusions only. Text overlap orders a human recheck; "
        "it is not a decision, error probability or stopping rule. Zero means no shared "
        "terms; null means no comparison was possible."
    )


def _compare(
    paper: RecheckPaper,
    vector: dict[str, float],
    inclusions: list[tuple[RecheckPaper, dict[str, float]]],
) -> ExclusionItem:
    match: RecheckPaper | None = None
    score: float | None = None
    shared: dict[str, float] = {}
    if vector and inclusions:
        score = 0.0
        # Unit vectors make the dot product a cosine. ID order breaks positive ties.
        for candidate, other in inclusions:
            products = {term: vector[term] * other[term] for term in vector.keys() & other.keys()}
            similarity = round(math.fsum(products.values()), TIE_DECIMALS)
            if similarity > score:
                score, match, shared = similarity, candidate, products
    terms = sorted(shared, key=lambda term: (-shared[term], term))
    return ExclusionItem(
        **paper.model_dump(), similarity=score, match=match, shared_terms=tuple(terms[:TOP_TERMS])
    )


def recheck_exclusions(
    screening: SQLitePaperScreening, collection_id: str, *, collection_revision: int
) -> ExclusionRecheck:
    """Compare only current single-reviewer include/exclude pairs from one read snapshot."""
    collection, queue, members = read_priority_snapshot(
        screening, collection_id, collection_revision=collection_revision
    )
    papers = {}
    tokens = []
    for member, item in zip(members, queue.items, strict=True):
        if item.status not in ("include", "exclude") or item.review is None:
            continue
        papers[member.document_id] = RecheckPaper(
            document_id=member.document_id,
            title=member.title,
            title_truncated=member.title_truncated,
            decision_revision=item.review.revision,
        )
        tokens.append(tokenize(feature_text(member.title, member.text)))
    vectors = dict(zip(papers, tfidf_vectors(tokens), strict=True))
    inclusions = [
        (papers[key], vectors[key]) for key in sorted(queue.included_document_ids) if vectors[key]
    ]
    items = [
        _compare(papers[item.document_id], vectors[item.document_id], inclusions)
        for item in queue.items
        if item.status == "exclude"
    ]
    # Stable sort preserves collection order for ties and for unscorable records.
    items.sort(
        key=lambda item: item.similarity if item.similarity is not None else -1, reverse=True
    )
    result = ExclusionRecheck(
        collection_id=collection.collection_id,
        collection_name=collection.name,
        collection_revision=collection.revision,
        counts=queue.counts,
        comparable_inclusions=len(inclusions),
        items=tuple(items),
    )
    check_priority_size(result)
    return result

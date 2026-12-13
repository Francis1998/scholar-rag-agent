"""REST API for Cochrane Risk-of-Bias assessments (RoB 2 & ROBINS-I)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from api.collections import COLLECTION_HEADERS, collection_errors
from api.dependencies import AppContainer
from storage.document_catalog import Identity
from storage.paper_collections import CollectionId
from storage.risk_of_bias import (
    AssessmentInput,
    ConsensusInput,
    ConsensusRecord,
    RiskOfBiasRecord,
    RiskOfBiasSummary,
    RiskOfBiasTool,
)
from storage.risk_of_bias_render import RiskOfBiasFormat, export_risk_of_bias

ROB_HEADERS = {**COLLECTION_HEADERS, "Content-Security-Policy": "default-src 'none'; sandbox"}

router = APIRouter(tags=["Risk of Bias (RoB 2 / ROBINS-I)"])


@router.put(
    "/collections/{collection_id}/risk-of-bias/{document_id}",
    response_model=RiskOfBiasRecord,
)
def put_risk_of_bias_assessment(
    request: Request,
    collection_id: CollectionId,
    document_id: Identity,
    payload: AssessmentInput,
) -> RiskOfBiasRecord:
    """Record or update one reviewer's RoB 2 or ROBINS-I appraisal for a collection paper."""
    container: AppContainer = request.app.state.container
    with collection_errors():
        return container.risk_of_bias.record_assessment(collection_id, document_id, payload)


@router.put(
    "/collections/{collection_id}/risk-of-bias/{document_id}/consensus",
    response_model=ConsensusRecord,
)
def put_risk_of_bias_consensus(
    request: Request,
    collection_id: CollectionId,
    document_id: Identity,
    payload: ConsensusInput,
) -> ConsensusRecord:
    """Record a named consensus risk-of-bias judgment for a collection paper."""
    container: AppContainer = request.app.state.container
    with collection_errors():
        return container.risk_of_bias.record_consensus(collection_id, document_id, payload)


@router.get(
    "/collections/{collection_id}/risk-of-bias",
    response_model=RiskOfBiasSummary,
    responses={
        200: {
            "content": {
                "text/csv": {"schema": {"type": "string"}},
                "text/markdown": {"schema": {"type": "string"}},
                "image/svg+xml": {"schema": {"type": "string"}},
            }
        }
    },
)
def get_risk_of_bias_summary(
    request: Request,
    collection_id: CollectionId,
    tool: RiskOfBiasTool = "rob2",
    format: RiskOfBiasFormat = "json",
) -> Response:
    """Export a collection's Risk-of-Bias summary as JSON, robvis CSV, Markdown, or SVG."""
    container: AppContainer = request.app.state.container
    with collection_errors():
        download = export_risk_of_bias(
            container.risk_of_bias,
            collection_id,
            tool=tool,
            format=format,
        )
    return Response(
        content=download.content,
        media_type=download.media_type,
        headers={
            **ROB_HEADERS,
            "Content-Disposition": f'attachment; filename="{download.filename}"',
        },
    )

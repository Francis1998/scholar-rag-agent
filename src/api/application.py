"""Construct an API instance without initializing storage at module import."""

import json
import logging

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from api.annotation_explorer import router as annotation_explorer_router
from api.annotations import router as annotations_router
from api.bibliography import router as bibliography_router
from api.collection_creation import router as collection_creation_router
from api.collection_duplicates import router as collection_duplicates_router
from api.collection_editing import router as collection_editing_router
from api.collection_explorer import router as collection_explorer_router
from api.collections import COLLECTION_HEADERS
from api.collections import router as collections_router
from api.comparisons import router as comparisons_router
from api.corpus_drift import router as corpus_drift_router
from api.data_extraction import router as data_extraction_router
from api.dependencies import create_container
from api.documents import router as documents_router
from api.dual_screening import router as dual_screening_router
from api.dual_screening_explorer import router as dual_screening_explorer_router
from api.evidence import router as evidence_router
from api.explorer import router as explorer_router
from api.extraction_explorer import router as extraction_explorer_router
from api.grade_summary import router as grade_summary_router
from api.meta_analysis import router as meta_analysis_router
from api.notebook_export import router as notebook_export_router
from api.prisma_flow import router as prisma_flow_router
from api.prisma_flow_explorer import router as prisma_flow_explorer_router
from api.reference_import import router as reference_import_router
from api.reference_import_explorer import router as reference_import_explorer_router
from api.research import router as research_router
from api.retrieval import router as retrieval_router
from api.retrieval_explorer import router as retrieval_explorer_router
from api.review_explorer import router as review_explorer_router
from api.review_notebook import router as review_notebook_router
from api.reviews import router as reviews_router
from api.risk_of_bias import router as risk_of_bias_router
from api.routes import router as core_router
from api.run_comparison_explorer import router as run_comparison_explorer_router
from api.run_explorer import router as run_explorer_router
from api.runs import router as runs_router
from api.screening import router as screening_router
from api.screening_explorer import router as screening_explorer_router
from api.screening_priority import router as screening_priority_router
from api.screening_report import router as screening_report_router
from api.screening_stopping import router as screening_stopping_router
from api.screening_stopping_explorer import router as screening_stopping_explorer_router
from api.search import router as search_router
from api.search_strategy import router as search_strategy_router
from api.search_update import router as search_update_router
from api.validation import sanitized_validation_content
from api.worksheet_explorer import router as worksheet_explorer_router
from config import Settings

logger = logging.getLogger(__name__)


async def _evidence_validation_error(request: Request, exc: RequestValidationError) -> Response:
    """Never fail to encode a 422; leave unrelated validation contracts intact."""
    route = request.scope.get("route")
    if isinstance(route, APIRoute) and route.path == "/ingest/text":
        content = sanitized_validation_content(exc)
        if content is not None:
            logger.warning("Text ingestion request validation failed: unserializable_diagnostic")
            return Response(
                content=content,
                status_code=422,
                media_type="application/json",
                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
            )
    if (
        isinstance(route, APIRoute)
        and route.path in ("/query", "/retrieve")
        and isinstance(exc.body, dict)
        and "screened_collection" in exc.body
    ):
        logger.warning("Screened scope validation failed: invalid_screened_collection_scope")
        detail = [{key: error[key] for key in ("loc", "type", "msg")} for error in exc.errors()]
        return Response(
            content=json.dumps({"detail": detail}, ensure_ascii=True),
            status_code=422,
            media_type="application/json",
            headers=COLLECTION_HEADERS,
        )
    if request.url.path == "/documents/context":
        logger.warning("Source context request validation failed: invalid_source_context_request")
        return JSONResponse(
            {
                "detail": {
                    "code": "invalid_source_context_request",
                    "message": "Provide exact Unicode document_id (1-128 characters, no "
                    "surrounding whitespace), chunk_id (1-256 characters), "
                    "and before/after integer counts from 0 to 5.",
                }
            },
            status_code=422,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    errors = exc.errors()
    threshold = any(error["loc"][:2] == ("body", "near_duplicate_threshold") for error in errors)
    detail = [
        {key: error[key] for key in ("loc", "type", "msg")}
        if error["loc"][:2] == ("body", "near_duplicate_threshold")
        else error
        for error in errors
    ]
    # JSON NaN/Infinity or unpaired surrogate escapes in any other field (for example a
    # /query question) cannot be rendered by the default handler; sanitize only those.
    content = sanitized_validation_content(exc, errors=detail)
    if content is not None:
        logger.warning("Request validation failed: unserializable_diagnostic")
        return Response(
            content=content,
            status_code=422,
            media_type="application/json",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    if not threshold:
        return await request_validation_exception_handler(request, exc)
    logger.warning("Evidence request validation failed: near_duplicate_threshold")
    return JSONResponse(
        {"detail": jsonable_encoder(detail)},
        status_code=422,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create an isolated app; omitted settings retain normal environment validation."""
    application = FastAPI(title="Scholar RAG Agent", version="0.1.0")
    application.exception_handler(RequestValidationError)(_evidence_validation_error)
    application.state.container = create_container(settings)
    application.include_router(core_router)
    application.include_router(retrieval_router)
    application.include_router(retrieval_explorer_router)
    application.include_router(documents_router)
    application.include_router(explorer_router)
    application.include_router(run_explorer_router)
    application.include_router(run_comparison_explorer_router)
    application.include_router(review_notebook_router)
    application.include_router(review_explorer_router)
    application.include_router(annotation_explorer_router)
    application.include_router(notebook_export_router)
    application.include_router(worksheet_explorer_router)
    application.include_router(collection_explorer_router)
    application.include_router(collection_creation_router)
    application.include_router(collection_editing_router)
    application.include_router(reference_import_explorer_router)
    application.include_router(screening_explorer_router)
    application.include_router(dual_screening_explorer_router)
    application.include_router(screening_stopping_explorer_router)
    application.include_router(prisma_flow_explorer_router)
    application.include_router(extraction_explorer_router)
    application.include_router(collections_router)
    application.include_router(collection_duplicates_router)
    application.include_router(search_strategy_router)
    application.include_router(reference_import_router)
    application.include_router(search_update_router)
    application.include_router(screening_router)
    application.include_router(screening_report_router)
    application.include_router(prisma_flow_router)
    application.include_router(screening_priority_router)
    application.include_router(screening_stopping_router)
    application.include_router(dual_screening_router)
    application.include_router(data_extraction_router)
    application.include_router(risk_of_bias_router)
    application.include_router(meta_analysis_router)
    application.include_router(grade_summary_router)
    application.include_router(evidence_router)
    application.include_router(bibliography_router)
    application.include_router(runs_router)
    application.include_router(comparisons_router)
    application.include_router(corpus_drift_router)
    application.include_router(research_router)
    application.include_router(search_router)
    application.include_router(reviews_router)
    application.include_router(annotations_router)
    return application

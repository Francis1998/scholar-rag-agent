"""Stateless meta-analysis routes: supplied studies, or a collection's extracted values.

Both routes only compute. Nothing is saved, and no model, network or retrieval is used.
Errors use ``{"detail": {"code", "message"}}`` and never repeat a submitted value.
"""

import json
import logging
from collections.abc import Callable, Coroutine

from fastapi import APIRouter, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from api.collections import COLLECTION_HEADERS, collection_errors
from api.dependencies import AppContainer
from storage.meta_analysis import (
    CollectionMetaAnalysisRequest,
    MetaAnalysisRequest,
    MetaAnalysisResult,
    analyze_collection,
    analyze_studies,
)
from storage.meta_render import MetaAnalysisFormat, export_meta_analysis
from storage.paper_collections import CollectionId

logger = logging.getLogger(__name__)
META_HEADERS = {**COLLECTION_HEADERS, "Content-Security-Policy": "default-src 'none'; sandbox"}
MAX_REPORTED_ERRORS = 20


def _invalid_request(exc: RequestValidationError) -> Response:
    """Say which field is wrong; ``ensure_ascii`` keeps any field name encodable."""
    logger.warning("Meta-analysis failed: invalid_meta_analysis_request")
    errors = [
        {"loc": [str(part)[:80] for part in error["loc"]], "message": error["msg"]}
        for error in exc.errors()[:MAX_REPORTED_ERRORS]
    ]
    detail = {
        "code": "invalid_meta_analysis_request",
        "message": "The request is invalid; nothing was pooled. Events cannot exceed totals, "
        "standard deviations and standard errors must be positive, and every number must be "
        "finite.",
        "errors": errors,
    }
    return Response(
        content=json.dumps({"detail": detail}, ensure_ascii=True),
        status_code=422,
        media_type="application/json",
        headers=COLLECTION_HEADERS,
    )


class _MetaAnalysisRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError as exc:
                return _invalid_request(exc)

        return handler


router = APIRouter(route_class=_MetaAnalysisRoute, tags=["Meta-analysis"])
_DOWNLOADS: dict[int | str, dict[str, object]] = {
    200: {
        "content": {
            "image/svg+xml": {"schema": {"type": "string"}},
            "text/csv": {"schema": {"type": "string"}},
        }
    },
    422: {
        "description": "Invalid numbers, mixed effect measures, an unusable mapping, or a funnel "
        "plot without a pooled result"
    },
}


def _download(result: MetaAnalysisResult, format: MetaAnalysisFormat) -> Response:
    download = export_meta_analysis(result, format)
    return Response(
        content=download.content,
        media_type=download.media_type,
        headers={
            **META_HEADERS,
            "Content-Disposition": f'attachment; filename="{download.filename}"',
        },
    )


@router.post("/meta-analysis", response_model=MetaAnalysisResult, responses=_DOWNLOADS)
def pool_supplied_studies(
    payload: MetaAnalysisRequest, format: MetaAnalysisFormat = "json"
) -> Response:
    """Pool studies given in the request as JSON, an SVG forest or funnel plot, or CSV."""
    with collection_errors():
        result = analyze_studies(payload)
        return _download(result, format)


@router.post(
    "/collections/{collection_id}/meta-analysis",
    response_model=MetaAnalysisResult,
    responses={
        **_DOWNLOADS,
        404: {"description": "Exact collection or extraction form missing"},
        409: {"description": "Revision conflict, blind screening on or invalid saved data"},
        413: {"description": "Too many included papers"},
        503: {"description": "Collection, screening or extraction storage unavailable"},
    },
)
def pool_extracted_studies(
    request: Request,
    collection_id: CollectionId,
    payload: CollectionMetaAnalysisRequest,
    format: MetaAnalysisFormat = "json",
) -> Response:
    """Pool the included papers' final extracted values; every number keeps its quotes."""
    container: AppContainer = request.app.state.container
    with collection_errors():
        result = analyze_collection(container.data_extraction, collection_id, payload)
        return _download(result, format)

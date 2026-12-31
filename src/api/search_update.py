"""Read-only comparison of a re-run search export with a saved collection."""

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from api.collections import COLLECTION_HEADERS, _CollectionRoute, collection_errors
from api.dependencies import AppContainer
from api.reference_import import PREVIEW_REQUEST_BODY, read_preview_request
from ingestion.reference_import import ImportTarget, UploadedFile
from storage.paper_collections import CollectionError
from storage.paper_screening import ScreeningDownload
from storage.search_update import (
    SEARCH_UPDATE_FORMATS,
    SearchUpdateFormat,
    SearchUpdateReport,
    compare_search_update,
    export_search_update,
)

router = APIRouter(prefix="/collections", tags=["search update"], route_class=_CollectionRoute)


def _output(request: Request) -> SearchUpdateFormat:
    values = request.query_params.multi_items()
    chosen = values[0][1] if len(values) == 1 and values[0][0] == "output" else ""
    for known in SEARCH_UPDATE_FORMATS:
        if chosen == known or not values:
            return known
    raise CollectionError(
        "invalid_search_update",
        "The only query parameter is output: json (default), markdown or csv.",
        422,
    )


@router.post(
    "/search-updates/preview",
    response_model=SearchUpdateReport,
    responses={
        200: {
            "content": {
                "text/markdown": {"schema": {"type": "string"}},
                "text/csv": {"schema": {"type": "string"}},
            }
        },
        404: {"description": "Unknown collection"},
        409: {"description": "Stale collection revision or invalid saved data"},
        413: {"description": "Request, file, record count or import history exceeds a bound"},
        415: {"description": "Body is neither multipart/form-data nor application/json"},
        422: {"description": "Invalid target, file, format, encoding or output"},
        503: {"description": "Import, collection or screening storage unavailable"},
    },
    openapi_extra=PREVIEW_REQUEST_BODY,
)
async def preview_search_update(request: Request) -> Response:
    """Compare the import preview's own body with a collection; stores and changes nothing."""
    container: AppContainer = request.app.state.container

    def compare(files: list[UploadedFile], target: ImportTarget) -> ScreeningDownload:
        report = compare_search_update(container.paper_screening, files, target)
        return export_search_update(report, output)

    with collection_errors():
        output = _output(request)
        files, target = await read_preview_request(request)
        download = await run_in_threadpool(compare, files, target)
    return Response(
        content=download.content,
        media_type=download.media_type,
        headers={
            **COLLECTION_HEADERS,
            "Content-Disposition": f'attachment; filename="{download.filename}"',
        },
    )

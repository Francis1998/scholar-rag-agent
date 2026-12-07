"""Bounded GET-only PRISMA 2020 flow downloads using the collection error contract."""

import logging
from collections.abc import Callable, Coroutine
from typing import Annotated
from urllib.parse import unquote_to_bytes

from fastapi import APIRouter, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.types import Receive, Scope, Send

from api.collections import COLLECTION_HEADERS, collection_errors
from api.dependencies import AppContainer
from storage.paper_collections import MAX_REVISION, CollectionId
from storage.prisma_flow import PrismaFlow, parse_overrides
from storage.prisma_render import PrismaFormat, export_prisma_flow

logger = logging.getLogger(__name__)
MAX_QUERY_BYTES = 65_536
PRISMA_HEADERS = {**COLLECTION_HEADERS, "Content-Security-Policy": "default-src 'none'; sandbox"}


def _invalid_request() -> JSONResponse:
    logger.warning("PRISMA flow failed: invalid_prisma_flow_request")
    return JSONResponse(
        {
            "detail": {
                "code": "invalid_prisma_flow_request",
                "message": "Use an exact collection ID, one positive ASCII integer "
                "collection_revision, format json, markdown, svg, mermaid or csv, and at most "
                "one overrides JSON object. Unknown, duplicate, invalid Unicode/NUL and "
                "oversized parameters fail. Nothing was drawn.",
            }
        },
        status_code=422,
        headers=COLLECTION_HEADERS,
    )


class _PrismaRoute(APIRoute):
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.methods is not None and scope["method"] not in self.methods:
            logger.warning("PRISMA flow failed: prisma_flow_method_not_allowed")
            await JSONResponse(
                {
                    "detail": {
                        "code": "prisma_flow_method_not_allowed",
                        "message": "PRISMA flow downloads require GET; nothing was saved.",
                    }
                },
                status_code=405,
                headers={**COLLECTION_HEADERS, "Allow": "GET"},
            )(scope, receive, send)
            return
        await super().handle(scope, receive, send)

    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        handler = super().get_route_handler()

        async def read(request: Request) -> Response:
            try:
                raw = request.scope.get("query_string", b"")
                if len(raw) > MAX_QUERY_BYTES:
                    return _invalid_request()
                for value in (raw, request.scope.get("raw_path", b"")):
                    if "\0" in unquote_to_bytes(value).decode("utf-8"):
                        return _invalid_request()
                if any(
                    key not in {"collection_revision", "format", "overrides"}
                    or len(request.query_params.getlist(key)) != 1
                    for key in request.query_params
                ):
                    return _invalid_request()
                revision = request.query_params.get("collection_revision", "")
                if not revision.isascii() or not revision.isdecimal() or len(revision) > 19:
                    return _invalid_request()
                return await handler(request)
            except (RequestValidationError, UnicodeError):
                return _invalid_request()

        return read


router = APIRouter(route_class=_PrismaRoute, tags=["PRISMA 2020 flow diagram"])


@router.get(
    "/collections/{collection_id}/prisma-flow",
    response_model=PrismaFlow,
    responses={
        200: {
            "content": {
                "text/markdown": {"schema": {"type": "string"}},
                "image/svg+xml": {"schema": {"type": "string"}},
                "text/plain": {"schema": {"type": "string"}},
                "text/csv": {"schema": {"type": "string"}},
            }
        },
        404: {"description": "Exact collection missing"},
        405: {"description": "Downloads require GET"},
        409: {
            "description": "Revision conflict, blind mode on (CSV/full-text counts) or "
            "invalid saved data"
        },
        413: {"description": "Import history or rendering exceeds its bound"},
        422: {"description": "Invalid parameters, overrides or inconsistent overridden counts"},
        503: {"description": "Existing collection, import or screening storage unavailable"},
    },
)
def download_prisma_flow(
    request: Request,
    collection_id: CollectionId,
    collection_revision: Annotated[int, Query(ge=1, le=MAX_REVISION)],
    format: PrismaFormat = "json",
    overrides: Annotated[str | None, Query(max_length=MAX_QUERY_BYTES)] = None,
) -> Response:
    """PRISMA 2020 counts with provenance from saved records; nothing is saved or changed."""
    container: AppContainer = request.app.state.container
    with collection_errors():
        download = export_prisma_flow(
            container.paper_screening,
            collection_id,
            collection_revision=collection_revision,
            format=format,
            overrides=None if overrides is None else parse_overrides(overrides),
        )
    return Response(
        content=download.content,
        media_type=download.media_type,
        headers={
            **PRISMA_HEADERS,
            "Content-Disposition": f'attachment; filename="{download.filename}"',
        },
    )

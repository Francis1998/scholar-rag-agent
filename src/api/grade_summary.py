"""Stateless GRADE route: judgements and effects in, a Summary of Findings table out.

Nothing is saved, and no model, network or retrieval is used. Errors use
``{"detail": {"code", "message"}}`` and never repeat a submitted value.
"""

import json
import logging
from collections.abc import Callable, Coroutine

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.types import Message

from api.collections import COLLECTION_HEADERS, collection_errors
from api.native_forms import FormTooLargeError, read_body
from storage.grade_render import SummaryFormat, export_summary
from storage.grade_summary import (
    MAX_REQUEST_BYTES,
    RepeatedKeyError,
    SummaryOfFindings,
    SummaryOfFindingsRequest,
    summarize_findings,
    unique_keys,
)

logger = logging.getLogger(__name__)
GRADE_HEADERS = {**COLLECTION_HEADERS, "Content-Security-Policy": "default-src 'none'; sandbox"}
MAX_REPORTED_ERRORS = 20


def _refused(errors: list[dict[str, object]]) -> Response:
    """Say what is wrong; ``ensure_ascii`` keeps any field name encodable."""
    logger.warning("Summary of findings failed: invalid_grade_request")
    detail = {
        "code": "invalid_grade_request",
        "message": "The request is invalid; nothing was calculated. Judge all five downgrade "
        "domains, give a reason for every level moved, and leave the certainty out: it is "
        "computed.",
        "errors": errors,
    }
    return Response(
        content=json.dumps({"detail": detail}, ensure_ascii=True),
        status_code=422,
        media_type="application/json",
        headers=COLLECTION_HEADERS,
    )


class _GradeRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                body = await read_body(request, max_bytes=MAX_REQUEST_BYTES)
            except FormTooLargeError:
                raise HTTPException(
                    status_code=413,
                    detail={
                        "code": "grade_request_too_large",
                        "message": "The request is larger than 20 MB; nothing was calculated.",
                    },
                    headers=COLLECTION_HEADERS,
                ) from None
            except ValueError as exc:
                return _refused([{"loc": ["body"], "message": str(exc)}])

            async def replay() -> Message:
                return {"type": "http.request", "body": body, "more_body": False}

            try:
                json.loads(body, object_pairs_hook=unique_keys)
            except RepeatedKeyError as exc:
                return _refused([{"loc": ["body"], "message": str(exc)}])
            except (ValueError, RecursionError):
                pass  # FastAPI reports a body that is not JSON.
            try:
                return await original(Request(request.scope, replay))
            except RequestValidationError as exc:
                return _refused(
                    [
                        {"loc": [str(part)[:80] for part in error["loc"]], "message": error["msg"]}
                        for error in exc.errors()[:MAX_REPORTED_ERRORS]
                    ]
                )

        return handler


router = APIRouter(route_class=_GradeRoute, tags=["GRADE summary of findings"])


@router.post(
    "/grade/summary-of-findings",
    response_model=SummaryOfFindings,
    responses={
        200: {
            "content": {
                "text/markdown": {"schema": {"type": "string"}},
                "text/html": {"schema": {"type": "string"}},
                "text/csv": {"schema": {"type": "string"}},
            }
        },
        413: {"description": "The request is larger than 20 MB"},
        422: {"description": "Missing reasons, impossible numbers or an unusable baseline risk"},
    },
)
def summarize_supplied_outcomes(
    payload: SummaryOfFindingsRequest, format: SummaryFormat = "json"
) -> Response:
    """Rate each outcome from the reviewer's judgements and add absolute effects per 1000."""
    with collection_errors():
        download = export_summary(summarize_findings(payload), format)
    return Response(
        content=download.content,
        media_type=download.media_type,
        headers={
            **GRADE_HEADERS,
            "Content-Disposition": f'attachment; filename="{download.filename}"',
        },
    )

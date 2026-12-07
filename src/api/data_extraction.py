"""JSON routes for structured data extraction: forms, quoted values, suggestions, consensus.

Every route sits under ``/collections/{collection_id}/extraction`` and outside the legacy
``/screening/{document_id:path}`` wildcard. Errors use the collection shape
``{"detail": {"code", "message"}}``; request bodies are never echoed back.
"""

import logging
from collections.abc import Callable, Coroutine
from typing import Annotated
from urllib.parse import unquote_to_bytes

from fastapi import APIRouter, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send

from agent.extraction_suggestions import suggest_values
from api.collections import COLLECTION_HEADERS, collection_errors
from api.dependencies import AppContainer
from llm.schemas import TaskType
from storage.data_extraction import (
    DEFAULT_EVENT_PAGE_SIZE,
    MAX_EVENT_PAGE_SIZE,
    ConsensusResolution,
    ConsensusSubmission,
    EvidenceTable,
    ExpectedRevision,
    ExtractionComparison,
    ExtractionEventPage,
    ExtractionExportFormat,
    ExtractionForm,
    ExtractionFormSubmission,
    ExtractionOverview,
    ExtractionRecordView,
    ExtractionScope,
    ExtractionSource,
    FormVersion,
    RecordSubmission,
    SuggestionReport,
    SuggestionReview,
)
from storage.document_catalog import Identity
from storage.dual_screening import NamedReviewer
from storage.paper_collections import MAX_REVISION, CollectionId

logger = logging.getLogger(__name__)
MAX_QUERY_BYTES = 4_096
PREFIX = "/collections/{collection_id}/extraction"
_QUERY_FIELDS = {
    f"{PREFIX}/form": frozenset({"version"}),
    f"{PREFIX}/sources/{{document_id:path}}": frozenset(),
    f"{PREFIX}/records/{{document_id:path}}": frozenset({"extractor"}),
    f"{PREFIX}/comparisons/{{document_id:path}}": frozenset(),
    f"{PREFIX}/overview": frozenset({"collection_revision"}),
    f"{PREFIX}/evidence-table": frozenset(
        {"collection_revision", "scope", "form_version", "format"}
    ),
    f"{PREFIX}/events": frozenset({"limit", "cursor"}),
}
_INTEGERS = ("version", "collection_revision", "form_version", "limit", "cursor")
# A resource read and written on one path must advertise both methods on 405.
_ALLOWED = {
    f"{PREFIX}/form": "GET, PUT",
    f"{PREFIX}/records/{{document_id:path}}": "GET, PUT",
}
_RESPONSES: dict[int | str, dict[str, object]] = {
    404: {"description": "Exact collection, form version or record missing"},
    405: {"description": "Unsupported method; nothing was recorded"},
    409: {
        "description": "Revision/version/basis conflict, changed source text, blind comparison, "
        "pending suggestions, blind screening or invalid saved data"
    },
    413: {"description": "Record or complete export exceeds its bound; nothing partial"},
    422: {"description": "Invalid form, member, value type, quote/offsets or fields"},
    502: {"description": "Model provider failed or returned no parseable suggestions"},
    503: {"description": "Collection, screening or extraction storage unavailable"},
    504: {"description": "Model provider timed out; nothing was stored"},
}


def _invalid_request() -> JSONResponse:
    logger.warning("Data extraction failed: invalid_extraction_request")
    return JSONResponse(
        {
            "detail": {
                "code": "invalid_extraction_request",
                "message": "Use an exact collection ID and member, positive ASCII integer "
                "revisions/versions, pseudonymous labels of 1-32 lowercase letters, digits, "
                "'.', '_' or '-' ('default' is reserved), and the documented JSON fields. "
                "Unknown, duplicate, mistyped, invalid Unicode/NUL and oversized fields fail; "
                "no input is echoed and nothing was recorded.",
            }
        },
        status_code=422,
        headers=COLLECTION_HEADERS,
    )


class _ExtractionRoute(APIRoute):
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.methods is not None and scope["method"] not in self.methods:
            logger.warning("Data extraction failed: extraction_method_not_allowed")
            allowed = _ALLOWED.get(self.path, ", ".join(sorted(self.methods)))
            await JSONResponse(
                {
                    "detail": {
                        "code": "extraction_method_not_allowed",
                        "message": f"Use {allowed}; nothing was recorded.",
                    }
                },
                status_code=405,
                headers={**COLLECTION_HEADERS, "Allow": allowed},
            )(scope, receive, send)
            return
        await super().handle(scope, receive, send)

    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        handler = super().get_route_handler()
        # Read selectors belong to GET only; a write never accepts query parameters.
        fields = (
            _QUERY_FIELDS.get(self.path, frozenset())
            if "GET" in (self.methods or ())
            else frozenset()
        )

        async def checked(request: Request) -> Response:
            try:
                raw = request.scope.get("query_string", b"")
                if len(raw) > MAX_QUERY_BYTES:
                    return _invalid_request()
                # Exact member IDs may contain NUL (as in the corpus); queries never may.
                if "\0" in unquote_to_bytes(raw).decode("utf-8"):
                    return _invalid_request()
                if any(
                    key not in fields or len(request.query_params.getlist(key)) != 1
                    for key in request.query_params
                ):
                    return _invalid_request()
                for key in _INTEGERS:
                    value = request.query_params.get(key)
                    if value is not None and (
                        not value.isascii() or not value.isdecimal() or len(value) > 19
                    ):
                        return _invalid_request()
                return await handler(request)
            except (RequestValidationError, UnicodeError):
                return _invalid_request()

        return checked


class SuggestionRequest(BaseModel):
    """Ask the routed model for pending suggestions on your own draft record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractor: NamedReviewer
    form_version: FormVersion
    expected_revision: ExpectedRevision
    task_type: TaskType = Field(default=TaskType.REASONING)


router = APIRouter(route_class=_ExtractionRoute, tags=["Structured data extraction"])
_Revision = Annotated[int, Query(ge=1, le=MAX_REVISION)]


def _container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


@router.get(f"{PREFIX}/form", response_model=ExtractionForm, responses=_RESPONSES)
def read_form(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    version: Annotated[int | None, Query(ge=1, le=MAX_REVISION)] = None,
) -> ExtractionForm:
    """The latest extraction form, or one exact earlier version."""
    with collection_errors():
        result = _container(request).data_extraction.form(collection_id, version=version)
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.put(f"{PREFIX}/form", response_model=ExtractionForm, responses=_RESPONSES)
def save_form(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    payload: ExtractionFormSubmission,
) -> ExtractionForm:
    """Append the next form version; existing records keep the version they used."""
    with collection_errors():
        result = _container(request).data_extraction.save_form(collection_id, payload)
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.get(
    f"{PREFIX}/sources/{{document_id:path}}", response_model=ExtractionSource, responses=_RESPONSES
)
def read_source(
    request: Request, response: Response, collection_id: CollectionId, document_id: Identity
) -> ExtractionSource:
    """The exact stored text and SHA-256 that quotes and offsets are checked against."""
    with collection_errors():
        result = _container(request).data_extraction.source(collection_id, document_id)
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.get(
    f"{PREFIX}/records/{{document_id:path}}",
    response_model=ExtractionRecordView,
    responses=_RESPONSES,
)
def read_record(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    document_id: Identity,
    extractor: Annotated[NamedReviewer, Query()],
) -> ExtractionRecordView:
    """Your own record only; other extractors stay hidden until comparison."""
    with collection_errors():
        result = _container(request).data_extraction.record(
            collection_id, document_id, extractor=extractor
        )
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.put(
    f"{PREFIX}/records/{{document_id:path}}",
    response_model=ExtractionRecordView,
    responses=_RESPONSES,
)
def save_record(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    document_id: Identity,
    payload: RecordSubmission,
) -> ExtractionRecordView:
    """Create or replace your confirmed values; every quote is verified before saving."""
    with collection_errors():
        result = _container(request).data_extraction.save_record(
            collection_id, document_id, payload
        )
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.post(
    f"{PREFIX}/suggestions/{{document_id:path}}",
    response_model=SuggestionReport,
    responses=_RESPONSES,
)
async def request_suggestions(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    document_id: Identity,
    payload: SuggestionRequest,
) -> SuggestionReport:
    """Ask the routed model; keep only verified quotes as pending suggestions."""
    container = _container(request)
    with collection_errors():
        result = await suggest_values(
            container.data_extraction,
            container.llm,
            collection_id,
            document_id,
            extractor=payload.extractor,
            form_version=payload.form_version,
            expected_revision=payload.expected_revision,
            task_type=payload.task_type,
        )
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.post(
    f"{PREFIX}/suggestion-reviews/{{document_id:path}}",
    response_model=ExtractionRecordView,
    responses=_RESPONSES,
)
def review_suggestions(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    document_id: Identity,
    payload: SuggestionReview,
) -> ExtractionRecordView:
    """Accept (with provenance) or reject pending model suggestions by field key."""
    with collection_errors():
        result = _container(request).data_extraction.review_suggestions(
            collection_id, document_id, payload
        )
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.get(
    f"{PREFIX}/comparisons/{{document_id:path}}",
    response_model=ExtractionComparison,
    responses=_RESPONSES,
)
def read_comparison(
    request: Request, response: Response, collection_id: CollectionId, document_id: Identity
) -> ExtractionComparison:
    """Field-by-field agreement once every started record for the paper is complete."""
    with collection_errors():
        result = _container(request).data_extraction.comparison(collection_id, document_id)
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.put(
    f"{PREFIX}/consensus/{{document_id:path}}",
    response_model=ConsensusResolution,
    responses=_RESPONSES,
)
def resolve_consensus(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    document_id: Identity,
    payload: ConsensusSubmission,
) -> ConsensusResolution:
    """Record a named reviewer's consensus for every disagreeing field."""
    with collection_errors():
        result = _container(request).data_extraction.resolve(collection_id, document_id, payload)
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.get(f"{PREFIX}/overview", response_model=ExtractionOverview, responses=_RESPONSES)
def read_overview(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    collection_revision: _Revision,
) -> ExtractionOverview:
    """Every member's inclusion and extraction progress, without anyone's values."""
    with collection_errors():
        result = _container(request).data_extraction.overview(
            collection_id, collection_revision=collection_revision
        )
    response.headers.update(COLLECTION_HEADERS)
    return result


@router.get(
    f"{PREFIX}/evidence-table",
    response_model=EvidenceTable,
    responses={**_RESPONSES, 200: {"content": {"text/csv": {"schema": {"type": "string"}}}}},
)
def evidence_table(
    request: Request,
    collection_id: CollectionId,
    collection_revision: _Revision,
    scope: ExtractionScope = "included",
    form_version: Annotated[int | None, Query(ge=1, le=MAX_REVISION)] = None,
    format: ExtractionExportFormat = "json",
) -> Response:
    """Download one row per included paper (or every member) as JSON or safe CSV."""
    with collection_errors():
        download = _container(request).data_extraction.export_evidence_table(
            collection_id,
            collection_revision=collection_revision,
            scope=scope,
            form_version=form_version,
            format=format,
        )
    return Response(
        content=download.content,
        media_type=download.media_type,
        headers={
            **COLLECTION_HEADERS,
            "Content-Disposition": f'attachment; filename="{download.filename}"',
        },
    )


@router.get(f"{PREFIX}/events", response_model=ExtractionEventPage, responses=_RESPONSES)
def read_events(
    request: Request,
    response: Response,
    collection_id: CollectionId,
    limit: Annotated[int, Query(ge=1, le=MAX_EVENT_PAGE_SIZE)] = DEFAULT_EVENT_PAGE_SIZE,
    cursor: Annotated[int | None, Query(ge=1, le=MAX_REVISION)] = None,
) -> ExtractionEventPage:
    """Newest-first audit entries (who changed what), never values or quotes."""
    with collection_errors():
        result = _container(request).data_extraction.events(
            collection_id, limit=limit, cursor=cursor
        )
    response.headers.update(COLLECTION_HEADERS)
    return result

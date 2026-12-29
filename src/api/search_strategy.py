"""Check and translate a PubMed search strategy; the query is neither stored nor logged."""

import logging

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from api.collections import COLLECTION_HEADERS
from api.native_forms import FormTooLargeError, read_body
from ingestion.search_strategy import MAX_QUERY_CHARACTERS, StrategyReport, check_search_strategy

logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 262_144


class SearchStrategyRequest(BaseModel):
    """One PubMed query, exactly as it would be typed into the PubMed search box."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARACTERS)


def _error(status_code: int, code: str, message: str) -> HTTPException:
    logger.warning("Search strategy check failed: %s", code)
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message},
        headers=COLLECTION_HEADERS,
    )


router = APIRouter(tags=["search strategy"])


@router.post(
    "/search-strategy/check",
    response_model=StrategyReport,
    responses={
        413: {"description": f"The body is larger than {MAX_BODY_BYTES} bytes"},
        422: {"description": "The body is not JSON with one query of a permitted length"},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": SearchStrategyRequest.model_json_schema()}},
        }
    },
)
async def check_strategy(request: Request, response: Response) -> StrategyReport:
    """Lint a PubMed query and translate it; lint errors are a 200 with ``ok`` false."""
    try:
        payload = SearchStrategyRequest.model_validate_json(
            await read_body(request, max_bytes=MAX_BODY_BYTES)
        )
    except FormTooLargeError as exc:
        raise _error(
            413, "search_strategy_too_large", f"The body is larger than {MAX_BODY_BYTES} bytes."
        ) from exc
    except (ValidationError, ValueError) as exc:
        raise _error(
            422,
            "invalid_search_strategy_request",
            f'Send JSON such as {{"query": "asthma[tiab]"}} with 1-{MAX_QUERY_CHARACTERS} '
            "characters and no other field.",
        ) from exc
    report = await run_in_threadpool(check_search_strategy, payload.query)
    response.headers.update(COLLECTION_HEADERS)
    return report

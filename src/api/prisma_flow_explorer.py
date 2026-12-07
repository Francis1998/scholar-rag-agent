"""Read-only browser page for a collection's PRISMA 2020 flow diagram; nothing is saved."""

import sqlite3
from collections.abc import Iterator
from typing import Annotated, Self

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from api.collection_explorer import _ERRORS
from api.dependencies import AppContainer
from api.explorer import (
    _collection_link,
    _CollectionReturn,
    _CollectionReturnToken,
    _decode_collection_return,
    _error,
    _escaped,
    _identity,
    _link,
    _literal,
    _page,
    _PageTooLargeError,
    _UnrepresentableTextError,
    _url,
)
from api.native_forms import FormTooLargeError, parse_fields, read_body, unsigned_decimal
from storage.paper_collections import CollectionError, CollectionId, Revision
from storage.prisma_flow import (
    OVERRIDES_HELP,
    PrismaCount,
    PrismaFlow,
    build_prisma_flow,
    parse_overrides,
    read_prisma_inputs,
)
from storage.prisma_render import RELATIONS, display_text, render_svg

PATH = "/explore/prisma-flow"
MAX_QUERY_BYTES = 65_536
MAX_OVERRIDES_CHARACTERS = 16_384
_BASIS = {
    "recorded": "recorded",
    "derived": "derived \u2020",
    "user_supplied": "user-supplied \u2021",
    "withheld": "withheld (blind mode)",
}
_EXAMPLE = (
    '{"reports_not_retrieved": 0, "reports_excluded": [{"reason": "Wrong outcome", "count": 1}]}'
)


class _PrismaOpen(BaseModel):
    """One exact collection revision plus an optional overrides JSON object from a GET form."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_id: CollectionId
    collection_revision: Annotated[Revision, BeforeValidator(unsigned_decimal)]
    collection_return: _CollectionReturnToken | None = None
    overrides: str = Field(default="", max_length=MAX_OVERRIDES_CHARACTERS)

    @model_validator(mode="after")
    def matching_return(self) -> Self:
        if self.collection_return is not None:
            navigation = _decode_collection_return(self.collection_return)
            if (
                navigation.collection_id != self.collection_id
                or navigation.collection_revision != self.collection_revision
            ):
                raise ValueError("Return state must match this exact collection revision.")
        return self

    def navigation(self) -> str:
        return (
            self.collection_return
            or _CollectionReturn(
                collection_id=self.collection_id, collection_revision=self.collection_revision
            ).token()
        )


_FAILURES = {
    **_ERRORS,
    "invalid_prisma_flow_request": (
        "Use an exact collection_id, a positive integer collection_revision, the collection "
        "return state from its page and at most one overrides JSON object of up to 16384 "
        "characters. Unknown or duplicate fields, malformed encoding and GET bodies are "
        "rejected. Nothing was drawn or saved."
    ),
    "prisma_flow_request_too_large": "The URL exceeds 65536 bytes. Nothing was drawn.",
    "prisma_flow_method": "The PRISMA flow page is read with GET. Nothing was saved.",
    "invalid_reference_import_record": (
        "A saved import record is invalid or inconsistent. Nothing was drawn or repaired."
    ),
    "screening_blind_mode_on": (
        "Blind mode is on, so screening outcomes are withheld and full-text counts cannot be "
        "checked against them. Remove those overrides or turn blind mode off through the "
        "screening protocol."
    ),
    "invalid_prisma_inputs": (
        "Saved screening data could not be read consistently. Nothing was drawn or repaired."
    ),
    "prisma_import_history_too_large": "Saved import records exceed the bounds for one diagram.",
    "prisma_screening_incomplete": (
        "The PRISMA2020 CSV needs complete screening; use the other formats meanwhile."
    ),
    "prisma_flow_too_large": "The complete rendering exceeds its byte limit.",
    "html_page_too_large": "The complete escaped page exceeds 1 MiB. No partial page is shown.",
    "html_text_not_representable": (
        "Saved text cannot be displayed faithfully as UTF-8 HTML. Use the JSON download."
    ),
}
# These messages are fixed text plus counts; they never echo submitted or saved text.
_DETAILED = {"invalid_prisma_overrides", "prisma_overrides_inconsistent"}
# Failures caused by the overrides themselves; only these offer a redraw without them.
_OVERRIDE_FAILURES = {*_DETAILED, "screening_blind_mode_on"}


def _failure(
    status: int, code: str, root_path: str, detail: str = "", retry: str | None = None
) -> HTMLResponse:
    navigation = _link(
        "back-to-collections", root_path + "/explore/collections", "Reopen a saved collection"
    )
    if retry is not None and code in _OVERRIDE_FAILURES:
        navigation = (
            _link("prisma-without-overrides", retry, "Open the diagram without overrides")
            + " "
            + navigation
        )
    return _error(
        status,
        code,
        "PRISMA flow diagram unavailable",
        _escaped(detail)
        if code in _DETAILED and detail
        else _FAILURES.get(code, "The diagram could not be drawn. No success is reported."),
        navigation=f"<p>{navigation}</p>",
        collections=True,
    )


class _PrismaExplorerRoute(APIRoute):
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.methods is not None and scope["method"] not in self.methods:
            root_path = scope.get("root_path", "").rstrip("/")
            response = _failure(405, "prisma_flow_method", root_path)
            response.headers["Allow"] = "GET"
            await response(scope, receive, send)
            return
        await super().handle(scope, receive, send)


def _provenance(count: PrismaCount) -> str:
    provenance = count.provenance
    parts = []
    if provenance.import_ids:
        parts.append(f"{len(provenance.import_ids)} import record(s)")
    if provenance.document_ids:
        parts.append(f"{len(provenance.document_ids)} member ID(s)")
    if provenance.decisions:
        parts.append(f"{len(provenance.decisions)} saved decision(s)")
    if count.replaced_count is not None:
        parts.append(f"replaces {count.replaced_count}")
    return "; ".join(parts) or "none"


def _rows(flow: PrismaFlow) -> Iterator[str]:
    boxes = (
        ("Records identified", flow.identified),
        ("Duplicate records removed", flow.duplicates_removed),
        ("Records marked as ineligible by automation tools", flow.automation_excluded),
        ("Records removed for other reasons", flow.other_removed),
        ("Records screened", flow.records_screened),
        ("Records excluded", flow.records_excluded),
        ("Records awaiting a screening decision", flow.records_awaiting),
        ("Reports sought for retrieval", flow.reports_sought),
        ("Reports not retrieved", flow.reports_not_retrieved),
        ("Reports assessed for eligibility", flow.reports_assessed),
        ("Reports excluded", flow.reports_excluded),
        ("Studies included in review", flow.studies_included),
        ("Reports of included studies", flow.reports_included),
    )
    yield (
        '<h2>Box counts and provenance</h2><table id="prisma-boxes"><thead><tr>'
        "<th scope='col'>PRISMA box</th><th scope='col'>n</th><th scope='col'>Basis</th>"
        "<th scope='col'>Provenance (full IDs in JSON)</th></tr></thead><tbody>"
    )
    for label, count in boxes:
        value = "withheld" if count.count is None else str(count.count)
        yield (
            f"<tr><th scope='row'>{label}</th><td>{value}</td><td>{_BASIS[count.basis]}</td>"
            f"<td>{_escaped(_provenance(count))}</td></tr>"
        )
    yield "</tbody></table>"
    yield (
        "<h2>Sources</h2><p>Use a source key under <code>sources</code> to relabel it, mark "
        'it as a register or state its search hit count.</p><table id="prisma-sources">'
        "<thead><tr><th scope='col'>Key</th><th scope='col'>Label</th><th scope='col'>Kind</th>"
        "<th scope='col'>n</th></tr></thead><tbody>"
    )
    for source in flow.sources:
        yield (
            f"<tr><td><code translate='no'>{_escaped(source.key)}</code></td>"
            f"<td dir='auto'>{_escaped(display_text(source.label, 200))}</td>"
            f"<td>{source.kind}</td><td>{source.records}</td></tr>"
        )
    yield "</tbody></table>"


def _form(flow: PrismaFlow, options: _PrismaOpen, root_path: str) -> Iterator[str]:
    current = options.overrides or ""
    yield (
        f'<h2>Supply full-text or pre-import counts</h2><form method="get" '
        f'action="{_escaped(root_path + PATH)}" id="prisma-overrides-form">'
        f'<input type="hidden" name="collection_id" value="{_escaped(flow.collection_id)}">'
        f'<input type="hidden" name="collection_revision" value="{flow.collection_revision}">'
        f'<input type="hidden" name="collection_return" value="{_escaped(options.navigation())}">'
        '<label for="overrides">Overrides (JSON object; leave empty for recorded counts only)'
        "</label>"
        f'<textarea id="overrides" name="overrides" rows="6" maxlength="{MAX_OVERRIDES_CHARACTERS}"'
        f' placeholder="{_escaped(_EXAMPLE)}">{_escaped(current)}</textarea>'
        f"<p class='muted'>{_escaped(OVERRIDES_HELP)} Every supplied count is labelled "
        "user-supplied (\u2021) in all outputs; recorded screening counts cannot be "
        "overridden.</p>"
        '<div class="actions"><button type="submit">Redraw (nothing is saved)</button></div>'
        "</form>"
    )


def _fragments(flow: PrismaFlow, options: _PrismaOpen, root_path: str) -> Iterator[str]:
    navigation = options.navigation()
    yield '<nav aria-label="PRISMA flow navigation">'
    yield _collection_link(navigation, root_path)
    yield "</nav><h2>Downloads with these counts</h2>"
    yield '<nav aria-label="PRISMA flow downloads">'
    for format, label in (
        ("svg", "Standalone SVG"),
        ("markdown", "Markdown tables and Mermaid"),
        ("mermaid", "Mermaid flowchart"),
        ("json", "JSON with full provenance"),
        ("csv", "PRISMA2020 Shiny app CSV"),
    ):
        if format == "csv" and not flow.complete:
            continue
        yield _link(
            f"prisma-download-{format}",
            _url(
                f"{root_path}/collections/{flow.collection_id}/prisma-flow",
                {
                    "collection_revision": flow.collection_revision,
                    "format": format,
                    "overrides": options.overrides.strip() or None,
                },
            ),
            label,
        )
    yield "</nav>"
    yield _literal(flow.collection_name, "collection-name")
    yield _identity(flow.collection_id, "collection-id")
    mode = "single reviewer" if flow.screening_mode == "single_reviewer" else "team"
    status = (
        "screening outcomes withheld: blind mode is on"
        if flow.screening_withheld
        else "screening complete"
        if flow.complete
        else f"screening incomplete: {flow.records_awaiting.count} awaiting a decision"
    )
    yield (
        f"<p>Collection revision: {flow.collection_revision}. Current members: "
        f"{flow.current_members}. Screening: {mode}; {status}.</p>"
        f'<p>Flow data SHA-256: <code id="prisma-flow-sha256">{flow.flow_sha256}</code></p>'
        '<p class="notice" id="prisma-guarantee">Read-only. This page never records, changes '
        "or suggests a decision. Counts come from saved import records, current membership "
        "and resolved human decisions; full-text boxes pass through (\u2020) unless you "
        "supply counts (\u2021).</p>"
    )
    yield f'<figure id="prisma-diagram">{render_svg(flow, standalone=False)}</figure>'
    yield from _rows(flow)
    yield '<h2>Consistency checks</h2><ul id="prisma-checks">'
    for check in flow.checks:
        yield (
            f"<li>{_escaped(check.equation)}: {check.left} {RELATIONS[check.relation]} "
            f"{check.right} "
            f"({'holds' if check.holds else 'fails'})</li>"
        )
    yield '</ul><h2>How these counts were made</h2><ul id="prisma-notes">'
    yield from (f"<li>{_escaped(note)}</li>" for note in flow.notes)
    yield "</ul>"
    yield from _form(flow, options, root_path)


def _prisma_page(container: AppContainer, options: _PrismaOpen, root_path: str) -> HTMLResponse:
    overrides = parse_overrides(options.overrides) if options.overrides.strip() else None
    flow = build_prisma_flow(
        read_prisma_inputs(
            container.paper_screening,
            options.collection_id,
            collection_revision=options.collection_revision,
        ),
        overrides,
    )
    return _page("PRISMA 2020 flow diagram", _fragments(flow, options, root_path), collections=True)


router = APIRouter(route_class=_PrismaExplorerRoute, tags=["PRISMA 2020 flow diagram"])


@router.get(
    PATH,
    response_class=HTMLResponse,
    responses={
        404: {"description": "Exact collection not found"},
        405: {"description": "Only GET is supported; nothing is saved"},
        409: {"description": "Stale revision, blind mode with full-text counts or invalid data"},
        413: {"description": "URL, import history or escaped HTML exceeds its bound"},
        422: {"description": "Invalid collection, revision, return state or overrides"},
        503: {"description": "Existing collection, import or screening storage unavailable"},
    },
)
async def explore_prisma_flow(request: Request) -> Response:
    """Inline SVG, box provenance, checks and an overrides form; read-only."""
    root_path = request.scope.get("root_path", "").rstrip("/")
    options: _PrismaOpen | None = None
    try:
        raw_query = request.scope.get("query_string", b"")
        if len(raw_query) > MAX_QUERY_BYTES:
            raise FormTooLargeError()
        if await read_body(request, max_bytes=MAX_QUERY_BYTES):
            raise ValueError("GET cannot accept a body.")
        options = _PrismaOpen.model_validate(
            parse_fields(raw_query, max_fields=4, max_field_characters=MAX_QUERY_BYTES)
        )
        container: AppContainer = request.app.state.container
        return await run_in_threadpool(_prisma_page, container, options, root_path)
    except CollectionError as exc:
        retry = None
        if options is not None and options.overrides.strip():
            retry = _url(
                root_path + PATH,
                {
                    "collection_id": options.collection_id,
                    "collection_revision": options.collection_revision,
                    "collection_return": options.navigation(),
                },
            )
        return _failure(exc.status_code, exc.code, root_path, str(exc), retry)
    except sqlite3.Error:
        return _failure(503, "screening_storage_unavailable", root_path)
    except FormTooLargeError:
        return _failure(413, "prisma_flow_request_too_large", root_path)
    except _PageTooLargeError:
        return _failure(413, "html_page_too_large", root_path)
    except _UnrepresentableTextError:
        return _failure(409, "html_text_not_representable", root_path)
    except (ValueError, UnicodeError, RecursionError):
        return _failure(422, "invalid_prisma_flow_request", root_path)

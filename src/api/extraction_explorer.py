"""Native, read-only browser pages for data extraction: form, progress, comparisons, table."""

import json
import sqlite3
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from api.collection_explorer import _navigation
from api.data_extraction import PREFIX
from api.dependencies import AppContainer
from api.explorer import (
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
from storage.data_extraction import (
    ExtractedValue,
    ExtractionComparison,
    ExtractionForm,
    ExtractionOverview,
    ExtractionPaperView,
    ExtractionRecordView,
    SuggestedValue,
)
from storage.dual_screening import NamedReviewer
from storage.paper_collections import CollectionError, CollectionId, Revision
from storage.source_context import ContextDocumentIdentity

PATH = "/explore/collections/extraction"
PAPER_PATH = PATH + "/paper"
MAX_QUERY_BYTES = 4_096
MAX_EVENTS = 20
_FAILURES = {
    "extraction_explorer_method": "Use GET; this page never writes.",
    "invalid_extraction_page": (
        "Use exact collection_id and collection_revision (plus document_id and an optional "
        "extractor label for a paper). Unknown or repeated parameters fail; no input is echoed."
    ),
    "extraction_page_too_large": "The URL exceeds 4096 bytes.",
    "extraction_storage_unavailable": "Collection or extraction storage is unavailable.",
    "html_page_too_large": "The complete escaped page exceeds 1 MiB; use the JSON API instead.",
    "html_text_not_representable": (
        "A value cannot be displayed faithfully as UTF-8 HTML; use the JSON API instead."
    ),
}


class _Selection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_id: CollectionId
    collection_revision: Annotated[Revision, BeforeValidator(unsigned_decimal)]
    document_id: ContextDocumentIdentity | None = None
    extractor: NamedReviewer | None = None

    def parameters(self, **changes: str | None) -> dict[str, str | int | None]:
        values: dict[str, str | int | None] = {
            "collection_id": self.collection_id,
            "collection_revision": self.collection_revision,
            "document_id": self.document_id,
            "extractor": self.extractor,
        }
        values.update(changes)
        return values


def _failure(status: int, code: str, root_path: str, message: str | None = None) -> HTMLResponse:
    return _error(
        status,
        code,
        "Data extraction unavailable",
        _escaped(message or _FAILURES.get(code, "The page failed. No success is reported.")),
        navigation=_navigation(None, root_path),
        extraction=True,
    )


class _ExtractionExplorerRoute(APIRoute):
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.methods is not None and scope["method"] not in self.methods:
            response = _failure(
                405, "extraction_explorer_method", scope.get("root_path", "").rstrip("/")
            )
            response.headers["Allow"] = "GET"
            await response(scope, receive, send)
            return
        await super().handle(scope, receive, send)


def _form(form: ExtractionForm | None) -> Iterator[str]:
    if form is None:
        yield (
            '<p class="notice" id="no-form">No extraction form yet. Save one with '
            "PUT /collections/{collection_id}/extraction/form (see the data extraction "
            "guide).</p>"
        )
        return
    yield (
        f'<h2 id="form">Extraction form, version {form.version}</h2>'
        + _literal(form.name, "form-name")
        + f"<p>Created by <code>{_escaped(form.created_by)}</code> at "
        f'<time datetime="{form.created_at.isoformat()}">{form.created_at.isoformat()}</time>; '
        f'complete extractions required per paper: <strong id="required-extractors">'
        f"{form.required_extractors}</strong>.</p><table><thead><tr><th>Key</th><th>Label</th><th>Type</th><th>Required</th>"
        "<th>Unit / options</th><th>Instructions</th></tr></thead><tbody>"
    )
    for field in form.fields:
        detail = field.unit or " | ".join(field.options)
        yield (
            f'<tr class="form-field"><td><code>{_escaped(field.key)}</code></td>'
            f"<td>{_escaped(field.label)}</td><td>{field.type}</td>"
            f"<td>{'yes' if field.required else 'no'}</td><td>{_escaped(detail)}</td>"
            f"<td>{_escaped(field.instructions)}</td></tr>"
        )
    yield "</tbody></table>"


def _overview(overview: ExtractionOverview, root_path: str, events: Iterator[str]) -> Iterator[str]:
    selection = _Selection(
        collection_id=overview.collection_id, collection_revision=overview.collection_revision
    )
    yield _navigation(None, root_path)
    yield _literal(overview.collection_name, "collection-name")
    yield _identity(overview.collection_id, "collection-id")
    yield _link(
        "back-to-collection",
        _url(
            root_path + "/explore/collection",
            {
                "collection_id": overview.collection_id,
                "collection_revision": overview.collection_revision,
            },
        ),
        "Back to this collection",
    )
    yield from _form(overview.form)
    yield "<h2>Extraction status (all members)</h2><dl>"
    for status, count in overview.counts.items():
        yield f'<dt>{status}</dt><dd id="count-{status}">{count}</dd>'
    yield "</dl>"
    if not overview.inclusion_visible:
        yield (
            '<p class="notice" id="inclusion-hidden">Blind screening is on and named '
            "reviewers have decided, so team inclusion stays hidden and no evidence table "
            "is exported.</p>"
        )
    elif overview.form is not None:
        yield '<nav aria-label="Evidence table downloads">'
        for scope in ("included", "all"):
            for fmt in ("csv", "json"):
                yield _link(
                    f"evidence-table-{scope}-{fmt}",
                    _url(
                        root_path
                        + PREFIX.format(collection_id=overview.collection_id)
                        + "/evidence-table",
                        {
                            "collection_revision": overview.collection_revision,
                            "scope": scope,
                            "format": fmt,
                        },
                    ),
                    f"Evidence table ({'included papers' if scope == 'included' else 'all'}"
                    f", {fmt.upper()})",
                )
        yield "</nav>"
    yield "<h2>Papers</h2>"
    for index, paper in enumerate(overview.papers):
        included = "hidden" if paper.included is None else ("yes" if paper.included else "no")
        yield (
            f'<article class="extraction-paper"><h3>{_escaped(paper.title)}</h3>'
            + _identity(paper.document_id, "document-id")
            + f'<p>Included: <strong class="included">{included}</strong>; extraction: '
            f'<strong class="extraction-status">{paper.extraction_status}</strong>; '
            f"consensus: {paper.consensus_status}.</p><ul>"
        )
        for progress in paper.extractors:
            yield (
                f'<li class="extractor-progress"><code>{_escaped(progress.extractor)}</code>: '
                f"{progress.status}, revision {progress.revision}, form version "
                f"{progress.form_version}, {progress.confirmed_values} confirmed, "
                f"{progress.pending_suggestions} pending suggestions"
                + ("" if progress.source_current else ", source text changed")
                + "</li>"
            )
        yield "</ul>"
        yield _link(
            f"open-paper-{index}",
            _url(root_path + PAPER_PATH, selection.parameters(document_id=paper.document_id)),
            "Open this paper's extraction",
        )
        yield "</article>"
    yield "<h2>Recent extraction events</h2>"
    yield from events


def _events(container: AppContainer, collection_id: str) -> list[str]:
    page = container.data_extraction.events(collection_id, limit=MAX_EVENTS)
    if not page.events:
        return ["<p>No extraction events yet.</p>"]
    items = ["<ol>"]
    for event in page.events:
        target = (
            ""
            if event.document_id is None
            else f" on <code>{_escaped(json.dumps(event.document_id, ensure_ascii=True))}</code>"
        )
        items.append(
            f'<li class="extraction-event">#{event.sequence} {event.event_type} by '
            f"<code>{_escaped(event.actor)}</code>{target} at "
            f'<time datetime="{event.created_at.isoformat()}">{event.created_at.isoformat()}'
            "</time></li>"
        )
    items.append("</ol>")
    return items


def _value(key: str, value: ExtractedValue | SuggestedValue | None, css: str) -> Iterator[str]:
    yield f'<div class="{css}"><p><code>{_escaped(key)}</code>: '
    if value is None:
        yield "<em>empty</em></p></div>"
        return
    yield "<strong>not reported</strong>" if value.status == "not_reported" else "reported"
    if isinstance(value, ExtractedValue) and value.origin == "llm_suggestion":
        yield f" (model suggestion accepted by <code>{_escaped(value.accepted_by or '')}</code>)"
    if isinstance(value, SuggestedValue):
        yield f" (pending suggestion from {_escaped(value.provider)})"
    yield "</p>"
    if value.status == "reported":
        # Agreement compares text exactly, so show it literally: whitespace must not collapse.
        shown = value.value if isinstance(value.value, str) else json.dumps(value.value)
        yield _literal(shown, "extracted-value")
    for quote in value.quotes:
        yield f'<p class="quote-span">[{quote.start}:{quote.end}]</p>' + _literal(
            quote.quote, "quote"
        )
    yield "</div>"


def _record(view: ExtractionRecordView) -> Iterator[str]:
    record = view.record
    yield (
        f'<h2 id="own-record">Record of <code>{_escaped(record.extractor)}</code></h2>'
        f"<p>Status {record.status}; revision {record.revision}; form version "
        f"{record.form_version}; source "
        + ("current" if view.source_current else "changed since saving")
        + ".</p>"
    )
    for key, value in record.values.items():
        yield from _value(key, value, "confirmed-value")
    if record.suggestions:
        yield "<h3>Pending model suggestions (not extracted data until accepted)</h3>"
        for key, suggestion in record.suggestions.items():
            yield from _value(key, suggestion, "pending-suggestion")


def _comparison(comparison: ExtractionComparison) -> Iterator[str]:
    yield (
        f'<h2 id="comparison">Comparison: {comparison.agreements} agreements, '
        f"{comparison.disagreements} disagreements</h2>"
        f"<p>Consensus: {comparison.consensus_status}.</p>"
    )
    for field in comparison.fields:
        yield (
            f'<section class="field-{field.agreement}"><h3>{_escaped(field.label)} '
            f"({field.agreement})</h3>"
        )
        for extractor, value in field.values.items():
            yield f"<p>Extractor <code>{_escaped(extractor)}</code>:</p>"
            yield from _value(field.field_key, value, "compared-value")
        yield "</section>"
    if comparison.consensus is not None and comparison.consensus_status == "current":
        consensus = comparison.consensus
        yield (
            f'<h2 id="consensus">Consensus by <code>{_escaped(consensus.resolver)}</code>, '
            f"revision {consensus.revision}</h2>" + _literal(consensus.rationale, "rationale")
        )
        for key in consensus.resolved_fields:
            yield from _value(key, consensus.values.get(key), "consensus-value")


def _paper(view: ExtractionPaperView, selection: _Selection, root_path: str) -> Iterator[str]:
    paper = view.paper
    yield _navigation(None, root_path)
    yield _link(
        "back-to-extraction",
        _url(root_path + PATH, selection.parameters(document_id=None, extractor=None)),
        "Back to the extraction overview",
    )
    yield f"<h2>{_escaped(paper.title)}</h2>"
    yield _identity(paper.document_id, "document-id")
    yield (
        f'<p>Extraction status: <strong class="extraction-status">{paper.extraction_status}'
        "</strong>.</p>"
    )
    stale = [progress.extractor for progress in paper.extractors if not progress.source_current]
    if stale:
        yield (
            '<p class="notice" id="source-changed">The paper\'s stored text changed after '
            "these records were saved: their quotes and offsets refer to the earlier text "
            "(see each record's pinned SHA-256). Extractors: "
            + ", ".join(f"<code>{_escaped(label)}</code>" for label in stale)
            + ". Re-save the records before relying on comparisons or consensus.</p>"
        )
    if view.extractor is not None:
        if view.record is None:
            yield '<p id="no-record">This extractor has no record for this paper.</p>'
        else:
            yield from _record(view.record)
    if view.comparison is not None:
        yield from _comparison(view.comparison)
    elif view.comparison_notice is not None:
        yield f'<p class="notice" id="comparison-hidden">{_escaped(view.comparison_notice)}</p>'


def _load(container: AppContainer, selection: _Selection, root_path: str) -> HTMLResponse:
    if selection.document_id is not None:
        view = container.data_extraction.paper_view(
            selection.collection_id,
            collection_revision=selection.collection_revision,
            document_id=selection.document_id,
            extractor=selection.extractor,
        )
        return _page("Paper data extraction", _paper(view, selection, root_path), extraction=True)
    if selection.extractor is not None:
        raise ValueError("An extractor label needs a document_id.")
    overview = container.data_extraction.overview(
        selection.collection_id, collection_revision=selection.collection_revision
    )
    events = _events(container, selection.collection_id)
    return _page("Data extraction", _overview(overview, root_path, iter(events)), extraction=True)


router = APIRouter(route_class=_ExtractionExplorerRoute, tags=["Native data extraction"])


async def _guarded(request: Request, *, paper: bool) -> Response:
    root_path = request.scope.get("root_path", "").rstrip("/")
    container: AppContainer = request.app.state.container
    try:
        query = request.scope.get("query_string", b"")
        if len(query) > MAX_QUERY_BYTES:
            raise FormTooLargeError()
        if await read_body(request, max_bytes=MAX_QUERY_BYTES):
            raise ValueError("GET cannot accept a body.")
        fields = parse_fields(query, max_fields=4, max_field_characters=256)
        if paper != ("document_id" in fields):
            raise ValueError("The paper page needs document_id; the overview does not.")
        selection = _Selection.model_validate(fields)
        return await run_in_threadpool(_load, container, selection, root_path)
    except CollectionError as exc:
        return _failure(exc.status_code, exc.code, root_path, str(exc))
    except sqlite3.Error:
        return _failure(503, "extraction_storage_unavailable", root_path)
    except FormTooLargeError:
        return _failure(413, "extraction_page_too_large", root_path)
    except _PageTooLargeError:
        return _failure(413, "html_page_too_large", root_path)
    except _UnrepresentableTextError:
        return _failure(409, "html_text_not_representable", root_path)
    except (ValueError, ValidationError, RecursionError):
        return _failure(422, "invalid_extraction_page", root_path)


@router.get(PATH, response_class=HTMLResponse)
async def extraction_overview_page(request: Request) -> Response:
    """Read-only form, per-paper progress, downloads and recent events for one revision."""
    return await _guarded(request, paper=False)


@router.get(PAPER_PATH, response_class=HTMLResponse)
async def extraction_paper_page(request: Request) -> Response:
    """Read-only record of one extractor and the comparison once it is unblinded."""
    return await _guarded(request, paper=True)

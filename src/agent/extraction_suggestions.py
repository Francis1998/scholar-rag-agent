"""Model-suggested extraction values, kept only when every kept quote is verbatim.

The routed model (GPT-6.2 Sol, Claude Opus 5.5, Gemini 4 Neon, Kimi K3.1 Pro or the
offline fake adapter) is asked for JSON answers with quotes copied from the paper. Each
quote is checked against the exact stored text: correct offsets are kept, a quote found
exactly once is kept at that occurrence, and anything else is dropped and reported.
Kept answers are stored as pending suggestions that a named human must accept or reject;
they never complete a record and never enter comparisons or evidence tables on their own.
"""

import asyncio
import json
import logging
from collections.abc import Mapping
from typing import Any

from llm.base import BaseLLMAdapter
from llm.schemas import LLMRequest, TaskType
from storage.data_extraction import (
    MAX_FORM_FIELDS,
    MAX_QUOTE_CHARACTERS,
    MAX_QUOTES_PER_VALUE,
    DroppedSuggestion,
    ExtractionField,
    SourceQuote,
    SQLiteDataExtraction,
    SuggestedValue,
    SuggestionContext,
    SuggestionReport,
    _typed_value,
)
from storage.paper_collections import CollectionError

logger = logging.getLogger(__name__)
MAX_CONTEXT_CHARACTERS = 60_000
MAX_RESPONSE_CHARACTERS = 262_144
# At most one answer per form field, each dropping at most every quote plus itself.
MAX_DROPPED = MAX_FORM_FIELDS * (MAX_QUOTES_PER_VALUE + 1)
SUGGESTION_TIMEOUT_SECONDS = 120.0
_PREVIEW_CHARACTERS = 200


def _field_line(field: ExtractionField) -> str:
    details: list[str] = [field.type]
    if field.unit is not None:
        details.append(f"unit: {field.unit}")
    if field.options:
        details.append("one of: " + " | ".join(field.options))
    line = f'- "{field.key}" ({"; ".join(details)}): {field.label}'
    if field.instructions:
        line += f". Instructions: {field.instructions}"
    return line


def build_request(context: SuggestionContext, task_type: TaskType) -> LLMRequest:
    """Ask for typed JSON answers whose quotes are copied verbatim from the context."""
    fields = "\n".join(_field_line(field) for field in context.form.fields)
    prompt = (
        "You assist a human systematic-review data extractor. The context is the stored text "
        f"of the paper titled {json.dumps(context.title, ensure_ascii=False)}. Answer each "
        "form field below from that text only. Return only one JSON object shaped like "
        '{"values": {"<field key>": {"status": "reported" or "not_reported", '
        '"value": <typed value or null>, "quotes": [{"quote": "<verbatim text>", '
        '"start": <0-based offset>, "end": <exclusive offset>}]}}}. '
        "Copy every quote character for character from the context; never paraphrase, "
        "join or correct it. Offsets count Unicode code points in the context. Use "
        '"not_reported" with value null when the paper does not report a field. '
        "Numbers and integers are JSON numbers, booleans are true or false, dates are "
        "YYYY, YYYY-MM or YYYY-MM-DD and enum values are exactly one listed option.\n"
        f"Fields:\n{fields}"
    )
    return LLMRequest(
        task_type=task_type, prompt=prompt, context=context.text[:MAX_CONTEXT_CHARACTERS]
    )


def _unparseable() -> CollectionError:
    return CollectionError(
        "extraction_suggestion_invalid_output",
        "The routed model returned no usable JSON object of suggestions (at most one answer "
        "per form field); nothing was stored. The offline fake adapter cannot suggest values: "
        "configure a provider.",
        502,
    )


def _answers(text: str) -> Mapping[str, Any]:
    if len(text) > MAX_RESPONSE_CHARACTERS:
        raise _unparseable()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise _unparseable()
    try:
        parsed = json.loads(text[start : end + 1], parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise _unparseable() from exc
    values = parsed.get("values") if isinstance(parsed, dict) else None
    if not isinstance(values, dict) or len(values) > MAX_FORM_FIELDS:
        raise _unparseable()
    return values


def _reject_constant(value: str) -> object:
    raise ValueError(f"Non-finite JSON constant {value} is not a value.")


def _preview(text: str) -> str:
    # Model JSON may escape lone surrogates; reports must stay encodable as UTF-8.
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text if len(text) <= _PREVIEW_CHARACTERS else text[:_PREVIEW_CHARACTERS] + "\u2026"


def _quote(text: str, raw: object) -> tuple[SourceQuote | None, str | None, str]:
    """Return (verified quote, drop reason, quote preview) for one model quote."""
    if not isinstance(raw, dict) or not isinstance(raw.get("quote"), str):
        return None, "quote_not_found", ""
    quote: str = raw["quote"]
    if not 1 <= len(quote) <= MAX_QUOTE_CHARACTERS or "\x00" in quote:
        return None, "quote_not_found", _preview(quote)
    start, end = raw.get("start"), raw.get("end")
    if (
        type(start) is int
        and type(end) is int
        and 0 <= start < end <= len(text)
        and text[start:end] == quote
    ):
        return SourceQuote(start=start, end=end, quote=quote), None, ""
    first = text.find(quote)
    if first < 0:
        return None, "quote_not_found", _preview(quote)
    if text.find(quote, first + 1) >= 0:
        return None, "quote_ambiguous", _preview(quote)
    return SourceQuote(start=first, end=first + len(quote), quote=quote), None, ""


def verify_suggestions(
    context: SuggestionContext, answers: Mapping[str, Any], provider: str, model_name: str | None
) -> tuple[dict[str, SuggestedValue], tuple[DroppedSuggestion, ...]]:
    """Keep typed answers with verified quotes; report every unverifiable part."""
    kept: dict[str, SuggestedValue] = {}
    dropped: list[DroppedSuggestion] = []

    def drop(key: str, reason: str, quote: str | None = None) -> None:
        dropped.append(
            DroppedSuggestion.model_validate(
                {"field_key": _preview(key)[:41], "reason": reason, "quote": quote}
            )
        )

    if len(answers) > MAX_FORM_FIELDS:
        raise _unparseable()
    truncated = len(context.text) > MAX_CONTEXT_CHARACTERS
    for key, raw in answers.items():
        field = context.form.field(key)
        if field is None:
            drop(key, "unknown_field")
            continue
        if key in context.confirmed:
            drop(key, "already_confirmed")
            continue
        if not isinstance(raw, dict) or raw.get("status", "reported") not in (
            "reported",
            "not_reported",
        ):
            drop(key, "invalid_value")
            continue
        status = raw.get("status", "reported")
        value = raw.get("value")
        if status == "not_reported" and value is not None:
            drop(key, "invalid_value")
            continue
        if status == "not_reported" and truncated:
            # The model saw only a prefix, so it cannot attest absence from the whole paper.
            drop(key, "context_truncated")
            continue
        if status == "reported":
            try:
                _typed_value(field, value)
            except CollectionError:
                drop(key, "invalid_value")
                continue
        quotes: list[SourceQuote] = []
        raw_quotes = raw.get("quotes", [])
        if not isinstance(raw_quotes, list) or len(raw_quotes) > MAX_QUOTES_PER_VALUE:
            drop(key, "invalid_value")
            continue
        for item in raw_quotes:
            verified, reason, preview = _quote(context.text, item)
            if verified is None:
                drop(key, reason or "quote_not_found", preview or None)
            elif all(
                (verified.start, verified.end) != (kept_quote.start, kept_quote.end)
                for kept_quote in quotes
            ):
                quotes.append(verified)
        if status == "reported" and not quotes:
            drop(key, "no_verified_quote")
            continue
        kept[key] = SuggestedValue(
            status=status,
            value=value,
            quotes=tuple(quotes),
            provider=provider[:64] or "unknown",
            model_name=None if model_name is None else model_name[:128],
        )
    return kept, tuple(dropped)


async def suggest_values(
    store: SQLiteDataExtraction,
    llm: BaseLLMAdapter,
    collection_id: str,
    document_id: str,
    *,
    extractor: str,
    form_version: int,
    expected_revision: int,
    task_type: TaskType = TaskType.REASONING,
    timeout_seconds: float = SUGGESTION_TIMEOUT_SECONDS,
) -> SuggestionReport:
    """Read, ask the routed model, verify every quote, then store pending suggestions."""
    context = await asyncio.to_thread(
        store.suggestion_context,
        collection_id,
        document_id,
        extractor=extractor,
        form_version=form_version,
        expected_revision=expected_revision,
    )
    request = build_request(context, task_type)
    try:
        response = await asyncio.wait_for(llm.generate(request), timeout=timeout_seconds)
    except TimeoutError as exc:
        logger.warning("Extraction suggestion failed: extraction_suggestion_timeout")
        raise CollectionError(
            "extraction_suggestion_timeout",
            "The routed model did not answer in time; nothing was stored.",
            504,
        ) from exc
    except Exception as exc:
        logger.warning("Extraction suggestion failed: extraction_suggestion_provider_error")
        raise CollectionError(
            "extraction_suggestion_provider_error",
            "The routed model provider failed; nothing was stored.",
            502,
        ) from exc
    provider = response.raw_provider[:64] or "unknown"
    model_name = None if response.model_name is None else response.model_name[:128]
    # Parsing and quote search scan up to the whole paper; keep them off the event loop.
    suggestions, dropped = await asyncio.to_thread(
        _verified, context, response.text, provider, model_name
    )
    return await asyncio.to_thread(
        store.store_suggestions,
        collection_id,
        document_id,
        extractor=extractor,
        context=context,
        suggestions=suggestions,
        dropped=dropped,
        provider=provider,
        model_name=model_name,
        context_characters=len(request.context),
    )


def _verified(
    context: SuggestionContext, text: str, provider: str, model_name: str | None
) -> tuple[dict[str, SuggestedValue], tuple[DroppedSuggestion, ...]]:
    return verify_suggestions(context, _answers(text), provider, model_name)

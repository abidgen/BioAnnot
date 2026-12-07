"""Shared Anthropic structured-output call helper.

Single home for the structured-record call pattern the extractor and merger both
repeat: build a cacheable system block, ask for schema-constrained JSON via
``output_config.format``, log token/cache usage, and return the parsed record.

Why ``output_config.format`` and not forced ``tool_choice``: current-generation
models (``claude-sonnet-5-5``, ``claude-opus-5-5``, ``claude-fable-5-1``,
``claude-mythos-5-1``) return a 400 on ``tool_choice: {"type": "tool"/"any"}`` —
forced tool use is gone on that tier. None of this module's calls execute a
tool anyway; they only ever need a structured record back, which is exactly what
``output_config.format`` is for. Forced-tool-choice + ``strict`` tool schemas are
reserved for a genuine tool-calling surface (the Step 7 conversational CLI),
where the model is actually choosing whether and which tool to invoke.

Why no ``temperature``: no current-generation model accepts it (Sonnet/Haiku 5.5
reject any non-default value; Opus 5.5 removes the parameter outright; as of API
version 2026-10-21, sending it 400s on every model, including older ones). This
module never sends it. Run-to-run reproducibility comes from the pipeline's cache
design, not decoding determinism, which no current model offers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable

import anthropic

from src.aio import loop_local
from src.config import config
from src.models import request_settings
from src.cache.llm_cache import (
    CACHED_USAGE, PLACEHOLDER, current_recorder, current_scope, llm_request_hash,
)

log = logging.getLogger(__name__)

# Bounds concurrent LLM calls process-wide (distinct from a caller's own
# per-gene concurrency limit, e.g. pipeline.py's asyncio.Semaphore(semaphore_limit),
# which bounds concurrent *genes*, not concurrent *calls*). Unblocking the event
# loop (see get_async_client below) makes calls genuinely concurrent, which
# surfaces more 429s than the previous accidentally-serialized behavior; this
# caps how many calls are in flight against the API at once. A module-level
# constant for now — promote to a config field if a caller needs to tune it.
# One semaphore per event loop (src/aio.py explains why a module-level
# instance breaks across asyncio.run() calls). Read MAX_CONCURRENT_CALLS at
# creation so tests can lower it.
MAX_CONCURRENT_CALLS = 8
_call_semaphore = loop_local(lambda: asyncio.Semaphore(MAX_CONCURRENT_CALLS))


# ── Usage accounting at the call boundary (V2 Phase 1C, F1) ──────────────────
#
# Every response the API returns is billed, whether call_tool then returns it
# or raises (refusal, truncation, missing or invalid output). Each one is
# reported here exactly once, as it arrives, to every sink active in the
# current context — so decisions, the broaden_literature extraction, helper
# derivations, refused attempts and fallbacks are all counted by whoever
# subscribes (pipeline.RunStats), with no call site passing usage along.
# Transport failures (429, 5xx, connection errors) return no response and are
# not billed, so they report nothing. A local LLM-cache hit reports a
# ``replay`` entry, which costs $0.
#
# An entry is a dict: ``label``, ``model`` (requested), ``usage`` (the
# response's token counts plus the serving ``model`` and any
# ``fallback_from``; None when the response carried no usage data),
# ``outcome`` ("ok" or the LLMCallError class name) and ``replay``.
#
# Sinks live in a ContextVar so concurrent genes and nested scopes (e.g. a
# per-decision counter inside a run-level total) each see their own calls.
UsageSink = Callable[[dict], None]
_usage_sinks: ContextVar[tuple[UsageSink, ...]] = ContextVar("usage_sinks", default=())


@contextmanager
def usage_sink(callback: UsageSink):
    """Report every billed or replayed call made inside this block to ``callback``."""
    token = _usage_sinks.set(_usage_sinks.get() + (callback,))
    try:
        yield
    finally:
        _usage_sinks.reset(token)


def _report_usage(label: str, model: str, usage: dict | None, outcome: str = "ok",
                  replay: bool = False) -> None:
    entry = {"label": label, "model": model, "usage": usage, "outcome": outcome,
             "replay": replay}
    for sink in _usage_sinks.get():
        sink(entry)


def call_kind(label: str) -> str:
    """The call site of a label: ``decide(GPC2, round 1)`` → ``decide``."""
    return label.split("(", 1)[0].strip() or "unlabelled"


class LLMCallError(RuntimeError):
    """Base class for the distinct, non-transport failure outcomes below.

    Transport/API-level failures (rate limits, connection errors, malformed
    requests) are left to raise the SDK's own typed exceptions
    (``anthropic.RateLimitError``, ``anthropic.APIConnectionError``,
    ``anthropic.BadRequestError``, …) rather than being wrapped here — callers
    should catch those directly, most-specific-first, per the SDK's own guidance.
    """


class RefusalError(LLMCallError):
    """The model declined the request (``stop_reason == "refusal"``).

    HTTP 200, not an exception from the SDK — this module raises it as one so
    a refusal can't be silently treated as a successful call. Carries the
    refusal category/explanation when the API provides them. Per the pipeline's
    deliberate policy (not blind auto-retry): the caller records this as a
    ``"refused"`` evidence status and consults its own retry policy — this
    module does not retry refusals itself.
    """

    def __init__(self, label: str, category: str | None, explanation: str | None):
        self.category = category
        self.explanation = explanation
        super().__init__(
            f"{label}: refused (category={category!r}): {explanation}"
        )


class TruncatedOutputError(LLMCallError):
    """The response hit ``max_tokens`` before completing (``stop_reason ==
    "max_tokens"``). Widen ``max_tokens`` and retry — never trust a partial
    structured record.
    """


class MissingOutputError(LLMCallError):
    """No text block came back in the response content at all."""


class SchemaValidationError(LLMCallError):
    """The returned text failed to parse as JSON.

    ``output_config.format`` constrains generation, so this should be rare; it
    exists as a defensive check, not the primary validation mechanism.
    """

    def __init__(self, label: str, detail: str):
        self.detail = detail
        super().__init__(f"{label}: response was not valid JSON: {detail}")


def get_client() -> anthropic.Anthropic:
    """Construct a synchronous Anthropic client (resolves ANTHROPIC_API_KEY from env).

    Used by the Batch API path (``batch_pipeline.py``), which is itself
    synchronous — kept separate from :func:`get_async_client` deliberately;
    unifying them would break batch mode, which calls this directly.
    """
    return anthropic.Anthropic()


def tool_schema(tools: list[dict], tool_name: str) -> dict:
    """Pull ``tool_name``'s ``input_schema`` out of a ``tools`` list and return it
    as an ``output_config.format`` JSON schema, with ``additionalProperties:
    False`` added to every object node that lacks it — the API requires it on
    nested objects too, not just the root. Shared by :func:`call_tool` and ``batch_pipeline.py``,
    which builds its own raw Batch API request dicts and needs the same
    structured-output schema without going through ``call_tool`` itself.
    """
    tool = next((t for t in tools if t.get("name") == tool_name), None)
    if tool is None:
        raise ValueError(f"No tool named {tool_name!r} in tools")
    return _close_objects(tool.get("input_schema") or {})


def _close_objects(node):
    """Deep-copy ``node``, setting ``additionalProperties: False`` on each object schema."""
    if isinstance(node, list):
        return [_close_objects(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {k: _close_objects(v) for k, v in node.items()}
    if out.get("type") == "object" or "properties" in out:
        out.setdefault("additionalProperties", False)
    return out


def get_async_client() -> anthropic.AsyncAnthropic:
    """Construct an async Anthropic client for :func:`call_tool`'s live path.

    Constructed fresh per call (mirrors :func:`get_client`'s existing
    fresh-per-call convention) rather than cached by running event loop — a
    cached client keyed by ``id(asyncio.get_running_loop())`` risks ``id()``
    reuse once a prior loop is garbage-collected, with no explicit close path.
    ``call_tool`` uses this as an ``async with`` context manager so the
    underlying HTTP connections are released deterministically.
    """
    return anthropic.AsyncAnthropic()


async def call_tool(
    model: str,
    system_prompt: str,
    messages: list[dict],
    tools: list[dict],
    tool_name: str,
    max_tokens: int = 4096,
    label: str = "",
    timeout: float | None = None,
    max_retries: int | None = None,
) -> tuple[dict, dict]:
    """Call Claude for a schema-constrained structured record, with prompt caching.

    ``timeout``/``max_retries`` override the SDK defaults for this call only
    (the default 10-minute timeout × retries can overshoot a wall-clock budget
    by ~30 min); neither changes the output, so neither is in the request hash.

    ``tools``/``tool_name`` name which tool definition's ``input_schema`` to use
    as the ``output_config.format`` JSON schema — no tool is actually declared or
    invoked; this just reuses the existing ``ANNOTATION_TOOL``-shaped definitions
    as the schema source so callers (``extractor.py``, ``merger.py``) don't need
    to change how they call this function. The system prompt is marked
    ``cache_control: ephemeral`` so it's served from the prompt cache across
    calls; no other block needs its own breakpoint now that no ``tools`` list is
    sent in the actual request (the single system-block mark is well under the
    4-breakpoint-per-request limit this module used to risk when every tool
    schema was marked individually).

    Bounded by a process-wide concurrency limiter (:data:`MAX_CONCURRENT_CALLS`)
    — un-blocking the async client (see :func:`get_async_client`) makes calls
    genuinely concurrent, which needs its own cap separate from any caller's
    per-gene concurrency limit.

    Raises, as five distinct outcomes rather than one generic failure path:
    :class:`RefusalError`, :class:`TruncatedOutputError`,
    :class:`MissingOutputError`, :class:`SchemaValidationError` (all
    :class:`LLMCallError`), or an ``anthropic.*`` SDK exception for a transport/
    API-level failure (rate limit, connection error, bad request). Returns
    ``(record_dict, usage_dict)`` on success.
    """
    schema = tool_schema(tools, tool_name)
    # Model-dependent request fields (src/models.py): thinking headroom on
    # max_tokens, and effort only where the model accepts it.
    settings = request_settings(model, max_tokens, config.llm_effort,
                                config.thinking_headroom_tokens)

    # Inside an llm_cache_scope (the pipeline's extract/merge stages), serve an
    # identical earlier request from the cache and record new results; outside
    # one (startup derivations, tests) this is a plain API call.
    scope = current_scope()
    transport = {"timeout": timeout, "max_retries": max_retries}
    if scope is None:
        return await _call_with_fallback(model, system_prompt, messages, schema,
                                         settings, label, transport)

    # "effort" enters the request only when sent, so requests that send none
    # keep the hash (and the cached results) they had before it existed.
    request = {"model": model, "system": system_prompt, "messages": messages,
               "schema": schema, "max_tokens": settings["max_tokens"]}
    if settings["effort"]:
        request["effort"] = settings["effort"]
    request_hash = llm_request_hash(request)
    cached = scope.lookup(request_hash)
    if cached is not None:
        log.info("%s: LLM cache hit (%s)", label, request_hash)
        # Name the model that produced the cached answer (it decides the
        # confidence gate). Entries stored before the model was recorded, and
        # batch entries, were answered by the requested model.
        stored = cached.get("usage") or {}
        usage = {**CACHED_USAGE, "model": stored.get("model") or model}
        if stored.get("fallback_from"):
            usage["fallback_from"] = stored["fallback_from"]
        _report_usage(label, model, usage, replay=True)
        return cached["result"], usage

    recorder = current_recorder()
    if recorder is not None:
        recorder.add(scope, request_hash, label, dict(request))
        return dict(PLACEHOLDER), dict(CACHED_USAGE)

    scope.check_refusal_budget(request_hash, label)
    try:
        data, usage = await _call_with_fallback(
            model, system_prompt, messages, schema, settings, label, transport,
            on_refusal=lambda exc: scope.log_attempt(request_hash, label, "refused",
                                                     str(exc)))
    except LLMCallError as exc:
        outcome = "refused" if isinstance(exc, RefusalError) else type(exc).__name__
        scope.log_attempt(request_hash, label, outcome, str(exc))
        raise
    scope.log_attempt(request_hash, label, "ok")
    scope.store(request_hash, label, data, usage)
    return data, usage


async def _call_with_fallback(
    model: str, system_prompt: str, messages: list[dict], schema: dict,
    settings: dict, label: str, transport: dict, on_refusal=None,
) -> tuple[dict, dict]:
    """``_call_api`` on ``model``; if it refuses and ``REFUSAL_FALLBACK_MODEL``
    names a different model, resend once there (with that model's own
    settings). The served model is in ``usage["model"]`` and the declining one
    in ``usage["fallback_from"]``. ``on_refusal`` records the first decline
    before the fallback runs; a refusal by the fallback too propagates."""
    try:
        return await _billed_call(model, system_prompt, messages, schema,
                                  settings["max_tokens"], label, settings["effort"],
                                  transport)
    except RefusalError as exc:
        fallback = config.refusal_fallback_model
        if not fallback or fallback == model:
            raise
        if on_refusal is not None:
            on_refusal(exc)
        log.warning("%s: %s declined (category=%s); retrying on fallback model %s",
                    label, model, exc.category, fallback)
        fb = request_settings(fallback, settings["base_max_tokens"], config.llm_effort,
                              config.thinking_headroom_tokens)
        return await _billed_call(fallback, system_prompt, messages, schema,
                                  fb["max_tokens"], f"{label}[fallback]", fb["effort"],
                                  transport, fallback_from=model)


async def _billed_call(
    model: str, system_prompt: str, messages: list[dict], schema: dict, max_tokens: int,
    label: str, effort: str, transport: dict, fallback_from: str = "",
) -> tuple[dict, dict]:
    """``_call_api``, reporting the response's usage whether it succeeds or
    raises one of the LLMCallError outcomes (all of which were billed)."""
    try:
        data, usage = await _call_api(model, system_prompt, messages, schema, max_tokens,
                                      label, effort=effort, **transport)
    except LLMCallError as exc:
        usage = getattr(exc, "usage", None)
        if usage is not None and fallback_from:
            usage = {**usage, "fallback_from": fallback_from}
        _report_usage(label, model, usage, outcome=type(exc).__name__)
        raise
    if fallback_from:
        usage["fallback_from"] = fallback_from
    _report_usage(label, model, usage if _has_usage(usage) else None)
    return data, usage


def _has_usage(usage: dict | None) -> bool:
    return bool(usage) and ("input_tokens" in usage or "output_tokens" in usage)


def _billed(exc: LLMCallError, usage: dict | None) -> LLMCallError:
    """Attach the (billed) response usage to an outcome exception."""
    exc.usage = usage
    return exc


async def _call_api(
    model: str,
    system_prompt: str,
    messages: list[dict],
    schema: dict,
    max_tokens: int,
    label: str,
    effort: str = "",
    timeout: float | None = None,
    max_retries: int | None = None,
) -> tuple[dict, dict]:
    """One structured-output Messages call; raises the five distinct outcomes."""
    overrides = {k: v for k, v in (("timeout", timeout), ("max_retries", max_retries))
                 if v is not None}
    async with _call_semaphore():
        async with get_async_client() as client:
            api = client.with_options(**overrides) if overrides else client
            response = await api.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }],
                output_config={
                    "format": {
                        "type": "json_schema",
                        "schema": schema,
                    },
                    **({"effort": effort} if effort else {}),
                },
                messages=messages,
            )

    usage = getattr(response, "usage", None)
    served_by = getattr(response, "model", None) or model
    if usage is None:
        # Billed, but the cost can't be calculated: reported as missing, not $0.
        out = None
        log.warning("%s: response carried no usage data stop_reason=%s", label,
                    response.stop_reason)
    else:
        out = {**dict(usage.__dict__), "model": served_by}
        log.info(
            "%s tokens: input=%s output=%s cache_read=%s cache_created=%s stop_reason=%s",
            label,
            usage.input_tokens,
            usage.output_tokens,
            getattr(usage, "cache_read_input_tokens", 0),
            getattr(usage, "cache_creation_input_tokens", 0),
            response.stop_reason,
        )

    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None)
        explanation = getattr(details, "explanation", None)
        log.warning(
            "%s: refused (category=%s): %s", label, category, explanation
        )
        raise _billed(RefusalError(label, category, explanation), out)

    if response.stop_reason == "max_tokens":
        log.warning("%s: truncated at max_tokens=%d", label, max_tokens)
        raise _billed(TruncatedOutputError(
            f"{label}: truncated at max_tokens={max_tokens}"
        ), out)

    text_block = next(
        (b for b in response.content if b.type == "text"), None
    )
    if text_block is None:
        raise _billed(MissingOutputError(
            f"No text block in response for {label}. "
            f"Content types: {[b.type for b in response.content]}"
        ), out)

    try:
        data = json.loads(text_block.text)
    except json.JSONDecodeError as exc:
        raise _billed(SchemaValidationError(label, str(exc)), out) from exc

    return data, out if out is not None else {"model": served_by}

"""Tests for the shared structured-output call helper (src/llm.py).

Covers the Step 0 migration: output_config.format instead of forced
tool_choice, an async (non-blocking) client instead of the old sync one, no
temperature parameter anywhere, a process-wide concurrency limiter, and five
distinct failure outcomes (refusal / truncation / missing output / schema
failure / transport failure) instead of one generic error path.
"""

from __future__ import annotations

import asyncio
import json
import types

import anthropic
import pytest

from src import llm


def _run(coro):
    return asyncio.run(coro)


def _usage():
    return types.SimpleNamespace(
        input_tokens=1, output_tokens=2,
        cache_read_input_tokens=0, cache_creation_input_tokens=0,
    )


def _response(text=None, stop_reason="end_turn", stop_details=None):
    """A stand-in for a Messages response. ``text=None`` means no text block."""
    content = []
    if text is not None:
        content.append(types.SimpleNamespace(type="text", text=text))
    return types.SimpleNamespace(
        content=content, stop_reason=stop_reason,
        stop_details=stop_details, usage=_usage(),
    )


class _FakeAsyncMessages:
    def __init__(self, response=None, error=None, delay: float = 0.0):
        self.calls: list[dict] = []
        self.response = response
        self.error = error
        self.delay = delay
        self.concurrent = 0
        self.max_concurrent = 0

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.error:
                raise self.error
            return self.response or _response(text='{"ok": true}')
        finally:
            self.concurrent -= 1


class _FakeAsyncClient:
    def __init__(self, messages: _FakeAsyncMessages):
        self.messages = messages

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


def _install(monkeypatch, messages: _FakeAsyncMessages):
    monkeypatch.setattr(
        llm, "get_async_client", lambda: _FakeAsyncClient(messages)
    )


TOOLS = [{"name": "t", "input_schema": {"type": "object", "properties": {}}}]


def _call(messages_fake, **overrides):
    kwargs = dict(
        model="m", system_prompt="s", messages=[{"role": "user", "content": "x"}],
        tools=TOOLS, tool_name="t", label="test",
    )
    kwargs.update(overrides)
    return llm.call_tool(**kwargs)


def test_success_returns_parsed_record_and_usage(monkeypatch):
    msgs = _FakeAsyncMessages(response=_response(text='{"ok": true}'))
    _install(monkeypatch, msgs)
    data, usage = _run(_call(msgs))
    assert data == {"ok": True}
    assert usage["input_tokens"] == 1


def test_uses_output_config_not_tool_choice(monkeypatch):
    msgs = _FakeAsyncMessages()
    _install(monkeypatch, msgs)
    _run(_call(msgs))
    sent = msgs.calls[0]
    assert "output_config" in sent
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert "tools" not in sent
    assert "tool_choice" not in sent


def test_never_sends_temperature(monkeypatch):
    msgs = _FakeAsyncMessages()
    _install(monkeypatch, msgs)
    _run(_call(msgs))
    assert "temperature" not in msgs.calls[0]


def test_schema_gets_additional_properties_false(monkeypatch):
    msgs = _FakeAsyncMessages()
    _install(monkeypatch, msgs)
    _run(_call(msgs))
    schema = msgs.calls[0]["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False


def test_system_prompt_carries_cache_control(monkeypatch):
    msgs = _FakeAsyncMessages()
    _install(monkeypatch, msgs)
    _run(_call(msgs))
    system = msgs.calls[0]["system"]
    assert system[0]["cache_control"] == {"type": "ephemeral"}


def test_refusal_raises_distinct_error_not_auto_retried(monkeypatch):
    details = types.SimpleNamespace(category="bio", explanation="declined")
    msgs = _FakeAsyncMessages(
        response=_response(stop_reason="refusal", stop_details=details)
    )
    _install(monkeypatch, msgs)
    with pytest.raises(llm.RefusalError) as exc_info:
        _run(_call(msgs))
    assert exc_info.value.category == "bio"
    assert len(msgs.calls) == 1  # no retry inside this module


def test_truncation_raises_distinct_error(monkeypatch):
    msgs = _FakeAsyncMessages(response=_response(stop_reason="max_tokens"))
    _install(monkeypatch, msgs)
    with pytest.raises(llm.TruncatedOutputError):
        _run(_call(msgs))


def test_missing_text_block_raises_distinct_error(monkeypatch):
    msgs = _FakeAsyncMessages(response=_response(text=None))
    _install(monkeypatch, msgs)
    with pytest.raises(llm.MissingOutputError):
        _run(_call(msgs))


def test_invalid_json_raises_distinct_error(monkeypatch):
    msgs = _FakeAsyncMessages(response=_response(text="not json"))
    _install(monkeypatch, msgs)
    with pytest.raises(llm.SchemaValidationError):
        _run(_call(msgs))


def test_transport_error_propagates_as_sdk_exception(monkeypatch):
    import httpx
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(429, request=request)
    msgs = _FakeAsyncMessages(
        error=anthropic.RateLimitError("rate limited", response=response, body=None)
    )
    _install(monkeypatch, msgs)
    with pytest.raises(anthropic.RateLimitError):
        _run(_call(msgs))


def test_unknown_tool_name_raises_value_error(monkeypatch):
    msgs = _FakeAsyncMessages()
    _install(monkeypatch, msgs)
    with pytest.raises(ValueError):
        _run(_call(msgs, tool_name="does-not-exist"))


def test_concurrent_calls_actually_overlap(monkeypatch):
    """Proves the event loop isn't blocked — the bug the old sync client had."""
    msgs = _FakeAsyncMessages(delay=0.05)
    _install(monkeypatch, msgs)

    async def _two_at_once():
        await asyncio.gather(_call(msgs), _call(msgs))

    _run(_two_at_once())
    assert msgs.max_concurrent >= 2


def test_concurrency_limiter_caps_in_flight_calls(monkeypatch):
    msgs = _FakeAsyncMessages(delay=0.05)
    _install(monkeypatch, msgs)
    monkeypatch.setattr(llm, "MAX_CONCURRENT_CALLS", 2)

    async def _five_at_once():
        await asyncio.gather(*[_call(msgs) for _ in range(5)])

    _run(_five_at_once())
    assert msgs.max_concurrent <= 2


def test_limiter_survives_separate_event_loops(monkeypatch):
    # Regression: a single module-level Semaphore binds to the first loop that
    # contends on it, so a second asyncio.run() (batch mode runs several) used
    # to raise "bound to a different event loop".
    msgs = _FakeAsyncMessages(delay=0.01)
    _install(monkeypatch, msgs)
    monkeypatch.setattr(llm, "MAX_CONCURRENT_CALLS", 1)

    async def _contended():
        await asyncio.gather(_call(msgs), _call(msgs))

    _run(_contended())
    _run(_contended())
    assert len(msgs.calls) == 4


def test_every_call_site_passes_only_accepted_kwargs():
    # Regression: three callers kept passing temperature=0.0 after call_tool
    # dropped it; the TypeError was swallowed by their broad except, silently
    # disabling disease-term, census-tissue and alias expansion on every run.
    import ast
    import inspect
    from pathlib import Path

    accepted = set(inspect.signature(llm.call_tool).parameters)
    root = Path(__file__).resolve().parents[1]
    files = [*root.glob("*.py"), *root.glob("src/**/*.py"), *root.glob("scripts/**/*.py")]
    bad = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "id", getattr(node.func, "attr", None)) == "call_tool"):
                bad += [f"{path.name}:{node.lineno} {kw.arg}"
                        for kw in node.keywords if kw.arg not in accepted]
    assert not bad, bad


def test_get_client_and_get_async_client_are_distinct(monkeypatch):
    monkeypatch.setattr(anthropic, "Anthropic", lambda: "sync-client")
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda: "async-client")
    assert llm.get_client() == "sync-client"
    assert llm.get_async_client() == "async-client"


def test_tool_schema_helper_used_by_batch_pipeline():
    schema = llm.tool_schema(TOOLS, "t")
    assert schema["additionalProperties"] is False

    with pytest.raises(ValueError):
        llm.tool_schema(TOOLS, "missing")


def test_tool_schema_closes_nested_objects():
    # The API 400s unless every object node, not just the root, sets
    # additionalProperties: false (found by the live smoke test).
    from src.extractor import ANNOTATION_TOOL

    schema = llm.tool_schema(ANNOTATION_TOOL, "annotate_target")
    original = json.dumps(ANNOTATION_TOOL)

    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)

    nested = list(objects(schema))
    assert len(nested) > 1
    assert all(o["additionalProperties"] is False for o in nested)
    assert json.dumps(ANNOTATION_TOOL) == original  # source tool left unmutated


def test_timeout_and_retries_apply_per_call_and_stay_out_of_the_hash(monkeypatch):
    seen = {}
    msgs = _FakeAsyncMessages()
    _install(monkeypatch, msgs)
    real = llm.get_async_client

    def wrapped():
        client = real()
        def with_options(**kw):
            seen.update(kw)
            return client
        client.with_options = with_options
        return client
    monkeypatch.setattr(llm, "get_async_client", wrapped)
    _run(llm.call_tool(model="m", system_prompt="s", messages=[{"role": "user",
                       "content": "x"}], tools=TOOLS, tool_name="t",
                       timeout=30.0, max_retries=1))
    assert seen == {"timeout": 30.0, "max_retries": 1}


def test_rate_limiter_spaces_calls():
    from src.aio import RateLimiter

    limiter = RateLimiter(50.0)

    async def go():
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await asyncio.gather(*(limiter.wait() for _ in range(5)))
        return loop.time() - t0
    assert _run(go()) >= 4 / 50.0 * 0.9

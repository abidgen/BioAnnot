"""Tests for the shared tool-use call helper (src/llm.py).

Focus: the temperature-rejection fallback. claude-opus-4-8 returns HTTP 400
"`temperature` is deprecated for this model", which failed every extraction call
in run 20260723_194130 until this path existed.
"""

import asyncio
import types

import anthropic
import pytest

from src import llm


def _run(coro):
    return asyncio.run(coro)


def _response():
    """Minimal stand-in for a Messages response carrying one tool_use block."""
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type="tool_use", input={"ok": True})],
        usage=types.SimpleNamespace(
            input_tokens=1, output_tokens=2,
            cache_read_input_tokens=0, cache_creation_input_tokens=0,
        ),
    )


def _bad_request(message):
    """A real BadRequestError over a synthetic 400 (no network)."""
    import httpx

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, request=request)
    return anthropic.BadRequestError(message, response=response, body=None)


class _FakeMessages:
    def __init__(self, reject_temperature=False, other_error=None):
        self.calls = []
        self.reject_temperature = reject_temperature
        self.other_error = other_error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.other_error:
            raise self.other_error
        if self.reject_temperature and "temperature" in kwargs:
            raise _bad_request("`temperature` is deprecated for this model.")
        return _response()


def _install(monkeypatch, messages):
    monkeypatch.setattr(
        llm, "get_client", lambda: types.SimpleNamespace(messages=messages))


@pytest.fixture(autouse=True)
def _clear_cache():
    llm._TEMPERATURE_UNSUPPORTED.clear()
    yield
    llm._TEMPERATURE_UNSUPPORTED.clear()


def _call(model="m", temperature=0.0):
    return llm.call_tool(
        model=model, system_prompt="s", messages=[{"role": "user", "content": "x"}],
        tools=[{"name": "t", "input_schema": {}}], tool_name="t",
        temperature=temperature,
    )


def test_temperature_forwarded_when_accepted(monkeypatch):
    msgs = _FakeMessages()
    _install(monkeypatch, msgs)
    out, _usage = _run(_call())
    assert out == {"ok": True}
    assert msgs.calls[0]["temperature"] == 0.0
    assert len(msgs.calls) == 1


def test_temperature_omitted_when_none(monkeypatch):
    msgs = _FakeMessages()
    _install(monkeypatch, msgs)
    _run(_call(temperature=None))
    assert "temperature" not in msgs.calls[0]


def test_retries_without_temperature_on_rejection(monkeypatch):
    msgs = _FakeMessages(reject_temperature=True)
    _install(monkeypatch, msgs)
    out, _usage = _run(_call(model="claude-opus-4-8"))
    assert out == {"ok": True}                      # call succeeds, not raises
    assert len(msgs.calls) == 2
    assert "temperature" in msgs.calls[0]
    assert "temperature" not in msgs.calls[1]


def test_rejection_remembered_per_model(monkeypatch):
    # The 400 must be paid once per model, not once per gene.
    msgs = _FakeMessages(reject_temperature=True)
    _install(monkeypatch, msgs)
    _run(_call(model="claude-opus-4-8"))
    _run(_call(model="claude-opus-4-8"))
    assert len(msgs.calls) == 3                     # 2 for the first, 1 for the second
    assert "temperature" not in msgs.calls[2]
    assert "claude-opus-4-8" in llm._TEMPERATURE_UNSUPPORTED


def test_other_model_unaffected_by_rejection(monkeypatch):
    msgs = _FakeMessages(reject_temperature=True)
    _install(monkeypatch, msgs)
    _run(_call(model="claude-opus-4-8"))
    msgs.reject_temperature = False
    _run(_call(model="claude-sonnet-4-6"))
    assert msgs.calls[-1]["temperature"] == 0.0


def test_unrelated_bad_request_still_raises(monkeypatch):
    msgs = _FakeMessages(other_error=_bad_request("max_tokens is too large"))
    _install(monkeypatch, msgs)
    with pytest.raises(anthropic.BadRequestError):
        _run(_call())
    assert len(msgs.calls) == 1                     # no pointless retry

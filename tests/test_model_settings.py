"""Plan Step 0c preparation: per-model request settings, effort, thinking
headroom, refusal fallback, and batch parity — all with a fake client."""

from __future__ import annotations

import asyncio
import types

import pytest

from src import llm, models

TOOLS = [{"name": "t", "input_schema": {"type": "object", "properties": {}}}]


def _usage():
    return types.SimpleNamespace(input_tokens=1, output_tokens=2,
                                 cache_read_input_tokens=0, cache_creation_input_tokens=0)


def _ok(model):
    return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text='{"ok": 1}')],
                                 stop_reason="end_turn", stop_details=None,
                                 usage=_usage(), model=model)


def _refused(model):
    return types.SimpleNamespace(content=[], stop_reason="refusal", usage=_usage(),
                                 stop_details=types.SimpleNamespace(category="bio",
                                                                    explanation="no"),
                                 model=model)


class _Messages:
    """Answers per model: models in ``refusing`` decline, others succeed."""

    def __init__(self, refusing=()):
        self.refusing, self.calls = set(refusing), []

    async def create(self, **kw):
        self.calls.append(kw)
        return (_refused if kw["model"] in self.refusing else _ok)(kw["model"])


class _Client:
    def __init__(self, messages):
        self.messages = messages

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _Scope:
    def __init__(self):
        self.attempts, self.stored = [], []

    def lookup(self, h):
        return None

    def check_refusal_budget(self, h, label):
        pass

    def log_attempt(self, h, label, outcome, detail=""):
        self.attempts.append(outcome)

    def store(self, h, label, data, usage):
        self.stored.append(usage)


@pytest.fixture
def fake(monkeypatch):
    msgs = _Messages()
    monkeypatch.setattr(llm, "get_async_client", lambda: _Client(msgs))
    for k, v in {"llm_effort": "", "thinking_headroom_tokens": 8000,
                 "refusal_fallback_model": ""}.items():
        monkeypatch.setattr(llm.config, k, v)
    return msgs


def _call(model="claude-sonnet-4-6", max_tokens=4096):
    return asyncio.run(llm.call_tool(model=model, system_prompt="s",
                                     messages=[{"role": "user", "content": "x"}],
                                     tools=TOOLS, tool_name="t", max_tokens=max_tokens,
                                     label="t"))


# --- request settings ---------------------------------------------------------

def test_sonnet_46_request_is_unchanged_by_default(fake):
    _call("claude-sonnet-4-6")
    sent = fake.calls[0]
    assert sent["max_tokens"] == 4096
    assert "effort" not in sent["output_config"]


def test_thinking_models_get_headroom(fake):
    _call("claude-sonnet-5-5")
    assert fake.calls[0]["max_tokens"] == 4096 + 8000


def test_effort_sent_only_where_supported(fake, monkeypatch):
    monkeypatch.setattr(llm.config, "llm_effort", "xhigh")
    _call("claude-sonnet-5-5")
    _call("claude-sonnet-4-6")        # 4.6 has no xhigh → dropped, not a 400
    assert fake.calls[0]["output_config"]["effort"] == "xhigh"
    assert "effort" not in fake.calls[1]["output_config"]


def test_usage_names_the_serving_model(fake):
    _, usage = _call("claude-sonnet-5-5")
    assert usage["model"] == "claude-sonnet-5-5"


# --- request hash stability ---------------------------------------------------

def _hashed(monkeypatch, model):
    seen = []
    monkeypatch.setattr(llm, "current_scope", lambda: _Scope())
    monkeypatch.setattr(llm, "llm_request_hash", lambda req: seen.append(req) or "h")
    _call(model)
    return seen[0]


def test_hash_input_for_existing_config_has_no_new_keys(fake, monkeypatch):
    req = _hashed(monkeypatch, "claude-sonnet-4-6")
    assert set(req) == {"model", "system", "messages", "schema", "max_tokens"}
    assert req["max_tokens"] == 4096    # same as before Step 0c → old cache still hits


def test_effort_enters_the_hash_when_sent(fake, monkeypatch):
    monkeypatch.setattr(llm.config, "llm_effort", "low")
    assert _hashed(monkeypatch, "claude-sonnet-5-5")["effort"] == "low"


# --- refusal fallback ---------------------------------------------------------

def test_no_fallback_configured_refusal_propagates(fake):
    fake.refusing = {"claude-sonnet-5-5"}
    with pytest.raises(llm.RefusalError):
        _call("claude-sonnet-5-5")
    assert len(fake.calls) == 1


def test_refusal_falls_back_once_with_the_fallback_models_settings(fake, monkeypatch):
    monkeypatch.setattr(llm.config, "refusal_fallback_model", "claude-sonnet-4-6")
    fake.refusing = {"claude-sonnet-5-5"}
    data, usage = _call("claude-sonnet-5-5")
    assert data == {"ok": 1}
    assert [c["model"] for c in fake.calls] == ["claude-sonnet-5-5", "claude-sonnet-4-6"]
    assert fake.calls[1]["max_tokens"] == 4096          # no thinking headroom on 4.6
    assert usage["model"] == "claude-sonnet-4-6"
    assert usage["fallback_from"] == "claude-sonnet-5-5"


def test_fallback_refusing_too_propagates(fake, monkeypatch):
    monkeypatch.setattr(llm.config, "refusal_fallback_model", "claude-sonnet-4-6")
    fake.refusing = {"claude-sonnet-5-5", "claude-sonnet-4-6"}
    with pytest.raises(llm.RefusalError):
        _call("claude-sonnet-5-5")
    assert len(fake.calls) == 2


def test_cached_path_logs_the_decline_and_stores_the_fallback_answer(fake, monkeypatch):
    scope = _Scope()
    monkeypatch.setattr(llm, "current_scope", lambda: scope)
    monkeypatch.setattr(llm.config, "refusal_fallback_model", "claude-sonnet-4-6")
    fake.refusing = {"claude-sonnet-5-5"}
    _call("claude-sonnet-5-5")
    assert scope.attempts == ["refused", "ok"]
    assert scope.stored[0]["fallback_from"] == "claude-sonnet-5-5"


# --- pricing and batch parity -------------------------------------------------

def test_unknown_model_gets_configured_values():
    assert models.request_settings("claude-x", 100, "low", 8000) == {
        "max_tokens": 100, "effort": "", "base_max_tokens": 100}
    assert models.call_cost("claude-x", {"input_tokens": 1}) is None


def test_batch_request_sends_the_recorded_effort():
    import batch_pipeline
    params = {"model": "claude-sonnet-5-5", "max_tokens": 12096, "system": "s",
              "schema": {}, "messages": [], "effort": "low"}
    sent = batch_pipeline.batch_request("h", params)["params"]
    assert sent["output_config"]["effort"] == "low"
    assert "effort" not in batch_pipeline.batch_request(
        "h", {**params, "effort": ""})["params"]["output_config"]

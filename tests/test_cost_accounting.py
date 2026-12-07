"""Calculated API cost at the shared call boundary (V2 Phase 1C, F1). Fake client only.

The reconciliation test replays the 15 billed calls of Phase 1B (token counts
from the per-call log lines, ``tests/fixtures/phase1_usage.json``) through the
real ``call_tool`` and checks that RunStats' calculated API cost matches the
per-run totals ``docs/experiments/2026-12-phase1/tally_cost.py`` computed from
those log lines — including run B's decision, which the old accounting missed.
"""

from __future__ import annotations

import asyncio
import json
import os as _os
import types
from collections import Counter
from pathlib import Path

import anthropic
import httpx
import pytest

from src import llm, orchestrator
from src.cache.layers import CachePolicy
from src.cache.llm_cache import LLMCacheScope, llm_cache_scope
from src.models import call_cost

_ENV = dict(_os.environ)
import pipeline  # noqa: E402
_os.environ.clear()
_os.environ.update(_ENV)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "phase1_usage.json").read_text())
TOOLS = orchestrator.DECISION_TOOL
TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens",
              "cache_creation_input_tokens")


def _usage(**kw):
    return types.SimpleNamespace(**{k: kw.get(k, 0) for k in TOKEN_KEYS})


def _response(usage=None, stop_reason="end_turn", text='{"sufficient": true, "invoke": [], '
              '"rationale": "x"}', model="claude-sonnet-4-6"):
    content = [types.SimpleNamespace(type="text", text=text)] if text else []
    return types.SimpleNamespace(
        content=content, stop_reason=stop_reason, model=model, usage=usage,
        stop_details=types.SimpleNamespace(category="bio", explanation="declined"))


class _Client:
    """Answers each create() with the next queued response (or raises it)."""

    def __init__(self, queue):
        self.queue = queue
        self.messages = self

    async def create(self, **kw):
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def with_options(self, **kw):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


@pytest.fixture
def queue(monkeypatch):
    q = []
    monkeypatch.setattr(llm, "get_async_client", lambda: _Client(q))
    for k, v in {"llm_effort": "", "thinking_headroom_tokens": 8000,
                 "refusal_fallback_model": ""}.items():
        monkeypatch.setattr(llm.config, k, v)
    return q


def _call(label="decide(G, round 1)", content="state"):
    return llm.call_tool("claude-sonnet-4-6", "sys", [{"role": "user", "content": content}],
                         TOOLS, "decide_next_step", label=label)


# --- reconciliation against the Phase 1 per-call log lines ---

def test_phase1_calculated_cost_reconciles_with_the_log_lines(queue):
    per_run = {}
    for run in FIXTURE["tally_cost_per_run_usd"]:
        stats = pipeline.RunStats()
        calls = [c for c in FIXTURE["calls"] if c["run"] == run]
        queue.extend(_response(_usage(**c)) for c in calls)

        async def go():
            with llm.usage_sink(stats.add_call):
                for c in calls:
                    await _call(c["label"], content=c["label"])
        asyncio.run(go())
        assert stats.llm_calls == len(calls) and stats.cost_incomplete_calls == 0
        per_run[run] = stats.calculated_api_cost_usd
        # tally_cost.py rounded each run to 4 decimals
        assert round(stats.calculated_api_cost_usd, 4) == \
            FIXTURE["tally_cost_per_run_usd"][run], run
    total = sum(per_run.values())
    assert round(total, 4) == FIXTURE["tally_cost_total_usd"] == 0.27
    # independent check: the same sum straight from the fixture's token counts
    direct = sum(call_cost(FIXTURE["model"], c) for c in FIXTURE["calls"])
    assert abs(total - direct) < 1e-12
    # run B's decision and the planted check are now counted (old RunStats: $0)
    assert per_run["run_B"] > 0 and per_run["planted_check"] > 0
    assert per_run["run_C"] == per_run["run_D"] == per_run["run_Cprime"] == 0


def test_cost_is_broken_down_by_call_site(queue):
    stats = pipeline.RunStats()
    queue.extend(_response(_usage(**c)) for c in FIXTURE["calls"])

    async def go():
        with llm.usage_sink(stats.add_call):
            for c in FIXTURE["calls"]:
                await _call(c["label"], content=c["run"] + c["label"])
    asyncio.run(go())
    calls = {k: v["calls"] for k, v in stats.by_kind.items()}
    assert calls == dict(Counter(llm.call_kind(c["label"]) for c in FIXTURE["calls"]))
    assert calls == {"extract_from_text": 10, "merge_annotations": 3, "decide": 2}
    assert abs(sum(v["cost_usd"] for v in stats.by_kind.values())
               - stats.calculated_api_cost_usd) < 1e-12


# --- what counts, and how ---

def test_provider_cache_reads_and_writes_are_priced_at_their_rates(queue):
    stats = pipeline.RunStats()
    queue.append(_response(_usage(cache_read_input_tokens=1_000_000,
                                  cache_creation_input_tokens=1_000_000)))

    async def go():
        with llm.usage_sink(stats.add_call):
            await _call()
    asyncio.run(go())
    assert abs(stats.calculated_api_cost_usd - (0.30 + 3.75)) < 1e-9


def test_local_cache_replay_is_zero_and_not_a_billed_call(queue, tmp_path):
    stats = pipeline.RunStats()
    queue.append(_response(_usage(input_tokens=1000, output_tokens=100)))
    policy = CachePolicy(str(tmp_path))

    async def go():
        with llm.usage_sink(stats.add_call):
            for _ in range(2):
                with llm_cache_scope(LLMCacheScope(policy, "decisions", "G", 2)):
                    await _call()
    asyncio.run(go())
    assert stats.llm_calls == 1 and stats.replayed_calls == 1
    assert abs(stats.calculated_api_cost_usd - (1000 * 3 + 100 * 15) / 1e6) < 1e-12


def test_a_refused_call_is_billed_and_counted(queue):
    stats = pipeline.RunStats()
    queue.append(_response(_usage(input_tokens=1000, output_tokens=10),
                           stop_reason="refusal", text=None))

    async def go():
        with llm.usage_sink(stats.add_call):
            with pytest.raises(llm.RefusalError):
                await _call()
    asyncio.run(go())
    assert stats.llm_calls == 1 and stats.failed_billed_calls == 1
    assert stats.calculated_api_cost_usd > 0


def test_refusal_then_fallback_counts_both_calls(queue, monkeypatch):
    monkeypatch.setattr(llm.config, "refusal_fallback_model", "claude-opus-5-5")
    stats = pipeline.RunStats()
    queue.extend([_response(_usage(input_tokens=1000), stop_reason="refusal", text=None),
                  _response(_usage(input_tokens=1000), model="claude-opus-5-5")])

    async def go():
        with llm.usage_sink(stats.add_call):
            await _call()
    asyncio.run(go())
    assert stats.llm_calls == 2 and stats.fallback_calls == 1
    assert stats.failed_billed_calls == 1
    expected = call_cost("claude-sonnet-4-6", {"input_tokens": 1000}) + \
        call_cost("claude-opus-5-5", {"input_tokens": 1000})
    assert abs(stats.calculated_api_cost_usd - expected) < 1e-12


def test_truncated_and_invalid_outputs_are_billed(queue):
    stats = pipeline.RunStats()
    queue.extend([_response(_usage(input_tokens=10), stop_reason="max_tokens"),
                  _response(_usage(input_tokens=10), text="not json")])

    async def go():
        with llm.usage_sink(stats.add_call):
            with pytest.raises(llm.TruncatedOutputError):
                await _call()
            with pytest.raises(llm.SchemaValidationError):
                await _call()
    asyncio.run(go())
    assert stats.llm_calls == 2 and stats.failed_billed_calls == 2
    assert stats.cost_incomplete_calls == 0


def test_a_response_without_usage_is_missing_not_zero(queue):
    stats = pipeline.RunStats()
    queue.append(_response(usage=None))

    async def go():
        with llm.usage_sink(stats.add_call):
            await _call()
    asyncio.run(go())
    assert stats.llm_calls == 1 and stats.usage_missing_calls == 1
    assert stats.cost_incomplete_calls == 1


def test_a_transport_failure_returns_no_response_and_is_not_billed(queue):
    stats = pipeline.RunStats()
    queue.append(anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")))

    async def go():
        with llm.usage_sink(stats.add_call):
            with pytest.raises(anthropic.APIConnectionError):
                await _call()
    asyncio.run(go())
    assert stats.llm_calls == 0


def test_decisions_and_action_extractions_are_counted(queue, tmp_path, monkeypatch):
    """The two call sites whose usage the orchestrator discards."""
    stats = pipeline.RunStats()
    cfg = types.SimpleNamespace(
        adaptive_policy="llm", adaptive_max_passes=1, adaptive_precheck_confidence=0.85,
        adaptive_call_retries=1, adaptive_call_timeout_s=5, adaptive_judge_model=
        "claude-sonnet-4-6", refusal_max_attempts=2, enable_chembl=False,
        enable_clinical_trials=False, pubmed_extract_limit=20, pubmed_max_results=50,
        extraction_max_words=5000)
    queue.extend([
        _response(_usage(input_tokens=800, output_tokens=150),
                  text='{"sufficient": false, "invoke": [{"action": "broaden_literature", '
                       '"param": "depth=2x"}], "rationale": "r"}'),
        _response(_usage(input_tokens=9000, output_tokens=800), text='{"functions": []}'),
    ])

    async def extract(gene, text, pmids, words):
        return await llm.call_tool("claude-sonnet-4-6", "sys", [{"role": "user",
                                   "content": text}], TOOLS, "decide_next_step",
                                   label=f"extract_from_text({gene})")
    fetchers = {"pubmed": None, "pubmed_text": lambda abstracts, words: "abstract text",
                "extract": extract}
    policy = CachePolicy(str(tmp_path))

    async def fake_snapshot(policy, name, gene, params, fetch, classify):
        # the PubMed snapshot, without the network
        return {"data": {"abstracts": [{}], "pmids": ["12345678"] * 40}}
    monkeypatch.setattr(orchestrator, "fetch_snapshot", fake_snapshot)

    async def go():
        with llm.usage_sink(stats.add_call):
            return await orchestrator.investigate(
                "G", {"confidence": 0.5, "source_count": 1}, {}, cfg, policy,
                orchestrator.RunBudget(16),
                orchestrator.make_action_runner(cfg, policy, fetchers))
    supplement = asyncio.run(go())
    assert supplement["results"]["broaden_literature"]["pmids"] == 40
    assert {k: v["calls"] for k, v in stats.by_kind.items()} == \
        {"decide": 1, "extract_from_text": 1}
    assert stats.calculated_api_cost_usd > 0.03


def test_main_counts_every_call_made_during_the_run(monkeypatch):
    """Helper derivations run inside main()'s sink, before any gene work."""
    seen = {}

    async def fake_run(stats):
        llm._report_usage("disease_terms(neuroblastoma)", "claude-sonnet-4-6",
                          {"input_tokens": 100, "output_tokens": 10})
        llm._report_usage("census_tissue(neuroblastoma)", "claude-sonnet-4-6", None)
        seen["stats"] = stats
    monkeypatch.setattr(pipeline, "_run", fake_run)
    asyncio.run(pipeline.main())
    s = seen["stats"]
    assert s.llm_calls == 2 and s.usage_missing_calls == 1 and s.cost_usd > 0


def test_sinks_are_scoped_to_their_own_task():
    seen = {"a": [], "b": [], "outer": []}

    async def worker(name):
        with llm.usage_sink(seen[name].append):
            await asyncio.sleep(0)
            llm._report_usage(f"x({name})", "m", {"input_tokens": 1})

    async def go():
        with llm.usage_sink(seen["outer"].append):
            await asyncio.gather(worker("a"), worker("b"))
    asyncio.run(go())
    assert [e["label"] for e in seen["a"]] == ["x(a)"]
    assert [e["label"] for e in seen["b"]] == ["x(b)"]
    assert len(seen["outer"]) == 2

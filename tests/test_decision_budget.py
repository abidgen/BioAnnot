"""V2 Phase 1C, F5: decision pass labels and the two RunBudget counters.

No network and no paid calls: decisions go through the real ``call_tool`` and
LLM cache with only ``src.llm._call_api`` replaced by a deterministic stub;
actions use a fake runner.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from src import llm
from src import orchestrator as orch
from src.cache.layers import CachePolicy


def _cfg(**kw):
    base = dict(adaptive_policy="llm", adaptive_max_passes=2, adaptive_call_retries=1,
                adaptive_call_timeout_s=10, adaptive_precheck_confidence=0.85,
                adaptive_judge_model="claude-sonnet-4-6", refusal_max_attempts=2,
                enable_chembl=True, enable_clinical_trials=True, pubmed_extract_limit=20,
                extraction_max_words=5000, pubmed_max_results=50, chembl_min_pchembl=6.0,
                disease_context="neuroblastoma")
    return SimpleNamespace(**{**base, **kw})


PICK = ("trials_wide", "chembl_include_homology")


@pytest.fixture
def stub(monkeypatch):
    """The model, replaced: picks trials_wide/chembl_include_homology when offered."""
    calls = []

    async def fake_api(model, system_prompt, messages, schema, max_tokens, label, **_):
        calls.append(label)
        text = messages[0]["content"]
        menu = json.loads(text.split("choose only from these:\n", 1)[1]
                          .split("\n\nCurrent record state:", 1)[0])
        picks = [{"action": o["action"], "param": o["param"]}
                 for o in menu if o["action"] in PICK]
        decision = ({"sufficient": False, "invoke": picks, "rationale": "stub"} if picks
                    else {"sufficient": True, "invoke": [], "rationale": "stub"})
        return decision, {"input_tokens": 100, "output_tokens": 10,
                          "model": "claude-sonnet-4-6"}

    def no_client():
        raise AssertionError("no real client")
    monkeypatch.setattr(llm, "_call_api", fake_api)
    monkeypatch.setattr(llm, "get_async_client", no_client)
    return calls


def _record(gene):
    return {"confidence": 0.6, "source_count": 1, "pathways": [gene],
            "evidence_status": {"chembl": "observed_zero", "clinicaltrials": "ok"}}


async def _runner(action, inv):
    return {"gene": inv.gene, "action": action.name}, True    # always "new"


def _run_genes(tmp_path, units, genes=("G1", "G2", "G3"), **cfg):
    policy = CachePolicy(str(tmp_path))
    budget = orch.RunBudget(units)

    async def go():
        return {g: await orch.investigate(g, _record(g), {}, _cfg(**cfg), policy, budget,
                                          _runner) for g in genes}
    return asyncio.run(go()), budget


def test_decision_labels_carry_the_loop_pass(stub, tmp_path):
    _run_genes(tmp_path, 100, genes=("G1",))
    assert stub == ["decide(G1, pass 1)", "decide(G1, pass 2)"]


def test_warm_rerun_takes_exactly_the_same_actions(stub, tmp_path):
    cold, cold_budget = _run_genes(tmp_path, 100)
    n_cold = len(stub)
    warm, warm_budget = _run_genes(tmp_path, 100)
    assert warm == cold
    assert len(stub) == n_cold == 6                    # warm made no model call
    assert cold_budget.paid_model_calls == 6 and warm_budget.paid_model_calls == 0
    assert warm_budget.reserved == cold_budget.reserved == 6 * 2


def test_replayed_decisions_still_reserve_so_budget_stops_at_the_same_step(stub, tmp_path):
    # 2 units per decision (1 + 1 retry); 5 units = 2 decisions, all used by G1
    # (pass 1 acts, pass 2 is sufficient), then the budget is exhausted.
    cold, cold_budget = _run_genes(tmp_path, 5)
    warm, warm_budget = _run_genes(tmp_path, 5)
    outcomes = {g: s["outcome"] for g, s in cold.items()}
    assert outcomes == {"G1": "completed", "G2": "budget_exhausted",
                        "G3": "budget_exhausted"}
    assert cold["G1"]["results"] and not cold["G2"]["results"]
    assert warm == cold
    assert (warm_budget.remaining, warm_budget.reserved) == \
        (cold_budget.remaining, cold_budget.reserved) == (1, 4)
    assert warm_budget.paid_model_calls == 0 < cold_budget.paid_model_calls


def test_paid_counter_ignores_the_precheck_and_counts_refused_attempts(monkeypatch, tmp_path):
    async def refuse(model, system_prompt, messages, schema, max_tokens, label, **_):
        raise llm._billed(llm.RefusalError(label, "bio", "no"),
                          {"input_tokens": 50, "output_tokens": 1, "model": model})
    monkeypatch.setattr(llm, "_call_api", refuse)
    budget = orch.RunBudget(100)
    policy = CachePolicy(str(tmp_path))
    strong = {"confidence": 0.95, "source_count": 2}

    async def go():
        a = await orch.investigate("S", strong, {}, _cfg(), policy, budget, _runner)
        b = await orch.investigate("R", _record("R"), {}, _cfg(), policy, budget, _runner)
        return a, b
    strong_out, refused_out = asyncio.run(go())
    assert strong_out["outcome"] == "completed"
    assert refused_out["outcome"] == "decision_invalid"
    assert budget.paid_model_calls == 1 and budget.reserved == 2

"""Bounded orchestration (plan Step 5): bounds, outcomes, and the guarantee
that no discretionary action changes a scored field."""

import asyncio
import copy
from types import SimpleNamespace

import pytest

from src import orchestrator as orch
from src.cache.layers import CachePolicy
from src.llm import SchemaValidationError


def _cfg(**kw):
    base = dict(adaptive_policy="llm", adaptive_max_passes=2, adaptive_call_retries=1,
                adaptive_call_timeout_s=10, adaptive_precheck_confidence=0.85,
                adaptive_judge_model="m", refusal_max_attempts=2, enable_chembl=True,
                enable_clinical_trials=True, pubmed_extract_limit=20,
                extraction_max_words=5000, pubmed_max_results=50, chembl_min_pchembl=6.0,
                disease_context="neuroblastoma")
    return SimpleNamespace(**{**base, **kw})


RECORD = {"confidence": 0.7, "source_count": 1, "pathways": ["P"], "tractability":
          {"score": 0.4}, "evidence_status": {"gtex": "ok", "chembl": "observed_zero"},
          "modality": {"modality_class": "small_molecule"}}


def _scripted(*decisions):
    calls = []

    async def decide(inv, remaining, cfg, policy, budget):
        calls.append([a.name for a in remaining])
        d = decisions[min(len(calls) - 1, len(decisions) - 1)]
        if isinstance(d, Exception):
            raise d
        return d
    decide.calls = calls
    return decide


def _runner(new=True, mutate=False):
    ran = []

    async def run(action, inv):
        ran.append(action.name)
        if mutate:  # a misbehaving action trying to touch scored fields
            inv.record["confidence"] = 0.0
        return {"action": action.name}, new
    run.ran = ran
    return run


def _go(decide, runner=None, record=None, budget=100, tmp_path=None, **cfg):
    policy = CachePolicy(tmp_path, enabled=tmp_path is not None) if tmp_path \
        else CachePolicy(".", enabled=False)
    rec = copy.deepcopy(record or RECORD)
    out = asyncio.run(orch.investigate("TP53", rec, {}, _cfg(**cfg), policy,
                                       orch.RunBudget(budget), runner or _runner(), decide))
    return out, rec


def act(name, param):
    return {"action": name, "param": param}


BROADEN = act("broaden_literature", "depth=2x")
CHEMBL = act("chembl_include_homology", "min_confidence=8")
TRIALS = act("trials_wide", "max_results=50")


def test_sufficient_completes():
    out, _ = _go(_scripted({"sufficient": True, "invoke": [], "rationale": ""}))
    assert out["outcome"] == "completed"


def test_precheck_skips_the_decision_call():
    decide = _scripted({"sufficient": False, "invoke": [BROADEN], "rationale": ""})
    out, _ = _go(decide, record={**RECORD, "confidence": 0.9, "source_count": 3})
    assert decide.calls == [] and out["outcome"] == "completed"


def test_pass_limit_is_enforced():
    decide = _scripted({"sufficient": False, "invoke": [BROADEN], "rationale": ""},
                       {"sufficient": False, "invoke": [CHEMBL], "rationale": ""},
                       {"sufficient": False, "invoke": [TRIALS], "rationale": ""})
    out, _ = _go(decide, adaptive_max_passes=2)
    assert len(decide.calls) == 2 and out["outcome"] == "budget_exhausted"


def test_each_action_param_pair_usable_once():
    decide = _scripted({"sufficient": False, "invoke": [BROADEN], "rationale": ""},
                       {"sufficient": False, "invoke": [BROADEN], "rationale": ""})
    out, _ = _go(decide)
    assert "broaden_literature" not in decide.calls[1]
    assert out["outcome"] == "decision_invalid"     # re-proposing a used pair


def test_contradictory_and_unparseable_decisions_are_invalid_not_sufficient():
    out, _ = _go(_scripted({"sufficient": True, "invoke": [BROADEN], "rationale": ""}))
    assert out["outcome"] == "decision_invalid"
    out, _ = _go(_scripted(SchemaValidationError("decide", "bad json")))
    assert out["outcome"] == "decision_invalid"
    assert any("stop" in t for t in out["loop_trace"])


def test_no_new_evidence_stops():
    out, _ = _go(_scripted({"sufficient": False, "invoke": [TRIALS], "rationale": ""}),
                 runner=_runner(new=False))
    assert out["outcome"] == "no_new_evidence"


def test_run_budget_is_reserved_at_dispatch_including_retries():
    budget = orch.RunBudget(3)
    budget.reserve(2)
    with pytest.raises(orch.BudgetExhausted):
        budget.reserve(2)
    assert budget.remaining == 1


def test_llm_decide_reserves_before_calling(monkeypatch):
    called = []

    async def fake_call_tool(**kw):
        called.append(kw)
        return {"sufficient": True, "invoke": [], "rationale": ""}, {}
    monkeypatch.setattr(orch, "call_tool", fake_call_tool)
    out, _ = _go(None, budget=1)          # 1 < 1 + adaptive_call_retries
    assert out["outcome"] == "budget_exhausted" and called == []
    out, _ = _go(None, budget=2)
    assert out["outcome"] == "completed"
    assert called[0]["timeout"] == 10 and called[0]["max_retries"] == 1


def test_no_discretionary_action_changes_a_scored_field():
    # Every decision sequence over every action, including a runner that
    # tries to mutate the record: scored fields must come out identical.
    import itertools
    from src.network import build_target_network, compute_priority_scores

    def project(rec):
        return {k: rec.get(k) for k in orch.SCORED_FIELDS}

    for seq in itertools.permutations([BROADEN, CHEMBL, TRIALS], 2):
        decide = _scripted(*({"sufficient": False, "invoke": [a], "rationale": ""}
                             for a in seq))
        for mutate in (False, True):
            record = copy.deepcopy(RECORD)
            before = project(record)
            out, after_rec = _go(decide, runner=_safe(mutate), record=record)
            assert project(after_rec) == before
            s1 = compute_priority_scores(build_target_network({"A": RECORD}))[0]
            s2 = compute_priority_scores(build_target_network(
                {"A": {**after_rec, "report_supplement": out}}))[0]
            assert s1["composite"] == s2["composite"]


def _safe(mutate):
    """investigate() hands actions a copy, so even a mutating action can't leak."""
    return _runner(mutate=mutate)


def test_rule_policy_needs_no_llm():
    out, _ = _go(None, adaptive_policy="rules")
    assert out["policy"] == "rules"
    assert any(t.get("action") == "broaden_literature" for t in out["loop_trace"])


def test_manifest_written(tmp_path):
    out, _ = _go(_scripted({"sufficient": True, "invoke": [], "rationale": ""}),
                 tmp_path=tmp_path)
    assert list((tmp_path / "manifests").glob("TP53_*.json"))

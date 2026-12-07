"""Bounded orchestration over the report-only investigation layer (plan Step 5).

Runs only after a gene's baseline record is assembled, and only adds
``record["report_supplement"]`` — it never writes a field
``compute_priority_scores`` reads (``SCORED_FIELDS``), so no decision sequence
can change any gene's score or any other gene's centrality.

Each pass proposes actions from a **finite set of (action, parameter) pairs**,
each usable at most once per gene — which also defeats A→B→A cycles. Bounds,
each enforced independently:

* passes ≤ ``adaptive_max_passes``;
* each decision call has its own timeout and retry cap (``call_tool``);
* a run-level :class:`RunBudget` of decision steps is **reserved at dispatch**
  (including the retry allowance), not checked-then-spent, so concurrent genes
  can't overspend; replayed decisions reserve too, so replay stays exact;
* a deterministic pre-check skips the decision call when the baseline is
  already strong.

Terminal outcomes: ``completed`` (sufficient, or pre-check), ``decision_invalid``
(unparseable or contradictory — visibly incomplete, never "sufficient"),
``budget_exhausted`` (run budget or pass limit), ``no_new_evidence``.

Replay: decisions go through the LLM cache keyed on the rendered request
(record summary + history), and actions through source snapshots. When nothing
changed, a re-run replays identically from cache; when an action's result
changed, its rendered history changes, so that decision **and every later one**
are re-decided rather than replayed. The trace is stored as a manifest.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from src.cache.hashing import content_hash, stable_hash
from src.cache.layers import CachePolicy
from src.cache.llm_cache import LLMCacheScope, llm_cache_scope
from src.cache.sources import fetch_snapshot
from src.llm import LLMCallError, call_tool, usage_sink
from src.untrusted import with_untrusted_clause, wrap_source

log = logging.getLogger("bio_annot.orchestrator")

# 2: untrusted-text clause + <retrieved_source> wrapping of the record state.
# 3: record-level action eligibility (ACTION_ELIGIBILITY): chembl_include_homology
#    is offered only when ChEMBL resolved a target for the gene.
POLICY_VERSION = 3

# Every field compute_priority_scores (or build_target_network) reads.
SCORED_FIELDS = ("pathways", "pathway_details", "disease_associations", "interactors",
                 "druggability_notes", "tractability", "confidence", "source_count",
                 "string_interactors", "safety_assessment", "cellxgene_expression",
                 "evidence_status")

DECISION_TOOL = [{
    "name": "decide_next_step",
    "description": "Decide whether this gene's report needs more investigation.",
    "input_schema": {
        "type": "object",
        "properties": {
            "sufficient": {"type": "boolean"},
            "invoke": {"type": "array", "items": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "param": {"type": "string"}},
                "required": ["action", "param"]}},
            "rationale": {"type": "string"},
        },
        "required": ["sufficient", "invoke", "rationale"],
    },
}]

DECISION_SYSTEM = (
    "You plan follow-up evidence gathering for a drug-target annotation report. "
    "The ranking is already computed and will not change; you only choose which "
    "report-only investigations add useful detail. Choose ONLY from the offered "
    "(action, param) pairs. If nothing would add value, return sufficient=true "
    "with an empty invoke list. Never return sufficient=true together with actions."
)
DECISION_SYSTEM = with_untrusted_clause(DECISION_SYSTEM)


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class RunBudget:
    """Run-level counters shared by all genes. Two of them, deliberately different:

    ``remaining`` / ``reserved`` — the **decision-step budget**
    (``ADAPTIVE_RUN_BUDGET_CALLS``). Every decision step reserves
    ``1 + adaptive_call_retries`` units at dispatch, *whether the model answers
    it or the LLM cache replays it*. Counting replays is what keeps replay
    exact: a warm rerun runs out at the same step and so takes the same
    actions. It limits loop steps; it is not a measure of spending.

    ``paid_model_calls`` — billed model calls the loop actually made
    (decisions and action extractions, refused attempts and fallbacks
    included), fed by ``src.llm.usage_sink``. Cache replays never increase it.
    Observability only; the dollar cap is Phase 3.

    ``reserve`` is synchronous (no await between check and decrement), so it is
    atomic under asyncio's single-threaded scheduling."""
    remaining: int
    reserved: int = 0
    paid_model_calls: int = 0

    def reserve(self, units: int) -> None:
        if units > self.remaining:
            raise BudgetExhausted(f"needs {units}, {self.remaining} left")
        self.remaining -= units
        self.reserved += units

    def count_paid_call(self, entry: dict) -> None:
        """``src.llm.usage_sink`` callback."""
        if not entry.get("replay"):
            self.paid_model_calls += 1


@dataclass(frozen=True)
class Action:
    name: str
    param: str
    requires: str           # config flag that must be on ("" = always)
    description: str


ACTIONS: tuple[Action, ...] = (
    Action("broaden_literature", "depth=2x", "",
           "Fetch and read twice as many PubMed abstracts (supplementary summary)."),
    Action("chembl_include_homology", "min_confidence=8", "enable_chembl",
           "Re-query ChEMBL including homology-assigned assays (confidence 8)."),
    Action("trials_wide", "max_results=50", "enable_clinical_trials",
           "Retrieve up to 50 trials per search instead of the configured cap."),
)


# Record-level eligibility (deterministic): an action is offered only when the
# evidence it builds on exists, keyed on the record's evidence_status. ChEMBL's
# "ok" (target + compounds) and "observed_zero" (target, no compound passing
# the filters) both mean a target was resolved — homology-assigned assays can
# only add to an existing target. "unavailable" (no accession or no target),
# "failed", "skipped" or a missing status mean there is nothing to widen.
ACTION_ELIGIBILITY: dict[str, tuple[str, frozenset[str]]] = {
    "chembl_include_homology": ("chembl", frozenset({"ok", "observed_zero"})),
}


def available_actions(cfg, record: dict | None = None) -> list[Action]:
    """Actions enabled by config and, given a ``record``, eligible for it."""
    actions = [a for a in ACTIONS if not a.requires or getattr(cfg, a.requires, False)]
    if record is None:
        return actions
    status = record.get("evidence_status") or {}
    return [a for a in actions if a.name not in ACTION_ELIGIBILITY
            or status.get(ACTION_ELIGIBILITY[a.name][0]) in ACTION_ELIGIBILITY[a.name][1]]


@dataclass
class GeneInvestigation:
    gene: str
    record: dict
    identity: dict
    used: set = field(default_factory=set)
    trace: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    pass_no: int = 0        # the loop pass being decided (1-based); labels only


def precheck_sufficient(record: dict, cfg) -> bool:
    """Deterministic skip: strong, multi-source baselines need no decision call."""
    return (record.get("confidence", 0) >= cfg.adaptive_precheck_confidence
            and record.get("source_count", 0) >= 2)


def manifest_key(gene: str, record: dict) -> str:
    """The decision-manifest cache key: gene, policy version and the scored
    fields only. Report-only fields (e.g. ``surface_evidence``) never enter it."""
    return stable_hash({"gene": gene, "policy": POLICY_VERSION,
                        "record": content_hash({k: record.get(k) for k in SCORED_FIELDS})})


def render_state(inv: GeneInvestigation, remaining: list[Action]) -> str:
    """Everything the decision depends on — also what keys its LLM cache entry."""
    r = inv.record
    summary = {
        "gene": inv.gene,
        "confidence": r.get("confidence"),
        "source_count": r.get("source_count"),
        "evidence_status": r.get("evidence_status", {}),
        "modality": (r.get("modality") or {}).get("modality_class"),
        "n_disease_associations": len(r.get("disease_associations") or []),
    }
    history = [{"action": t["action"], "param": t["param"],
                "result_hash": t.get("result_hash"), "new_evidence": t.get("new_evidence")}
               for t in inv.trace if "action" in t]
    offered = [{"action": a.name, "param": a.param, "description": a.description}
               for a in remaining]
    # The menu is ours; the record state derives from retrieved evidence, so it
    # is wrapped as untrusted data (src/untrusted.py).
    state = json.dumps({"record": summary, "history": history}, sort_keys=True, indent=1)
    return ("Offered (action, param) pairs — choose only from these:\n"
            + json.dumps(offered, sort_keys=True, indent=1) + "\n\n"
            + "Current record state:\n" + wrap_source(f"record:{inv.gene}", state))


def validate_decision(decision: dict, remaining: list[Action]) -> list[Action] | str:
    """The chosen actions, or a reason string when the decision is invalid."""
    invoke = decision.get("invoke") or []
    if decision.get("sufficient") and invoke:
        return "contradictory: sufficient=true with actions"
    if not decision.get("sufficient") and not invoke:
        return "contradictory: insufficient but no actions"
    by_key = {(a.name, a.param): a for a in remaining}
    chosen = []
    for item in invoke:
        key = (item.get("action"), item.get("param"))
        if key not in by_key:
            return f"unknown or already-used action {key}"
        chosen.append(by_key[key])
    return chosen


async def llm_decide(inv, remaining, cfg, policy, budget) -> dict:
    budget.reserve(1 + cfg.adaptive_call_retries)
    scope = LLMCacheScope(policy, "decisions", inv.gene, cfg.refusal_max_attempts)
    with llm_cache_scope(scope):
        decision, _ = await call_tool(
            model=cfg.adaptive_judge_model, system_prompt=DECISION_SYSTEM,
            messages=[{"role": "user", "content": render_state(inv, remaining)}],
            tools=DECISION_TOOL, tool_name="decide_next_step", max_tokens=512,
            label=f"decide({inv.gene}, pass {inv.pass_no})",
            timeout=cfg.adaptive_call_timeout_s, max_retries=cfg.adaptive_call_retries,
        )
    return decision


async def rule_decide(inv, remaining, cfg, policy, budget) -> dict:
    """No-LLM baseline policy (plan 5c: earn the complexity against this)."""
    names = {a.name: a for a in remaining}
    r = inv.record
    pick = []
    if "broaden_literature" in names and (r.get("source_count", 0) < 2
                                          or r.get("confidence", 0) < 0.75):
        pick.append(names["broaden_literature"])
    if "chembl_include_homology" in names and \
            (r.get("modality") or {}).get("modality_class") == "small_molecule":
        pick.append(names["chembl_include_homology"])
    return {"sufficient": not pick, "invoke": [{"action": a.name, "param": a.param}
                                                for a in pick],
            "rationale": "rule-based policy"}


Decider = Callable[..., Awaitable[dict]]
ActionRunner = Callable[[Action, GeneInvestigation], Awaitable[tuple[dict, bool]]]


async def _run_passes(inv: GeneInvestigation, cfg, policy: CachePolicy, budget: RunBudget,
                      run_action: ActionRunner, decide: Decider) -> str:
    """The bounded decide → validate → act passes; returns the outcome."""
    outcome = "completed"
    for n in range(1, cfg.adaptive_max_passes + 1):
        remaining = [a for a in available_actions(cfg, inv.record)
                     if (a.name, a.param) not in inv.used]
        if not remaining:
            break
        inv.pass_no = n
        try:
            decision = await decide(inv, remaining, cfg, policy, budget)
        except BudgetExhausted as exc:
            outcome = "budget_exhausted"
            inv.trace.append({"pass": n, "stop": f"run budget: {exc}"})
            break
        except (LLMCallError, ValueError, TypeError) as exc:
            outcome = "decision_invalid"
            inv.trace.append({"pass": n, "stop": f"unusable decision: {exc}"})
            break
        chosen = validate_decision(decision, remaining)
        inv.trace.append({"pass": n, "decision": decision})
        if isinstance(chosen, str):
            outcome = "decision_invalid"
            inv.trace.append({"pass": n, "stop": chosen})
            break
        if not chosen:
            break   # sufficient
        gained = False
        for action in chosen:
            inv.used.add((action.name, action.param))
            result, new = await run_action(action, inv)
            inv.results[action.name] = result
            gained |= new
            inv.trace.append({"pass": n, "action": action.name, "param": action.param,
                              "result_hash": content_hash(result), "new_evidence": new})
        if not gained:
            outcome = "no_new_evidence"
            break
    else:
        outcome = "budget_exhausted"  # pass limit reached while still investigating
    return outcome


async def investigate(
    gene: str, record: dict, identity: dict, cfg, policy: CachePolicy, budget: RunBudget,
    run_action: ActionRunner, decide: Decider | None = None,
) -> dict:
    """Run the bounded loop; returns the ``report_supplement`` dict.

    ``run_action(action, inv) -> (result, new_evidence)`` executes one action
    (report-only). ``decide`` defaults to the LLM policy, or the rule policy
    when ``cfg.adaptive_policy == "rules"``.
    """
    decide = decide or (rule_decide if cfg.adaptive_policy == "rules" else llm_decide)
    # Actions and deciders only ever see a deep copy: the returned supplement
    # is the sole output, so no action can write a scored field even by mistake.
    inv = GeneInvestigation(gene, copy.deepcopy(record), copy.deepcopy(identity))
    outcome = "completed"

    if precheck_sufficient(record, cfg):
        inv.trace.append({"pass": 0, "decision": "precheck: baseline already strong"})
    else:
        # Billed calls inside the loop (decisions, action extractions) count as
        # paid model calls; replays from the LLM cache do not.
        with usage_sink(budget.count_paid_call):
            outcome = await _run_passes(inv, cfg, policy, budget, run_action, decide)

    supplement = {"outcome": outcome, "policy": cfg.adaptive_policy,
                  "policy_version": POLICY_VERSION, "loop_trace": inv.trace,
                  "results": inv.results,
                  "note": "Report-only investigation; never used in the priority score."}
    if policy.enabled:
        key = manifest_key(gene, record)
        policy.layer("manifests").write(gene, key, {"gene": gene, **supplement})
    return supplement


# ── Report-only action runners ───────────────────────────────────────────────

def make_action_runner(cfg, policy: CachePolicy, fetchers: dict) -> ActionRunner:
    """Bind the actions to concrete fetchers. ``fetchers`` provides
    ``pubmed(gene, max_results, limit)``, ``extract(gene, text, pmids, max_words)``,
    ``chembl(accession, min_pchembl, min_conf)``, ``trials(terms, cond, n)``,
    ``aliases(gene)``, ``validated(identity, axis)`` and ``pubmed_text(abstracts, max_words)``.
    Parameters are passed explicitly — the shared config is never mutated."""

    async def run(action: Action, inv: GeneInvestigation) -> tuple[dict, bool]:
        gene = inv.gene
        if action.name == "broaden_literature":
            limit, words = cfg.pubmed_extract_limit * 2, cfg.extraction_max_words * 2
            snap = await fetch_snapshot(
                policy, "pubmed_broad", gene, {"limit": limit, "max_results":
                                               max(cfg.pubmed_max_results, limit)},
                lambda: fetchers["pubmed"](gene, max(cfg.pubmed_max_results, limit), limit),
                lambda d: "ok" if d.get("abstracts") else "unavailable")
            text = fetchers["pubmed_text"](snap["data"].get("abstracts") or [], words)
            scope = LLMCacheScope(policy, "extract", gene, cfg.refusal_max_attempts)
            with llm_cache_scope(scope):
                ann, _ = await fetchers["extract"](gene, text, snap["data"].get("pmids") or [],
                                                   words)
            new = len(snap["data"].get("pmids") or []) > cfg.pubmed_extract_limit or \
                len(text.split()) > cfg.extraction_max_words
            return {"pmids": len(snap["data"].get("pmids") or []), "word_budget": words,
                    "functions": ann.get("functions", []),
                    "disease_associations": ann.get("disease_associations", []),
                    "interactors": ann.get("interactors", [])}, new
        if action.name == "chembl_include_homology":
            acc = fetchers["validated"](inv.identity, "uniprot_accession")
            snap = await fetch_snapshot(
                policy, "chembl", gene, {"accession": acc, "min_conf": 8,
                                         "min_pchembl": cfg.chembl_min_pchembl},
                lambda: fetchers["chembl"](acc, cfg.chembl_min_pchembl, 8),
                lambda d: "ok" if d.get("records") else "observed_zero" if d else "unavailable")
            base = ((inv.record.get("chembl") or {}).get("data") or {}) \
                .get("direct_target_evidence") or {}
            new = content_hash(snap["data"].get("records")) != content_hash(base.get("records"))
            return {"summary": snap["data"].get("summary")}, new
        if action.name == "trials_wide":
            terms = [gene] + (fetchers["aliases"](gene) or [])
            snap = await fetch_snapshot(
                policy, "clinicaltrials", gene, {"terms": terms, "max_results": 50,
                                                 "condition": cfg.disease_context},
                lambda: fetchers["trials"](terms, cfg.disease_context, 50),
                lambda d: "ok" if d.get("studies") else "observed_zero")
            base = (((inv.record.get("clinical_trials") or {}).get("data") or {})
                    .get("direct_target_evidence") or {}).get("studies") or []
            new = len(snap["data"].get("studies") or []) > len(base)
            return {"queries": snap["data"].get("queries"),
                    "n_studies": len(snap["data"].get("studies") or [])}, new
        raise ValueError(f"unknown action {action.name}")

    return run

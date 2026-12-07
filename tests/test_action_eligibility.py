"""V2 Phase 1C, F2: record-level action eligibility. No network, no model."""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest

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


# GPC2 as assembled in Phase 1B run B (outputs/runs/20261207_phase1_B): single
# source, high confidence, and no ChEMBL target for its accession.
GPC2 = {"confidence": 0.97, "source_count": 1,
        "modality": {"modality_class": "antibody_accessible"},
        "disease_associations": [{"disease": "neuroblastoma"}],
        "evidence_status": {"cbioportal_gene": "observed_zero", "cellxgene": "ok",
                            "chembl": "unavailable", "clinicaltrials": "ok", "depmap": "ok",
                            "gtex": "ok", "identity": "ok", "opentargets": "ok",
                            "pubmed": "ok", "string": "ok", "tractability": "ok",
                            "uniprot": "ok"}}


def _offered(record, cfg=None):
    seen = []

    async def decide(inv, remaining, cfg, policy, budget):
        seen.append([a.name for a in remaining])
        return {"sufficient": True, "invoke": [], "rationale": ""}

    async def run(action, inv):
        raise AssertionError("no action should run")
    asyncio.run(orch.investigate("GPC2", copy.deepcopy(record), {}, cfg or _cfg(),
                                 CachePolicy(".", enabled=False), orch.RunBudget(10), run,
                                 decide))
    return seen[0]


def test_gpc2_regression_homology_not_offered_without_a_chembl_target():
    offered = _offered(GPC2)
    assert "chembl_include_homology" not in offered
    assert offered == ["broaden_literature", "trials_wide"]
    rendered = orch.render_state(orch.GeneInvestigation("GPC2", GPC2, {}),
                                 orch.available_actions(_cfg(), GPC2))
    assert "chembl_include_homology" not in rendered


@pytest.mark.parametrize("status,offered", [
    ("ok", True),               # target, compounds found
    ("observed_zero", True),    # target, no compound passed the exact-match filters
    ("unavailable", False),     # no accession / no ChEMBL target (GPC2, B4GALNT1)
    ("failed", False), ("skipped", False), ("refused", False), (None, False),
])
def test_homology_offered_only_when_chembl_resolved_a_target(status, offered):
    record = copy.deepcopy(GPC2)
    if status is None:
        del record["evidence_status"]["chembl"]
    else:
        record["evidence_status"]["chembl"] = status
    assert ("chembl_include_homology" in _offered(record)) is offered


def test_disabled_chembl_is_never_offered_even_with_a_target():
    record = copy.deepcopy(GPC2)
    record["evidence_status"]["chembl"] = "ok"
    assert "chembl_include_homology" not in _offered(record, _cfg(enable_chembl=False))


def test_eligibility_reads_existing_statuses_only():
    from src.evidence import STATUSES
    for source, allowed in orch.ACTION_ELIGIBILITY.values():
        assert allowed <= STATUSES


def test_rule_policy_cannot_pick_an_ineligible_action():
    record = copy.deepcopy(GPC2)
    record["modality"] = {"modality_class": "small_molecule"}   # rule would pick ChEMBL
    picked = []

    async def run(action, inv):
        picked.append(action.name)
        return {}, False
    asyncio.run(orch.investigate("G", record, {}, _cfg(adaptive_policy="rules"),
                                 CachePolicy(".", enabled=False), orch.RunBudget(10), run))
    assert "chembl_include_homology" not in picked


def test_supplement_carries_policy_version_3():
    assert orch.POLICY_VERSION == 3

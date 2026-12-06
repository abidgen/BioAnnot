"""Specialist dependency ordering (plan Step 5a)."""

from types import SimpleNamespace

import pytest

from src import specialists as sp


def test_topological_order_respects_every_dependency():
    order = sp.topological_order()
    pos = {n: i for i, n in enumerate(order)}
    for s in sp.SPECIALISTS:
        assert all(pos[d] < pos[s.name] for d in s.depends_on)
    assert pos["uniprot"] < pos["literature"] and pos["opentargets"] < pos["literature"]


def test_cycles_and_unknown_dependencies_are_rejected():
    with pytest.raises(ValueError, match="cycle"):
        sp.topological_order([sp.Specialist("a", ("b",)), sp.Specialist("b", ("a",))])
    with pytest.raises(ValueError, match="Unknown"):
        sp.topological_order([sp.Specialist("a", ("zzz",))])


def test_baseline_follows_config_not_orchestrator():
    on = SimpleNamespace(enable_cellxgene=True, enable_chembl=True)
    off = SimpleNamespace(enable_cellxgene=False, enable_chembl=True)
    assert "cellxgene" in sp.baseline(on) and "cellxgene" not in sp.baseline(off)
    assert "chemistry" in sp.discretionary(on) and "chemistry" not in sp.baseline(on)

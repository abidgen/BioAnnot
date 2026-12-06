"""Specialist agents and their dependencies (plan Step 5a).

Each specialist is one evidence source with the specialists it needs first.
``scoring`` specialists form the fixed **baseline**: every one the run's config
enables always runs, at a fixed depth, and its output may feed the score — the
orchestrator never decides whether they run. Non-scoring specialists supply
**report-only depth**, the only place orchestrator discretion applies.

Dependencies are real: literature grounded selection needs the UniProt +
OpenTargets candidate pathways; chemistry needs the validated UniProt
accession; trials need the alias-aware search terms; everything keyed by
Entrez/UniProt/Ensembl needs identity resolution.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Specialist:
    name: str
    depends_on: tuple[str, ...] = ()
    cheap: bool = True       # no LLM call
    scoring: bool = False    # feeds compute_priority_scores (baseline)
    enabled_by: str = ""     # PipelineConfig flag gating it ("" = always on)


SPECIALISTS: tuple[Specialist, ...] = (
    Specialist("identity", scoring=True),
    Specialist("uniprot", ("identity",), scoring=True),
    Specialist("opentargets", ("identity",), scoring=True),
    Specialist("literature", ("uniprot", "opentargets"), cheap=False, scoring=True),
    Specialist("merge", ("literature", "uniprot", "opentargets"), cheap=False, scoring=True),
    Specialist("tractability", ("opentargets",), scoring=True),
    Specialist("string", ("identity",), scoring=True),
    Specialist("gtex", ("identity",), scoring=True),
    Specialist("cellxgene", ("identity",), scoring=True, enabled_by="enable_cellxgene"),
    Specialist("cbioportal", ("identity",), enabled_by="enable_cbioportal"),
    Specialist("depmap", ("identity", "tractability"), enabled_by="enable_depmap"),
    Specialist("chemistry", ("uniprot", "tractability"), enabled_by="enable_chembl"),
    Specialist("clinical_trials", ("identity",), enabled_by="enable_clinical_trials"),
)
BY_NAME = {s.name: s for s in SPECIALISTS}


def topological_order(specialists=SPECIALISTS) -> list[str]:
    """Dependency order (Kahn's algorithm, stable by declaration order).
    Raises ``ValueError`` on an unknown dependency or a cycle."""
    names = [s.name for s in specialists]
    deps = {s.name: set(s.depends_on) for s in specialists}
    unknown = {d for ds in deps.values() for d in ds} - set(names)
    if unknown:
        raise ValueError(f"Unknown specialist dependencies: {sorted(unknown)}")
    order: list[str] = []
    while len(order) < len(names):
        ready = [n for n in names if n not in order and deps[n] <= set(order)]
        if not ready:
            raise ValueError(f"Dependency cycle among {sorted(set(names) - set(order))}")
        order.extend(ready)
    return order


def is_enabled(spec: Specialist, cfg) -> bool:
    return not spec.enabled_by or bool(getattr(cfg, spec.enabled_by, False))


def baseline(cfg) -> list[str]:
    """Scoring specialists this run's config enables, in dependency order —
    always run, never subject to orchestrator discretion."""
    return [n for n in topological_order() if BY_NAME[n].scoring and is_enabled(BY_NAME[n], cfg)]


def discretionary(cfg) -> list[str]:
    """Enabled report-only specialists — where investigation depth may vary."""
    return [n for n in topological_order()
            if not BY_NAME[n].scoring and is_enabled(BY_NAME[n], cfg)]

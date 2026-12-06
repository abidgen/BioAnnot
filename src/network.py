"""NetworkX graph builder and target prioritizer (CLAUDE.md Step 7)."""

from __future__ import annotations

import itertools
import logging
import pickle
from typing import Any

import networkx as nx
import pandas as pd

from src.config import config
from src.utils import load_disease_context

log = logging.getLogger("bio_annot.network")

# The GTEx safety multiplier applied to a flagged target's composite score is
# computed per-tier in src.filters.gtex_safety (config.gtex_tier1_penalty for a
# tier-1 flag, config.gtex_tier2_penalty for tier-2, else 1.00) and carried on
# each record's safety_assessment as ``safety_penalty``; network.py reads that
# value rather than deriving its own.

_NODE_ATTRS = (
    "functions",
    "cellular_states",
    "pathways",
    "disease_associations",
    "druggability_notes",
    "confidence",
    "source_count",
)

# Pathway-detail provenances that feed the network (the two *_unsupported tiers are
# withheld from the flat list, so they carry no edge). go_supported → GO-BP edge;
# the rest → Reactome/literature pathway edge.
_GO_BP_PROVENANCE = "go_supported"
_REACTOME_PROVENANCES = frozenset({"structured_supported", "literature_only"})


def _split_pathways_by_source(ann: dict) -> tuple[set[str], set[str]]:
    """Split a gene's network pathways into (reactome_or_literature, go_bp) name sets.

    Uses ``pathway_details`` provenance so GO biological-process co-membership can be
    drawn as its own edge type. When a record predates ``pathway_details`` the whole
    flat ``pathways`` list is treated as Reactome/literature (GO-BP set empty),
    preserving the original single-edge behavior. In both cases the union of the two
    sets equals the flat list, so connectivity — and thus centrality/composite — is
    unchanged by the split.
    """
    details = ann.get("pathway_details")
    if not details:
        return set(ann.get("pathways", [])), set()
    reactome: set[str] = set()
    go_bp: set[str] = set()
    for d in details:
        name = d.get("name")
        if not name:
            continue
        prov = d.get("provenance")
        if prov == _GO_BP_PROVENANCE:
            go_bp.add(name)
        elif prov in _REACTOME_PROVENANCES:
            reactome.add(name)
        # *_unsupported tiers are not in the flat list → no edge.
    return reactome, go_bp


def build_target_network(
    final_annotations: dict[str, Any], include_interactor_nodes: bool = True
) -> nx.MultiDiGraph:
    """Build a gene graph from merged annotations.

    A MultiDiGraph so pathway co-membership, direct-interaction, and STRING-PPI
    edges can coexist between the same node pair without overwriting each
    other's attributes. The edge key is the edge type, so each pair carries at
    most one edge of each type per direction.

    Target genes carry ``node_type="target"`` and the full annotation. STRING
    interaction partners (``string_interactors`` on each annotation) add
    ``string_interaction`` edges:
      - between two target genes when STRING links them, and
      - to "satellite" partner nodes (``node_type="interactor"``, no annotation)
        when ``include_interactor_nodes`` is True. Satellites give otherwise
        isolated targets connectivity and let two targets bridge through a
        shared partner; they are excluded from prioritization scoring.
    """
    G = nx.MultiDiGraph()
    targets = set(final_annotations)

    for gene, ann in final_annotations.items():
        G.add_node(
            gene,
            node_type="target",
            functions=ann.get("functions", []),
            cellular_states=ann.get("cellular_states", []),
            pathways=ann.get("pathways", []),
            disease_associations=ann.get("disease_associations", []),
            druggability_notes=ann.get("druggability_notes", ""),
            tractability=ann.get("tractability", {}),
            confidence=ann.get("confidence", 0.0),
            source_count=ann.get("source_count", 0),
            string_interactors=ann.get("string_interactors", []),
            safety_assessment=ann.get("safety_assessment", {}),
            cellxgene_expression=ann.get("cellxgene_expression", {}),
            evidence_status=ann.get("evidence_status", {}),
            # Read only by non-baseline scoring profiles (src/scoring.py).
            modality=ann.get("modality", {}),
            depmap=ann.get("depmap", {}),
            cbioportal=ann.get("cbioportal", {}),
        )

    # Pathway co-membership, split by pathway source so GO biological-process
    # sharing shows as its own edge:
    #   - pathway_comembership: shared Reactome / literature-only pathways
    #   - go_bp_comembership:   shared UniProt GO-BP (go_supported) terms
    # Their union is exactly the flat `pathways` list (structured_supported +
    # go_supported + literature_only), so the set of connected gene pairs — and
    # therefore centrality/composite, computed on the collapsed nx.Graph(G) — is
    # identical to the old single pathway edge. The *_unsupported tiers are withheld
    # from the flat list and so carry no edge. Symmetric → one directed edge per
    # unordered pair (direction nominal).
    reactome_sets: dict[str, set[str]] = {}
    go_bp_sets: dict[str, set[str]] = {}
    for gene, ann in final_annotations.items():
        reactome_sets[gene], go_bp_sets[gene] = _split_pathways_by_source(ann)

    for gene_a, gene_b in itertools.combinations(final_annotations, 2):
        shared_pathways = reactome_sets[gene_a] & reactome_sets[gene_b]
        if shared_pathways:
            names = sorted(shared_pathways)
            G.add_edge(
                gene_a, gene_b, key="pathway_comembership",
                type="pathway_comembership", shared_pathways=names,
                weight=len(names),
            )
        shared_go_bp = go_bp_sets[gene_a] & go_bp_sets[gene_b]
        if shared_go_bp:
            names = sorted(shared_go_bp)
            G.add_edge(
                gene_a, gene_b, key="go_bp_comembership",
                type="go_bp_comembership", shared_go_bp=names,
                weight=len(names),
            )

    # Direct interaction: directed edge gene → any interactor that is a node.
    for gene, ann in final_annotations.items():
        for interactor in ann.get("interactors") or []:
            if interactor == gene or interactor not in G:
                continue
            G.add_edge(
                gene,
                interactor,
                key="direct_interaction",
                type="direct_interaction",
                weight=2,
                source=gene,
            )

    # STRING PPI: weighted by combined score (0–1000). Target↔target edges are
    # deduped to one per unordered pair (STRING partner lists aren't guaranteed
    # symmetric across both genes' top-N, so dedupe by the pair, not by source
    # ordering). Target→satellite edges are added once per (target, partner).
    seen_target_pairs: set[frozenset] = set()
    for gene, ann in final_annotations.items():
        for record in ann.get("string_interactors") or []:
            partner = (record.get("partner") or "").upper()
            score = record.get("combined_score", 0)
            if not partner or partner == gene:
                continue
            if partner in targets:
                pair = frozenset({gene, partner})
                if pair in seen_target_pairs:
                    continue
                seen_target_pairs.add(pair)
                G.add_edge(
                    gene,
                    partner,
                    key="string_interaction",
                    type="string_interaction",
                    weight=score,
                    combined_score=score,
                )
            elif include_interactor_nodes:
                if partner not in G:
                    G.add_node(partner, node_type="interactor")
                if not G.has_edge(gene, partner, key="string_interaction"):
                    G.add_edge(
                        gene,
                        partner,
                        key="string_interaction",
                        type="string_interaction",
                        weight=score,
                        combined_score=score,
                    )

    n_targets = sum(
        1 for _, d in G.nodes(data=True) if d.get("node_type") == "target"
    )
    log.info(
        "Built network: %d nodes (%d targets, %d interactor satellites), %d edges",
        G.number_of_nodes(),
        n_targets,
        G.number_of_nodes() - n_targets,
        G.number_of_edges(),
    )
    return G


# What centrality is computed over (plan Step 4a). Explicit allowlists for BOTH
# edges and nodes: any edge type added later (e.g. a statistical co-alteration
# edge) and any node type added for visualization only (drug, trial, study)
# leaves every score unchanged unless deliberately added here.
DEFAULT_SCORING_EDGE_TYPES = frozenset({
    "pathway_comembership", "go_bp_comembership", "direct_interaction",
    "string_interaction",
})
SCORING_NODE_TYPES = frozenset({"target", "interactor"})


def scoring_graph(
    G: nx.Graph,
    edge_types=DEFAULT_SCORING_EDGE_TYPES,
    node_types=SCORING_NODE_TYPES,
) -> nx.Graph:
    """Undirected simple projection of ``G`` for centrality.

    Keeps every node of an allowed type — including isolated targets, which an
    ``edge_subgraph`` would drop — and only edges of an allowed type between
    kept nodes. Direction and multiplicity collapse (co-membership is symmetric;
    parallel typed edges must not inflate degree). Node and edge insertion
    order follows ``G`` so results match the historical ``nx.Graph(G)``
    projection exactly when nothing is filtered.
    """
    H = nx.Graph()
    H.add_nodes_from(n for n, t in G.nodes(data="node_type") if t in node_types)
    H.add_edges_from(
        (u, v) for u, v, t in G.edges(data="type")
        if t in edge_types and u in H and v in H
    )
    return H


def configured_edge_types(spec: str | None = None) -> frozenset[str]:
    """Edge types from ``config.network_centrality_edge_types`` (comma list)."""
    spec = config.network_centrality_edge_types if spec is None else spec
    types = frozenset(t.strip() for t in spec.split(",") if t.strip())
    return types or DEFAULT_SCORING_EDGE_TYPES


def compute_priority_scores(
    G: nx.Graph, disease_filter: str | None = None
) -> list[dict[str, Any]]:
    """Score and rank nodes for target prioritization.

    Composite =
        (w_betweenness·betweenness + w_degree·degree
         + w_disease·min(disease_score, 1.0) + w_druggability·druggability_score
         + w_cellxgene·cellxgene_score)
        × confidence × safety_penalty

    ``druggability_score`` is the OpenTargets tractability score (structured, graded
    [0, 1]); when a target has no tractability data it falls back to a weak binary
    0.2 for a literature-mined ``druggability_notes`` mention, else 0.0.

    The five weights come from src.config (defaults 0.25 / 0.15 / 0.35 / 0.10 /
    0.15, validated to sum to 1.0). ``safety_penalty`` is the per-tier GTEx
    multiplier carried on the record (0.60 for a tier-1 vital-organ flag, 0.80 for
    a tier-2-only flag, else 1.0). ``cellxgene_score`` rewards targets with measured single-cell expression
    (1.0 for ≥3 cell types, 0.5 for ≥1, 0.0 otherwise). disease_score is capped
    at 1.0 in the composite (the raw, uncapped value is still reported).

    Missing-evidence policy (``baseline_v1``, frozen deliberately — plan Step 1a
    option (a)): a missing/failed GTEx assessment scores as ``safety_penalty=1.0``
    (no penalty), and the ``druggability_notes`` fallback is effectively
    unreachable because ``attach_tractability`` always writes a summary. Both are
    kept so these scores stay byte-identical to the frozen fixtures; a corrected
    policy belongs in a new scoring profile (Step 6). When records carry
    ``evidence_status``, one ``status_<source>`` column per scored source is
    appended so a reader can see which terms rest on missing evidence. Weights
    are never renormalized by coverage.
    """
    # Centrality over the explicit scoring projection (see scoring_graph).
    UG = scoring_graph(G, configured_edge_types())
    betweenness = nx.betweenness_centrality(UG, normalized=True)
    degree = nx.degree_centrality(UG)

    # Match a disease if any active disease-context scoring term (or the explicit
    # filter) appears in it. Scoring terms come from DISEASE_CONTEXT/DISEASE_TERMS;
    # an optional disease_filter adds one more term (skipped when None/empty so an
    # empty string can't match every disease).
    match_terms = load_disease_context()["scoring_terms"]
    if disease_filter:
        match_terms = match_terms | {disease_filter.lower()}
    strength_weight = {"strong": 1.0, "moderate": 0.5, "weak": 0.2}
    with_status = any(a.get("evidence_status") for _, a in G.nodes(data=True))

    scores: list[dict] = []
    for node, attrs in G.nodes(data=True):
        # Score target genes only; satellite interactor nodes contribute to
        # centrality (above) but are not themselves prioritization candidates.
        if attrs.get("node_type") != "target":
            continue
        disease_assocs = attrs.get("disease_associations", [])
        disease_score = sum(
            strength_weight.get(d.get("evidence_strength", ""), 0.0)
            for d in disease_assocs
            if any(term in d.get("disease", "").lower() for term in match_terms)
        )

        # Druggability term: OpenTargets tractability (structured, graded [0,1]) is
        # the primary signal; the literature-mined druggability_notes (PubMed) is a
        # weak binary fallback used only when tractability is absent. The two stay
        # distinct on the record and in the report; this only decides the score.
        tractability = attrs.get("tractability") or {}
        tractability_score = float(tractability.get("score", 0.0))
        drug_notes = attrs.get("druggability_notes")
        druggability_score = (
            tractability_score if tractability
            else (0.2 if drug_notes else 0.0)
        )
        confidence = attrs.get("confidence", 0.0)

        # CellxGene single-cell expression breadth: reward targets grounded in
        # measured per-cell-type expression. cell_type_count is the number of
        # cell types (after the min-cells filter) the fetcher returned.
        cellxgene = attrs.get("cellxgene_expression") or {}
        cell_type_count = cellxgene.get("cell_type_count", 0)
        cellxgene_score = (
            1.0 if cell_type_count >= 3 else 0.5 if cell_type_count >= 1 else 0.0
        )

        # GTEx safety penalty: deprioritize (don't eliminate) targets with high
        # normal-tissue expression by scaling the composite by the per-tier
        # multiplier already computed on the safety assessment (0.60 tier-1 vital,
        # 0.80 tier-2, else 1.0).
        safety = attrs.get("safety_assessment") or {}
        safety_flag = bool(safety.get("safety_flag", False))
        tier1_flag = bool(safety.get("tier1_flag", False))
        tier2_flag = bool(safety.get("tier2_flag", False))
        safety_penalty = float(safety.get("safety_penalty", 1.0))

        composite = (
            config.weight_betweenness * betweenness[node]
            + config.weight_degree * degree[node]
            + config.weight_disease * min(disease_score, 1.0)
            + config.weight_druggability * druggability_score
            + config.weight_cellxgene * cellxgene_score
        ) * confidence * safety_penalty

        scores.append(
            {
                "gene": node,
                "composite": composite,
                "betweenness": betweenness[node],
                "degree": degree[node],
                "disease_score": disease_score,
                "druggability_score": druggability_score,
                "tractability_score": tractability_score,
                "tractability_top": tractability.get("top_bucket", ""),
                "tractability_modalities": tractability.get("modalities", []),
                "cellxgene_score": cellxgene_score,
                "confidence": confidence,
                "safety_flag": safety_flag,
                "tier1_flag": tier1_flag,
                "tier2_flag": tier2_flag,
                "safety_penalty": safety_penalty,
                "safety_penalty_applied": safety_penalty < 1.0,
                "tier1_high_tissues": safety.get("tier1_high_tissues", {}),
                "high_expression_tissues": safety.get("high_expression_tissues", []),
                "max_vital_tpm": safety.get("max_vital_tpm", 0.0),
                "max_tpm": safety.get("max_tpm", 0.0),
                "pathways": attrs.get("pathways", []),
                "disease_associations": disease_assocs,
                **(_status_columns(attrs.get("evidence_status") or {})
                   if with_status else {}),
            }
        )

    scores.sort(key=lambda s: s["composite"], reverse=True)
    return scores


# Sources feeding a composite term, in column order (centrality ← STRING,
# disease/confidence ← PubMed+UniProt+OpenTargets extraction, druggability ←
# tractability, cellxgene, safety ← GTEx).
SCORED_SOURCES = ("pubmed", "uniprot", "opentargets", "string", "tractability",
                  "cellxgene", "gtex")


def _status_columns(statuses: dict) -> dict:
    return {f"status_{s}": statuses.get(s, "unavailable") for s in SCORED_SOURCES}


def save_network(G: nx.Graph, path: str) -> None:
    """Persist the graph to a gpickle file.

    NetworkX removed nx.write_gpickle in 3.0 (this project pins networkx>=3.3),
    so fall back to the stdlib pickle, which is what gpickle always used.
    """
    if hasattr(nx, "write_gpickle"):
        nx.write_gpickle(G, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(G, f, pickle.HIGHEST_PROTOCOL)
    log.info("Wrote network → %s", path)


def _flatten(value) -> str:
    """Flatten a list/dict field into a pipe-separated string for TSV output."""
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(
                    ":".join(str(v) for v in item.values())
                )
            else:
                parts.append(str(item))
        return "|".join(parts)
    return str(value)


def save_prioritized_tsv(scores: list[dict[str, Any]], path: str) -> None:
    """Write the ranked target table as TSV, flattening list/dict fields."""
    rows = []
    for s in scores:
        rows.append({k: _flatten(v) for k, v in s.items()})
    df = pd.DataFrame(rows)
    df.to_csv(path, sep="\t", index=False)
    log.info("Wrote %d prioritized targets → %s", len(scores), path)

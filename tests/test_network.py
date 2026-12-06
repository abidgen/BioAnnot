import pytest
import networkx as nx
from unittest.mock import patch
from src.config import PipelineConfig


def _safety(tier1=False, tier2=False):
    """Build a safety_assessment dict mirroring gtex_safety.assess_safety output."""
    if tier1:
        penalty = 0.60
    elif tier2:
        penalty = 0.80
    else:
        penalty = 1.00
    return {
        "safety_flag": tier1 or tier2,
        "tier1_flag": tier1,
        "tier2_flag": tier2,
        "tier1_high_tissues": {"Liver": 6.0} if tier1 else {},
        "tier2_high_tissues": {"Spleen": 15.0, "Whole Blood": 12.0} if tier2 else {},
        "high_expression_tissues": [],
        "max_vital_tpm": 6.0 if tier1 else 0.0,
        "max_tpm": 15.0 if (tier1 or tier2) else 0.0,
        "safety_penalty": penalty,
    }


def make_test_graph(safety_tp53=None, safety_brca1=None):
    safety_tp53 = safety_tp53 if safety_tp53 is not None else _safety()
    safety_brca1 = safety_brca1 if safety_brca1 is not None else _safety()
    G = nx.MultiDiGraph()
    G.add_node("TP53", node_type="target", confidence=1.0,
               disease_associations=[
                   {"disease": "cancer", "role": "tumor_suppressor",
                    "evidence_strength": "strong"}],
               druggability_notes="MDM2 inhibitors",
               cellxgene_expression={"cell_type_count": 5},
               safety_assessment=safety_tp53)
    G.add_node("BRCA1", node_type="target", confidence=1.0,
               disease_associations=[
                   {"disease": "cancer", "role": "tumor_suppressor",
                    "evidence_strength": "strong"}],
               druggability_notes="PARP inhibitors",
               cellxgene_expression={"cell_type_count": 5},
               safety_assessment=safety_brca1)
    return G


_WEIGHTS = {
    "WEIGHT_BETWEENNESS": "0.25", "WEIGHT_DEGREE": "0.15",
    "WEIGHT_DISEASE": "0.35", "WEIGHT_DRUGGABILITY": "0.10",
    "WEIGHT_CELLXGENE": "0.15",
}


def _set_weights(monkeypatch):
    for k, v in _WEIGHTS.items():
        monkeypatch.setenv(k, v)


def test_safety_penalty_reduces_score(monkeypatch):
    _set_weights(monkeypatch)
    from src.network import compute_priority_scores
    # TP53 flagged (tier1), BRCA1 clean — identical otherwise.
    G = make_test_graph(safety_tp53=_safety(tier1=True), safety_brca1=_safety())
    scores = compute_priority_scores(G)
    tp53 = next(s for s in scores if s["gene"] == "TP53")
    brca1 = next(s for s in scores if s["gene"] == "BRCA1")
    assert tp53["composite"] < brca1["composite"]
    assert tp53["safety_flag"] is True
    assert brca1["safety_flag"] is False


def test_no_safety_penalty_when_not_flagged(monkeypatch):
    _set_weights(monkeypatch)
    from src.network import compute_priority_scores
    G = make_test_graph(safety_tp53=_safety(), safety_brca1=_safety())
    scores = compute_priority_scores(G)
    for s in scores:
        assert s["safety_penalty_applied"] is False
        assert s["safety_penalty"] == 1.0


def test_tier1_penalty_is_060(monkeypatch):
    _set_weights(monkeypatch)
    from src.network import compute_priority_scores
    G = make_test_graph(safety_tp53=_safety(tier1=True), safety_brca1=_safety())
    scores = compute_priority_scores(G)
    tp53 = next(s for s in scores if s["gene"] == "TP53")
    brca1 = next(s for s in scores if s["gene"] == "BRCA1")
    assert tp53["tier1_flag"] is True
    assert tp53["safety_penalty"] == 0.60
    # Identical inputs but for the penalty → exact 0.60 ratio.
    assert tp53["composite"] == pytest.approx(brca1["composite"] * 0.60)


def test_tier2_only_penalty_is_080(monkeypatch):
    _set_weights(monkeypatch)
    from src.network import compute_priority_scores
    G = make_test_graph(safety_tp53=_safety(tier2=True), safety_brca1=_safety())
    scores = compute_priority_scores(G)
    tp53 = next(s for s in scores if s["gene"] == "TP53")
    brca1 = next(s for s in scores if s["gene"] == "BRCA1")
    assert tp53["tier1_flag"] is False
    assert tp53["tier2_flag"] is True
    assert tp53["safety_penalty"] == 0.80
    assert tp53["composite"] == pytest.approx(brca1["composite"] * 0.80)


def test_tier1_precedence_over_tier2(monkeypatch):
    _set_weights(monkeypatch)
    from src.network import compute_priority_scores
    # Both tiers fire → tier 1 (0.60) wins.
    G = make_test_graph(safety_tp53=_safety(tier1=True, tier2=True))
    scores = compute_priority_scores(G)
    tp53 = next(s for s in scores if s["gene"] == "TP53")
    assert tp53["tier1_flag"] is True
    assert tp53["tier2_flag"] is True
    assert tp53["safety_penalty"] == 0.60


def test_tractability_is_the_druggability_signal_with_notes_fallback(monkeypatch):
    _set_weights(monkeypatch)
    from src.network import compute_priority_scores
    common = dict(
        node_type="target", confidence=1.0,
        disease_associations=[{"disease": "cancer", "role": "tumor_suppressor",
                               "evidence_strength": "strong"}],
        cellxgene_expression={"cell_type_count": 5}, safety_assessment=_safety(),
    )
    G = nx.MultiDiGraph()
    # A: structured tractability (Approved Drug → 1.0), no literature note.
    G.add_node("A", druggability_notes="",
               tractability={"score": 1.0, "top_bucket": "Approved Drug",
                             "modalities": ["small molecule"]}, **common)
    # B: no tractability → weak 0.2 fallback from the literature note.
    G.add_node("B", druggability_notes="some inhibitor", tractability={}, **common)
    scores = {s["gene"]: s for s in compute_priority_scores(G)}
    assert scores["A"]["tractability_score"] == 1.0
    assert scores["A"]["druggability_score"] == 1.0
    assert scores["B"]["tractability_score"] == 0.0
    assert scores["B"]["druggability_score"] == 0.2   # literature-note fallback
    # The graded structured signal outranks the binary note (all else equal).
    assert scores["A"]["composite"] > scores["B"]["composite"]


def test_go_bp_comembership_is_a_separate_edge():
    from src.network import build_target_network
    ann = {
        "A": {"pathways": ["Signaling by WNT", "muscle differentiation"],
              "pathway_details": [
                  {"name": "Signaling by WNT", "provenance": "structured_supported"},
                  {"name": "muscle differentiation", "provenance": "go_supported"}]},
        "B": {"pathways": ["Signaling by WNT"], "pathway_details": [
            {"name": "Signaling by WNT", "provenance": "structured_supported"}]},
        "C": {"pathways": ["muscle differentiation"], "pathway_details": [
            {"name": "muscle differentiation", "provenance": "go_supported"}]},
    }
    G = build_target_network(ann, include_interactor_nodes=False)
    # A–B share a Reactome pathway → pathway_comembership only.
    assert G.has_edge("A", "B", "pathway_comembership")
    assert not G.has_edge("A", "B", "go_bp_comembership")
    # A–C share a GO-BP term → go_bp_comembership only.
    assert G.has_edge("A", "C", "go_bp_comembership")
    assert not G.has_edge("A", "C", "pathway_comembership")
    assert G["A"]["C"]["go_bp_comembership"]["shared_go_bp"] == ["muscle differentiation"]


def test_go_bp_split_is_score_neutral(monkeypatch):
    # Splitting GO-BP into its own edge must not change any composite: a pair
    # sharing one term is equally connected whether that term is Reactome or GO-BP,
    # and centrality runs on the multiplicity-collapsed nx.Graph(G).
    _set_weights(monkeypatch)
    from src.network import build_target_network, compute_priority_scores

    def graph(prov):
        ann = {g: {"confidence": 1.0, "pathways": ["X"],
                   "pathway_details": [{"name": "X", "provenance": prov}]}
               for g in ("A", "B")}
        return build_target_network(ann, include_interactor_nodes=False)

    reac = {s["gene"]: s["composite"]
            for s in compute_priority_scores(graph("structured_supported"))}
    go = {s["gene"]: s["composite"]
          for s in compute_priority_scores(graph("go_supported"))}
    assert reac == go and reac["A"] == pytest.approx(go["A"])


def test_only_target_nodes_scored():
    from src.network import compute_priority_scores
    G = make_test_graph()
    G.add_node("MDM2", node_type="interactor", confidence=None)
    scores = compute_priority_scores(G)
    genes = [s["gene"] for s in scores]
    assert "MDM2" not in genes
    assert "TP53" in genes
    assert "BRCA1" in genes


def test_status_columns_only_when_records_carry_statuses():
    from src.network import build_target_network, compute_priority_scores

    plain = {"A": {"confidence": 0.9}}
    assert not any(k.startswith("status_")
                   for k in compute_priority_scores(build_target_network(plain))[0])
    tagged = {"A": {"confidence": 0.9, "evidence_status": {"gtex": "failed"}}}
    row = compute_priority_scores(build_target_network(tagged))[0]
    assert row["status_gtex"] == "failed"
    assert row["status_string"] == "unavailable"


# --- scoring_graph (plan Step 4a) ---

def _scores_by_gene(G):
    from src.network import compute_priority_scores
    return {s["gene"]: (s["betweenness"], s["degree"], s["composite"])
            for s in compute_priority_scores(G)}


def _panel():
    from src.network import build_target_network
    return build_target_network({
        "A": {"confidence": 0.9, "pathways": ["P1"]},
        "B": {"confidence": 0.9, "pathways": ["P1", "P2"]},
        "C": {"confidence": 0.9, "pathways": ["P2"]},
        "ISO": {"confidence": 0.9},
    })


def test_scoring_graph_keeps_isolated_targets():
    from src.network import scoring_graph
    assert "ISO" in scoring_graph(_panel())


def test_scoring_graph_matches_legacy_projection_when_unfiltered():
    import networkx as nx
    from src.network import scoring_graph
    G = _panel()
    H, legacy = scoring_graph(G), nx.Graph(G)
    assert list(H.nodes) == list(legacy.nodes)
    assert set(map(frozenset, H.edges)) == set(map(frozenset, legacy.edges))


def test_new_edge_type_changes_no_score():
    G = _panel()
    before = _scores_by_gene(G)
    G.add_edge("A", "ISO", key="co_alteration", type="co_alteration")
    assert _scores_by_gene(G) == before


def test_new_node_type_changes_no_score():
    G = _panel()
    before = _scores_by_gene(G)
    G.add_node("drug:X", node_type="drug")
    G.add_edge("A", "drug:X", key="targets", type="direct_interaction")
    assert _scores_by_gene(G) == before


def test_edge_types_are_configurable():
    from src.network import configured_edge_types, scoring_graph
    G = _panel()
    only_string = scoring_graph(G, configured_edge_types("string_interaction"))
    assert only_string.number_of_edges() == 0
    assert configured_edge_types("") == configured_edge_types(
        "pathway_comembership,go_bp_comembership,direct_interaction,string_interaction")

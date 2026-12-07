"""Tests for the self-contained HTML report generator (scripts/generate_report.py).

Writes a minimal run directory (final_annotations.json + prioritized_targets.tsv,
optionally plots/ and the cytoscape export) into tmp_path, renders the report, and
asserts the top-level tabs, per-gene content, priority table, network payload,
plots (base64 vs. placeholder), and pathway matrix.
"""

import base64
import json

import pytest

from scripts.generate_report import generate_report

# A 1×1 transparent PNG — enough to exercise base64 embedding of a real image.
_PNG_1x1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _write_run(run_dir, annotations, tsv_rows, plots=None, cytoscape=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "final_annotations.json").write_text(
        json.dumps(annotations), encoding="utf-8"
    )
    header = "gene\tcomposite\tsafety_flag\tconfidence\n"
    body = "".join(
        f"{g}\t{comp}\t{annotations[g]['safety_assessment'].get('safety_flag', False)}"
        f"\t{annotations[g]['confidence']}\n"
        for g, comp in tsv_rows
    )
    (run_dir / "prioritized_targets.tsv").write_text(header + body, encoding="utf-8")

    if plots:
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for name in plots:
            (plots_dir / name).write_bytes(_PNG_1x1)
    if cytoscape is not None:
        (run_dir / "target_network_cytoscape.json").write_text(
            json.dumps(cytoscape), encoding="utf-8"
        )


def _cytoscape_fixture():
    return {
        "elements": {
            "nodes": [
                {"data": {"id": "MYCN", "node_type": "target"}},
                {"data": {"id": "CD276", "node_type": "target"}},
                {"data": {"id": "MDM2", "node_type": "interactor"}},
            ],
            "edges": [
                {"data": {"source": "MYCN", "target": "CD276",
                          "type": "pathway_comembership"}},
                {"data": {"source": "MYCN", "target": "CD276",
                          "type": "direct_interaction"}},
                {"data": {"source": "MYCN", "target": "MDM2",
                          "type": "string_interaction"}},
            ],
        }
    }


@pytest.fixture
def annotations():
    return {
        "MYCN": {
            "gene_symbol": "MYCN",
            "functions": ["transcription activator"],
            "pathways": ["Signaling by WNT", "NON-CANONICAL: Ferroptosis"],
            "pathway_details": [
                {"name": "Signaling by WNT", "reactome_id": "R-HSA-195721",
                 "go_id": None, "provenance": "structured_supported",
                 "supporting_evidence": "MYCN activates canonical WNT target genes"},
                {"name": "muscle cell differentiation", "reactome_id": None,
                 "go_id": "GO:0042692", "provenance": "go_supported",
                 "supporting_evidence": "MYCN represses muscle differentiation"},
                {"name": "Cell Cycle", "reactome_id": "R-HSA-1640170",
                 "go_id": None, "provenance": "structured_unsupported",
                 "supporting_evidence": ""},
                {"name": "apoptotic process", "reactome_id": None,
                 "go_id": "GO:0006915", "provenance": "go_unsupported",
                 "supporting_evidence": ""},
                {"name": "NON-CANONICAL: Ferroptosis", "reactome_id": None,
                 "go_id": None, "provenance": "literature_only",
                 "supporting_evidence": "ferroptosis induced upon MYCN knockdown"},
            ],
            "cellular_states": ["nucleus", "CellxGene: chromaffin cell"],
            "disease_associations": [
                {"disease": "neuroblastoma", "role": "oncogene",
                 "evidence_strength": "strong"},
            ],
            "interactors": ["USF1", "CDK2"],
            "druggability_notes": "fadraciclib shows response",
            "tractability": {
                "score": 0.9, "top_bucket": "Advanced Clinical",
                "modalities": ["small molecule", "antibody"],
                "buckets": [
                    {"id": "Advanced Clinical", "modality": "SM"},
                    {"id": "High-Quality Pocket", "modality": "SM"},
                    {"id": "GO CC high conf", "modality": "AB"},
                ],
            },
            "confidence": 0.84,
            "source_pmids": ["42233020", "42255978"],
            "source_count": 2,
            "merged_at": "2026-07-06T16:27:53Z",
            "safety_assessment": {
                "safety_flag": True,
                "tier1_flag": True,
                "tier2_flag": False,
                "tier1_high_tissues": {"Liver": 42.5},
                "safety_penalty": 0.60,
            },
            "cellxgene_expression": {
                "cell_type_count": 44, "tissue": "adrenal gland",
                "census_version": "2024-07-01",
                "top_cell_types": [{"cell_type": "chromaffin cell", "mean_expr": 0.0498}],
            },
        },
        "CD276": {
            "gene_symbol": "CD276",
            "functions": ["immune checkpoint"],
            "known_drugs": [
                {"id": "CHEMBL1", "name": "Enoblituzumab",
                 "drug_type": "Antibody", "max_stage": "PHASE_2_3"},
                {"id": "CHEMBL2", "name": "8H9 131I",
                 "drug_type": "Unknown", "max_stage": "PHASE_1"},
            ],
            "pathways": ["Signaling by WNT", "Immune System"],
            "pathway_details": [
                {"name": "Signaling by WNT", "reactome_id": "R-HSA-195721",
                 "go_id": None, "provenance": "structured_unsupported",
                 "supporting_evidence": ""},
                {"name": "T cell activation", "reactome_id": None,
                 "go_id": "GO:0042110", "provenance": "go_supported",
                 "supporting_evidence": "B7-H3 modulates T cell activation"},
            ],
            "cellular_states": ["cell surface"],
            "disease_associations": [
                {"disease": "neuroblastoma", "role": "therapeutic_target",
                 "evidence_strength": "moderate"},
            ],
            "interactors": [],
            "druggability_notes": "",
            "confidence": 0.70,
            "source_pmids": ["42270195"],
            "source_count": 1,
            "merged_at": "2026-07-06T16:28:10Z",
            "safety_assessment": {"safety_flag": False},
            "cellxgene_expression": {},
        },
    }


def _render(tmp_path, annotations, order=None, **kw):
    order = order or [("MYCN", 0.65), ("CD276", 0.47)]
    run_dir = tmp_path / "runs" / "20260706_122549"
    _write_run(run_dir, annotations, order, **kw)
    return generate_report(run_dir).read_text(encoding="utf-8")


def test_report_written_and_self_contained(tmp_path, annotations):
    html = _render(tmp_path, annotations, cytoscape=_cytoscape_fixture())
    assert "BioAnnot Annotation Report" in html
    assert "<link" not in html
    # The ONLY external reference is the D3 CDN script; data is inlined.
    assert html.count("<script src=") == 1
    assert "cdnjs.cloudflare.com/ajax/libs/d3" in html
    assert "window.__NETWORK__ =" in html


def test_top_level_tabs_render(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    for sec in ("genes", "priority", "network", "plots", "matrix"):
        assert f"data-sec='{sec}'" in html
        assert f"id='sec-{sec}'" in html
    for label in ("Priority Ranking", "Network Graph", "Plots", "Pathway Matrix"):
        assert label in html


def test_report_contains_gene_symbols_and_count(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    assert "MYCN" in html and "CD276" in html
    assert "Genes: <b>2</b>" in html


def test_report_has_pmid_and_genecards_links(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    assert "https://pubmed.ncbi.nlm.nih.gov/42233020/" in html
    assert "https://pubmed.ncbi.nlm.nih.gov/42270195/" in html
    assert "https://www.genecards.org/cgi-bin/carddisp.pl?gene=USF1" in html


def test_report_tier1_safety_banner(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    assert "VITAL ORGAN EXPRESSION" in html
    assert "Liver: 42.5 TPM" in html
    assert "safety-tier1" in html


def test_report_noncanonical_and_cellxgene_styling(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    assert "class='noncanon'" in html and "Ferroptosis" in html
    assert "class='cellxgene'" in html and "chromaffin cell" in html


def test_priority_ranking_table_sortable_with_tiers(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    assert "rank-table" in html
    assert "onclick='sortTable(this)'" in html
    # MYCN is tier-1 (red cell), CD276 clean (green cell).
    assert "tier-tier1" in html and "tier-clean" in html
    for col in ("Betweenness", "Degree", "Disease Score", "CellxGene Score", "Penalty"):
        assert col in html


def test_network_payload_inlined_with_edge_colors(tmp_path, annotations):
    html = _render(tmp_path, annotations, cytoscape=_cytoscape_fixture())
    # Data embedded (not fetched), so it survives a file:// open.
    payload = json.loads(
        html.split("window.__NETWORK__ = ", 1)[1].split(";</script>", 1)[0]
    )
    ids = {n["id"] for n in payload["nodes"]}
    assert {"MYCN", "CD276", "MDM2"} <= ids
    edge_colors = {l["color"] for l in payload["links"]}
    assert {"#028090", "#0D2B55", "#94A3B8"} <= edge_colors
    # Node color reflects safety tier (MYCN tier-1 red).
    mycn = next(n for n in payload["nodes"] if n["id"] == "MYCN")
    assert mycn["color"] == "#DC2626" and mycn["kind"] == "target"


def test_network_placeholder_when_cytoscape_absent(tmp_path, annotations):
    html = _render(tmp_path, annotations)  # no cytoscape file
    assert "window.__NETWORK__ = null" in html
    assert "export_cytoscape.py" in html


def test_plots_embedded_as_base64(tmp_path, annotations):
    html = _render(
        tmp_path, annotations,
        plots=["target_network.png", "score_breakdown.png",
               "pathway_heatmap.png", "cellxgene_expression.png"],
    )
    assert "data:image/png;base64," in html
    assert "Target Interaction Network" in html
    assert "Score Breakdown by Gene" in html
    # All four present → no placeholder text.
    assert "to generate this plot" not in html


def test_plot_placeholders_when_pngs_absent(tmp_path, annotations):
    html = _render(tmp_path, annotations)  # no plots/ dir
    # One placeholder per known plot (4).
    assert html.count("to generate this plot") == 4
    assert "visualize_network.py" in html


def test_pathway_matrix_five_tier_provenance(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    matrix = html.split("id='sec-matrix'", 1)[1].split("</section>", 1)[0]
    assert "matrix-wrap" in matrix
    assert "Signaling by WNT" in matrix           # shared column
    # Section headers + the divider between confirmed and audit blocks.
    assert "Literature-confirmed" in matrix
    assert "Unconfirmed (audit only)" in matrix
    assert "divcol" in matrix
    # All five provenance tiers are exercised by the fixture and rendered.
    for cls in ("t-ss", "t-gs", "t-su", "t-gu", "t-lo"):
        assert cls in matrix
    # Supporting-evidence quotes surface as tooltips on the confirmed cells.
    assert "MYCN activates canonical WNT target genes" in matrix
    assert "B7-H3 modulates T cell activation" in matrix
    # Fixed tooltips for the unconfirmed / literature-only tiers (the disease word
    # tracks DISEASE_CONTEXT, so assert only the stable part here).
    assert "In OpenTargets but not supported by" in matrix and "literature" in matrix
    assert "In UniProt GO-BP but not supported by" in matrix
    assert "Named in literature, absent from structured sources" in matrix
    # literature_only pathways ARE now shown (unlike the old canonical-only matrix).
    assert "Ferroptosis" in matrix
    # Legend (solid-swatch labels) + tooltip container present.
    assert "OpenTargets pathway, literature-confirmed" in matrix
    assert "UniProt GO-BP pathway, literature-confirmed" in matrix
    assert "id='matrix-tip'" in matrix


def test_druggability_and_tractability_reported_separately(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    # PubMed literature-mined drug notes — its own labeled section.
    assert "Druggability — PubMed literature" in html
    assert "fadraciclib shows response" in html
    # OpenTargets structured tractability — a distinct section with its buckets.
    assert "Tractability — OpenTargets" in html
    assert "Advanced Clinical" in html          # a tractability bucket chip
    assert "tract-chip" in html
    # Priority table column relabeled from Druggability → Tractability.
    assert ">Tractability<" in html


def test_known_drugs_listed_from_opentargets(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    # A third, distinct drug-info section: actual named therapies + stage.
    assert "Known Drugs &amp; Candidates — OpenTargets" in html
    assert "Enoblituzumab" in html and "Antibody" in html
    assert "Phase 2/3" in html                      # PHASE_2_3 humanized
    assert "drug-table" in html
    # A gene with no known-drug data shows the empty-state, not a broken table.
    assert "No known drugs or clinical candidates." in html   # MYCN has none


def test_pathway_matrix_tooltip_tracks_disease_context():
    from scripts.generate_report import _render_pathway_matrix

    ann = {"G": {"pathway_details": [
        {"name": "P", "provenance": "structured_unsupported",
         "reactome_id": "R-HSA-1", "go_id": None, "supporting_evidence": ""},
        {"name": "Q", "provenance": "go_unsupported",
         "reactome_id": None, "go_id": "GO:0000001", "supporting_evidence": ""},
    ]}}
    html = _render_pathway_matrix(["G"], ann, "neuroblastoma")
    assert "In OpenTargets but not supported by neuroblastoma literature" in html
    assert "In UniProt GO-BP but not supported by neuroblastoma literature" in html
    # A different context re-labels the tooltips.
    html2 = _render_pathway_matrix(["G"], ann, "pulmonary fibrosis")
    assert "not supported by pulmonary fibrosis literature" in html2


def test_hash_routing_and_gene_selection(tmp_path, annotations):
    html = _render(tmp_path, annotations)
    assert "applyHash" in html and "hashchange" in html
    assert "selectGene('MYCN')" in html
    assert "data-gene='MYCN'" in html


def test_report_orders_genes_by_composite_desc(tmp_path, annotations):
    # Give CD276 the higher composite so order flips vs. dict order.
    html = _render(tmp_path, annotations, order=[("CD276", 0.90), ("MYCN", 0.20)])
    assert html.index("selectGene('CD276')") < html.index("selectGene('MYCN')")
    assert "class='tab active' data-gene='CD276'" in html


# --- report-only evidence sources (plan Steps 2–3) ---

def test_evidence_statuses_render_distinctly(tmp_path, annotations):
    annotations["MYCN"]["cbioportal"] = {"status": "not_profiled", "data": {"profiled": 0}}
    annotations["CD276"]["cbioportal"] = {"status": "observed_zero", "data": {
        "altered": 0, "profiled": 40, "frequency": 0.0, "study": "nbl"}}
    annotations["CD276"]["modality"] = {"modality_class": "antibody_accessible"}
    annotations["CD276"]["chembl"] = {"status": "unavailable", "data": {
        "direct_target_evidence": {}, "modality_class": "antibody_accessible",
        "note": "Few or no small-molecule records is expected for an antibody-class "
                "target and says nothing about druggability."}}
    html = _render(tmp_path, annotations)
    assert "not covered by this source&#x27;s assay" in html
    assert "measured — none found" in html
    assert "says nothing about druggability" in html
    assert "Report only — not used in the priority score." in html
    assert "sec-coalteration" not in html   # no analysis file → no tab


def test_coalteration_tab_when_analysis_present(tmp_path, annotations):
    run_dir = tmp_path / "runs" / "20260706_122549"
    run_dir.mkdir(parents=True)
    pair = {"gene_a": "CD276", "gene_b": "MYCN", "jointly_profiled": 50,
            "table": {"both": 9, "a_only": 1, "b_only": 2, "neither": 38},
            "eligible": True, "odds_ratio_corrected": 80.0,
            "or_ci95_corrected": [10.0, 600.0], "fisher_p": 1e-6, "q_value_bh": 1e-6,
            "significant_fdr": True, "tendency": "co-occurrence"}
    (run_dir / "cbioportal_pairwise.json").write_text(json.dumps({
        "cohort": {"study": "nbl", "patients": 50, "duplicate_samples_dropped": 3,
                   "cohort_policy": "one sample per patient", "min_jointly_profiled": 20,
                   "fdr_threshold": 0.1},
        "pairs": [pair],
        "sensitivity_analysis": {"label": "Sensitivity analysis: excluding 2 hypermutated",
                                 "excluded_samples": ["x"], "pairs": [pair]}}))
    html = _render(tmp_path, annotations)
    assert "data-sec='coalteration'" in html and "id='sec-coalteration'" in html
    assert "Haldane" in html and "Sensitivity analysis" in html
    assert "<tr class=flag>" in html


def test_cbioportal_per_type_denominators_render(tmp_path, annotations):
    annotations["MYCN"]["cbioportal"] = {"status": "ok", "data": {
        "altered": 1, "profiled": 59, "frequency": 1 / 59, "study": "nbl",
        "by_alteration_type": {
            "MUTATION_EXTENDED": {"status": "ok", "altered": 3, "profiled": 1076,
                                  "frequency": 3 / 1076},
            "COPY_NUMBER_ALTERATION": {"status": "ok", "altered": 11, "profiled": 59,
                                       "frequency": 11 / 59}}}}
    html = _render(tmp_path, annotations)
    assert "profiled for every alteration type" in html
    assert "Copy number (HOMDEL/AMP)" in html and "1076" in html

"""Grounded pathway selection over two structured sources + the literature.

Two ID-keyed structured sources feed pathways:
  * OpenTargets — ``{pathway, pathwayId}`` with Reactome stable IDs;
  * UniProt     — GO biological-process (aspect P) terms keyed by GO ID.

Both are offered to the PubMed extraction as a *candidate set*; the model returns
only the ones the abstracts implicate (each with a supporting quote).
``reconcile_pathways`` then sorts every pathway into one of five buckets:

  * ``structured_supported``   — OT Reactome ID AND selected by the literature;
  * ``structured_unsupported`` — OT Reactome ID, no literature support;
  * ``go_supported``           — UniProt GO-BP ID AND selected by the literature;
  * ``go_unsupported``         — UniProt GO-BP ID, no literature support;
  * ``literature_only``        — named in the text, absent from both sources.

The supported buckets and literature_only feed the network; the two *_unsupported
buckets are retained for audit but withheld from scoring — a structured association
the fetched literature never mentions is unverified by construction.
"""

import pytest

from src.merger import (
    PROVENANCE_GO_SUPPORTED,
    PROVENANCE_GO_UNSUPPORTED,
    PROVENANCE_LITERATURE_ONLY,
    PROVENANCE_STRUCTURED_SUPPORTED,
    PROVENANCE_STRUCTURED_UNSUPPORTED,
    reconcile_pathways,
    structured_pathways_from_opentargets,
    structured_pathways_from_uniprot,
)
from src.pathways import NON_CANONICAL_PREFIX

OT_MYOD1 = {"pathways": [
    {"pathway": "TGFBR3 expression", "pathwayId": "R-HSA-9839394"},
    {"pathway": "CHD1 and CHD2 subfamily", "pathwayId": "R-HSA-9943411"},
    {"pathway": "Myogenesis", "pathwayId": "R-HSA-525793"},
]}

UP_MYOD1 = {"go_terms": [
    {"id": "GO:0007519", "aspect": "P", "term": "skeletal muscle tissue development"},
    {"id": "GO:0045893", "aspect": "P",
     "term": "positive regulation of DNA-templated transcription"},
    {"id": "GO:0005634", "aspect": "C", "term": "nucleus"},                 # ignored (CC)
    {"id": "GO:0003700", "aspect": "F",
     "term": "DNA-binding transcription factor activity"},                  # ignored (MF)
]}

# No structured source for these reconcile calls.
NO_OT = {"pathways": []}
NO_GO = {"go_terms": []}

# Reference used for literature_only canonicalization.
REF = {"Signaling by WNT", "Interferon gamma signaling"}


def _by_name(merged: dict) -> dict:
    return {d["name"]: d for d in merged["pathway_details"]}


# --- structured_pathways_from_opentargets ---

def test_extracts_named_pathways_with_ids():
    out = structured_pathways_from_opentargets(OT_MYOD1)
    assert [p["name"] for p in out] == [
        "TGFBR3 expression", "CHD1 and CHD2 subfamily", "Myogenesis"]
    assert out[0]["reactome_id"] == "R-HSA-9839394"
    assert "provenance" not in out[0]


@pytest.mark.parametrize("payload", [None, {}, {"pathways": None}, {"pathways": []}])
def test_empty_payloads_yield_nothing(payload):
    assert structured_pathways_from_opentargets(payload) == []


@pytest.mark.parametrize("bad_id", ["", "GO:0006915", "R-MMU-525793", "525793", "R-HSA-"])
def test_entries_without_valid_reactome_id_are_dropped(bad_id):
    payload = {"pathways": [{"pathway": "Something", "pathwayId": bad_id}]}
    assert structured_pathways_from_opentargets(payload) == []


def test_unnamed_entry_dropped_and_duplicate_ids_collapsed():
    payload = {"pathways": [
        {"pathway": "", "pathwayId": "R-HSA-1"},
        {"pathway": "Myogenesis", "pathwayId": "R-HSA-525793"},
        {"pathway": "Myogenesis (dup)", "pathwayId": "R-HSA-525793"},
    ]}
    out = structured_pathways_from_opentargets(payload)
    assert [p["name"] for p in out] == ["Myogenesis"]


# --- structured_pathways_from_uniprot (GO biological process) ---

def test_uniprot_keeps_only_biological_process_go():
    out = structured_pathways_from_uniprot(UP_MYOD1)
    assert [p["name"] for p in out] == [
        "skeletal muscle tissue development",
        "positive regulation of DNA-templated transcription",
    ]
    assert out[0]["go_id"] == "GO:0007519"
    assert "provenance" not in out[0]


@pytest.mark.parametrize("payload", [None, {}, {"go_terms": None}, {"go_terms": []}])
def test_uniprot_empty_payloads_yield_nothing(payload):
    assert structured_pathways_from_uniprot(payload) == []


@pytest.mark.parametrize("bad_id", ["", "0007519", "GO:12345", "R-HSA-525793", "GO:00075190"])
def test_uniprot_bad_go_id_dropped(bad_id):
    # Identity is the GO ID; a malformed one is no more trustworthy than a name.
    payload = {"go_terms": [{"id": bad_id, "aspect": "P", "term": "x"}]}
    assert structured_pathways_from_uniprot(payload) == []


def test_uniprot_duplicate_go_ids_collapsed():
    payload = {"go_terms": [
        {"id": "GO:0007519", "aspect": "P", "term": "skeletal muscle tissue development"},
        {"id": "GO:0007519", "aspect": "P", "term": "dup"},
    ]}
    out = structured_pathways_from_uniprot(payload)
    assert [p["name"] for p in out] == ["skeletal muscle tissue development"]


# --- reconcile_pathways: OpenTargets buckets ---

def test_structured_supported_when_literature_selects_candidate():
    merged = {}
    lit = [{"pathway": "Myogenesis", "supporting_evidence": "MYOD1 initiates myogenesis"}]
    reconcile_pathways(merged, OT_MYOD1, NO_GO, lit, REF)
    d = _by_name(merged)["Myogenesis"]
    assert d["provenance"] == PROVENANCE_STRUCTURED_SUPPORTED
    assert d["reactome_id"] == "R-HSA-525793"
    assert d["go_id"] is None
    assert d["supporting_evidence"] == "MYOD1 initiates myogenesis"
    assert "Myogenesis" in merged["pathways"]


def test_structured_unsupported_when_no_literature_backing():
    merged = {}
    reconcile_pathways(merged, OT_MYOD1, NO_GO, [], REF)
    d = _by_name(merged)
    for name in ("TGFBR3 expression", "CHD1 and CHD2 subfamily", "Myogenesis"):
        assert d[name]["provenance"] == PROVENANCE_STRUCTURED_UNSUPPORTED
        assert d[name]["reactome_id"]
        assert d[name]["supporting_evidence"] == ""
    assert merged["pathways"] == []


# --- reconcile_pathways: UniProt GO buckets ---

def test_go_supported_when_literature_selects_go_term():
    merged = {}
    lit = [{"pathway": "skeletal muscle tissue development",
            "supporting_evidence": "MYOD1 drives skeletal muscle differentiation"}]
    reconcile_pathways(merged, NO_OT, UP_MYOD1, lit, REF)
    d = _by_name(merged)["skeletal muscle tissue development"]
    assert d["provenance"] == PROVENANCE_GO_SUPPORTED
    assert d["go_id"] == "GO:0007519"
    assert d["reactome_id"] is None
    assert d["supporting_evidence"].startswith("MYOD1")
    assert "skeletal muscle tissue development" in merged["pathways"]


def test_go_unsupported_when_no_literature_backing():
    merged = {}
    reconcile_pathways(merged, NO_OT, UP_MYOD1, [], REF)
    d = _by_name(merged)
    for name in ("skeletal muscle tissue development",
                 "positive regulation of DNA-templated transcription"):
        assert d[name]["provenance"] == PROVENANCE_GO_UNSUPPORTED
        assert d[name]["go_id"]
    # go_unsupported is withheld from the network, like structured_unsupported.
    assert merged["pathways"] == []


def test_go_terms_never_noncanonical_flagged():
    # A GO name absent from the Reactome reference is still trusted by its GO ID.
    merged = {}
    lit = [{"pathway": "skeletal muscle tissue development", "supporting_evidence": "q"}]
    reconcile_pathways(merged, NO_OT, UP_MYOD1, lit, set())  # empty Reactome ref
    assert not any(p.startswith(NON_CANONICAL_PREFIX) for p in merged["pathways"])
    assert "skeletal muscle tissue development" in merged["pathways"]


def test_opentargets_wins_go_name_collision():
    # A GO term whose name an OpenTargets Reactome pathway already covers is skipped.
    merged = {}
    ot = {"pathways": [{"pathway": "Myogenesis", "pathwayId": "R-HSA-525793"}]}
    up = {"go_terms": [{"id": "GO:0007519", "aspect": "P", "term": "myogenesis"}]}
    reconcile_pathways(merged, ot, up, [], REF)
    myo = [d for d in merged["pathway_details"] if d["name"].lower() == "myogenesis"]
    assert len(myo) == 1
    assert myo[0]["reactome_id"] == "R-HSA-525793"   # the OT entry, not the GO one
    assert myo[0]["go_id"] is None


# --- reconcile_pathways: literature_only + all sources together ---

def test_literature_only_when_named_outside_both_sources():
    merged = {}
    lit = [{"pathway": "Signaling by WNT", "supporting_evidence": "activates WNT"}]
    reconcile_pathways(merged, OT_MYOD1, UP_MYOD1, lit, REF)
    d = _by_name(merged)["Signaling by WNT"]
    assert d["provenance"] == PROVENANCE_LITERATURE_ONLY
    assert d["reactome_id"] is None and d["go_id"] is None
    assert "Signaling by WNT" in merged["pathways"]


def test_all_five_buckets_together():
    merged = {}
    lit = [
        {"pathway": "Myogenesis", "supporting_evidence": "q-ot"},
        {"pathway": "skeletal muscle tissue development", "supporting_evidence": "q-go"},
        {"pathway": "Signaling by WNT", "supporting_evidence": "q-lit"},
    ]
    reconcile_pathways(merged, OT_MYOD1, UP_MYOD1, lit, REF)
    prov = {d["name"]: d["provenance"] for d in merged["pathway_details"]}
    assert prov["Myogenesis"] == PROVENANCE_STRUCTURED_SUPPORTED
    assert prov["TGFBR3 expression"] == PROVENANCE_STRUCTURED_UNSUPPORTED
    assert prov["skeletal muscle tissue development"] == PROVENANCE_GO_SUPPORTED
    assert prov["positive regulation of DNA-templated transcription"] == \
        PROVENANCE_GO_UNSUPPORTED
    assert prov["Signaling by WNT"] == PROVENANCE_LITERATURE_ONLY
    # Network feed = both supported buckets + literature_only; both unsupported held.
    assert merged["pathways"] == [
        "Myogenesis", "skeletal muscle tissue development", "Signaling by WNT"]


def test_candidate_match_is_case_insensitive():
    merged = {}
    lit = [{"pathway": "MYOGENESIS", "supporting_evidence": "q"}]
    reconcile_pathways(merged, OT_MYOD1, NO_GO, lit, REF)
    d = _by_name(merged)["Myogenesis"]
    assert d["provenance"] == PROVENANCE_STRUCTURED_SUPPORTED
    assert merged["pathways"].count("Myogenesis") == 1
    assert "MYOGENESIS" not in merged["pathways"]


def test_literature_only_noncanonical_flagged_against_reference():
    merged = {}
    lit = [{"pathway": "MYOD1-VEGF axis", "supporting_evidence": "q"}]
    reconcile_pathways(merged, NO_OT, NO_GO, lit, set())
    name = merged["pathway_details"][0]["name"]
    assert name.startswith(NON_CANONICAL_PREFIX)
    assert merged["pathways"] == [name]


def test_literature_only_canonical_not_flagged():
    merged = {}
    lit = [{"pathway": "Signaling by WNT", "supporting_evidence": "q"}]
    reconcile_pathways(merged, NO_OT, NO_GO, lit, REF)
    assert merged["pathways"] == ["Signaling by WNT"]
    assert not merged["pathway_details"][0]["name"].startswith(NON_CANONICAL_PREFIX)


def test_cd276_no_candidates_all_literature_only():
    # CD276's real case: no OT pathways and no usable GO-BP terms, so anything the
    # text supports is literature_only — and had to be quoted to appear at all.
    merged = {}
    lit = [{"pathway": "Interferon gamma signaling",
            "supporting_evidence": "IFN-gamma induces B7-H3"}]
    reconcile_pathways(merged, NO_OT, NO_GO, lit, REF)
    assert merged["pathways"] == ["Interferon gamma signaling"]
    assert merged["pathway_details"][0]["provenance"] == PROVENANCE_LITERATURE_ONLY


def test_empty_inputs_yield_empty_record():
    merged = {"pathways": ["stale"]}
    reconcile_pathways(merged, NO_OT, NO_GO, [], set())
    assert merged["pathways"] == []
    assert merged["pathway_details"] == []


def test_duplicate_literature_selections_deduped():
    merged = {}
    lit = [
        {"pathway": "Signaling by WNT", "supporting_evidence": "q1"},
        {"pathway": "signaling by wnt", "supporting_evidence": "q2"},
    ]
    reconcile_pathways(merged, NO_OT, NO_GO, lit, REF)
    assert merged["pathways"] == ["Signaling by WNT"]


# --- candidate assembly: both structured sources reach the PubMed selection ---

@pytest.mark.asyncio
async def test_go_terms_added_to_pubmed_candidate_set(monkeypatch, tmp_path):
    """run_extract_stage offers OT Reactome names AND UniProt GO-BP names to the
    PubMed grounded selection, OT first, GO cellular-component/molecular-function
    aspects excluded."""
    from unittest.mock import AsyncMock

    import pipeline
    from src.config import PipelineConfig

    captured = {}

    async def fake_extract(gene, text, pmids, disease_focus=True, pathway_candidates=None):
        captured["candidates"] = pathway_candidates
        return {"gene_symbol": gene, "confidence": 0.9, "pathways": []}, {}

    monkeypatch.setattr(pipeline, "extract_from_text", fake_extract)
    monkeypatch.setattr(pipeline, "extract_from_uniprot",
                        AsyncMock(return_value=({"gene_symbol": "MYOD1", "confidence": 0.9}, {})))
    monkeypatch.setattr(pipeline, "extract_from_opentargets",
                        AsyncMock(return_value=({"gene_symbol": "MYOD1", "confidence": 0.9}, {})))
    monkeypatch.setattr(pipeline, "RUN_DIR", tmp_path)
    (tmp_path / "raw").mkdir()

    fetched = {"pubmed_text": "abstracts", "pmids": [],
               "uniprot": UP_MYOD1, "opentargets": OT_MYOD1}
    await pipeline.run_extract_stage("MYOD1", fetched, PipelineConfig())

    cand = captured["candidates"]
    assert cand[:3] == ["TGFBR3 expression", "CHD1 and CHD2 subfamily", "Myogenesis"]
    assert "skeletal muscle tissue development" in cand
    assert "positive regulation of DNA-templated transcription" in cand
    assert "nucleus" not in cand  # GO cellular-component excluded


# --- the shape contract between run_gene and reconcile_pathways ---

@pytest.mark.asyncio
async def test_run_gene_categorizes_pathways(monkeypatch, tmp_path):
    """End-to-end through run_gene with realistic OpenTargets + UniProt + literature.

    Exercises the seam the unit tests can't: run_gene builds the reconcile args from
    the extract stage's return and the cached OT/UniProt payloads.
    """
    from unittest.mock import AsyncMock, Mock

    import pipeline
    from src.config import PipelineConfig

    monkeypatch.setattr(pipeline, "ANNOTATIONS_JSONL", tmp_path / "ann.jsonl")
    monkeypatch.setattr(pipeline, "read_cache", Mock(return_value=None))
    monkeypatch.setattr(pipeline, "read_raw_cache", Mock(return_value=None))
    monkeypatch.setattr(pipeline, "_reactome_ref", lambda: {"Signaling by WNT"})
    captured = {}
    monkeypatch.setattr(
        pipeline, "write_raw_cache",
        lambda g, c, e, ot=None, lit=None, uniprot_go=None, tractability=None,
        known_drugs=None:
            captured.update(ot_pathways=ot, literature_pathways=lit,
                            uniprot_go=uniprot_go, tractability=tractability))
    monkeypatch.setattr(pipeline, "write_cache", Mock())
    monkeypatch.setattr(pipeline, "run_fetch_stage", AsyncMock(return_value={
        "pubmed_text": "", "pmids": [], "uniprot": UP_MYOD1, "opentargets": OT_MYOD1,
    }))
    literature = [
        {"pathway": "Myogenesis", "supporting_evidence": "drives myogenesis"},
        {"pathway": "skeletal muscle tissue development", "supporting_evidence": "muscle diff"},
        {"pathway": "Signaling by WNT", "supporting_evidence": "activates WNT"},
    ]
    monkeypatch.setattr(pipeline, "run_extract_stage", AsyncMock(
        return_value=([{"gene_symbol": "MYOD1", "confidence": 0.9}], [{}], literature)))
    monkeypatch.setattr(pipeline, "run_merge_stage", AsyncMock(
        return_value=({"gene_symbol": "MYOD1", "pathways": ["ignored by reconcile"]},
                      None)))
    monkeypatch.setattr(pipeline, "run_enrich_stage",
                        AsyncMock(side_effect=lambda g, m, c: m))

    result = await pipeline.run_gene("MYOD1", PipelineConfig(), pipeline.RunStats())

    # supported (OT + GO) + literature_only feed the flat list; unsupported withheld.
    assert result["pathways"] == [
        "Myogenesis", "skeletal muscle tissue development", "Signaling by WNT"]
    provs = {d["name"]: d["provenance"] for d in result["pathway_details"]}
    assert provs["Myogenesis"] == PROVENANCE_STRUCTURED_SUPPORTED
    assert provs["TGFBR3 expression"] == PROVENANCE_STRUCTURED_UNSUPPORTED
    assert provs["skeletal muscle tissue development"] == PROVENANCE_GO_SUPPORTED
    assert provs["positive regulation of DNA-templated transcription"] == \
        PROVENANCE_GO_UNSUPPORTED
    assert provs["Signaling by WNT"] == PROVENANCE_LITERATURE_ONLY
    # The raw cache stores each source's native shape.
    assert captured["ot_pathways"] == OT_MYOD1["pathways"]
    assert captured["literature_pathways"] == literature
    assert captured["uniprot_go"] == UP_MYOD1["go_terms"]

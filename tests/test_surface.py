"""V2 Phase 2 — deterministic, report-only surface evidence (offline fixtures).

Expected results per validation gene were written before the builder:
docs/experiments/2026-12-phase2/expectations.md.
"""

import asyncio
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from src import llm
from src.cache.fields import CONFIG_FIELD_LAYERS
from src.cache.layers import CachePolicy
from src.fetchers import surface as sf
from src.gene_identity import related_antigens
from src.orchestrator import SCORED_FIELDS
from scripts.report_sections import render_surface_section
from src.surface import SAMPLE_TYPE_WORDS, build_surface_evidence, topology_class
from tests.pipeline_fakes import config as make_config, import_pipeline

pipeline = import_pipeline()
FIX = Path(__file__).parent / "fixtures" / "surface"
GENES = ("CD276", "GPC2", "FGFR4", "TNFRSF17", "GPRC5D", "MYCN", "B4GALNT1")
ENSEMBL = {"CD276": "ENSG00000103855", "GPC2": "ENSG00000213420",
           "FGFR4": "ENSG00000160867", "TNFRSF17": "ENSG00000048462",
           "GPRC5D": "ENSG00000111291", "MYCN": "ENSG00000134323",
           "B4GALNT1": "ENSG00000135454"}
CSPA_ROWS = json.loads((FIX / "cspa_rows.json").read_text())


def _up(gene):
    return sf.parse_uniprot_topology(json.loads((FIX / f"{gene}_uniprot.json").read_text()),
                                     "2026_04")


def _hpa(gene):
    return sf.parse_hpa_xml((FIX / f"{gene}_hpa.xml").read_bytes())


def _cspa(accession):
    entry = CSPA_ROWS.get(accession)
    if not entry:
        return {}
    return {"accession": accession, "dataset": sf.CSPA_VERSION,
            "category": entry["category"],
            "detections": [{"experiment_tag": r["Experiment tag"],
                            "protein_probability": r["protein probability"],
                            "unique_peptides": r["num unique peps"]} for r in entry["rows"]]}


def _build(gene):
    up = _up(gene)
    return build_surface_evidence(gene, up, _hpa(gene), _cspa(up["accession"]) or None,
                                  sf.load_cspa_context(), related_antigens(gene))


def _status(ev):
    return tuple(ev[f]["status"] for f in ("membrane_localization",
                                           "extracellular_accessibility",
                                           "tissue_protein_expression",
                                           "verified_surface_expression"))


# --- expected result per validation gene (stated in expectations.md) --------

EXPECTED = {
    #           (membrane, extracellular, tissue IHC, verified CSPA), topology, ECD
    "CD276":    (("ok", "ok", "ok", "ok"), "single_pass_i", True),
    "GPC2":     (("ok", "ok", "unavailable", "unavailable"), "gpi_anchored", True),
    "FGFR4":    (("ok", "ok", "ok", "ok"), "single_pass_i", True),
    "TNFRSF17": (("ok", "ok", "unavailable", "ok"), "single_pass_iii", True),
    "GPRC5D":   (("ok", "ok", "ok", "unavailable"), "multi_pass", True),
    "MYCN":     (("ok", "unavailable", "unavailable", "unavailable"),
                 "no_membrane_topology", None),
    "B4GALNT1": (("ok", "ok", "ok", "unavailable"), "single_pass_ii", False),
}


@pytest.mark.parametrize("gene", GENES)
def test_validation_gene_matches_stated_expectation(gene):
    ev = _build(gene)
    statuses, cls, ecd = EXPECTED[gene]
    assert _status(ev) == statuses
    assert topology_class(_up(gene)) == cls
    assert (ev["extracellular_accessibility"]["data"] or {}).get("extracellular_domain") == ecd


def test_gpi_anchor_is_not_scored_as_non_surface():
    ex = _build("GPC2")["extracellular_accessibility"]
    assert ex["status"] == "ok"
    assert ex["data"]["transmembrane_segments"] == 0
    assert ex["data"]["extracellular_domain"] is True
    assert "GPI" in ex["data"]["basis"]


def test_golgi_lumenal_enzyme_is_not_called_extracellular():
    ex = _build("B4GALNT1")["extracellular_accessibility"]["data"]
    assert ex["extracellular_domain"] is False and "Lumenal" in ex["basis"]


def test_missing_annotation_is_unavailable_never_negative():
    ev = _build("MYCN")
    assert ev["extracellular_accessibility"]["status"] == "unavailable"
    assert "not evidence of absence" in ev["extracellular_accessibility"]["reason"]
    assert "not evidence of absence" in ev["verified_surface_expression"]["reason"]
    assert ev["membrane_localization"]["data"]["plasma_membrane_annotated"] is False


@pytest.mark.parametrize("gene", ("GPRC5D", "B4GALNT1"))
def test_hpa_ihc_never_fills_verified_surface_expression(gene):
    ev = _build(gene)
    assert ev["tissue_protein_expression"]["status"] == "ok"
    assert ev["verified_surface_expression"]["status"] == "unavailable"
    # Even with IHC "membranous" staining, field 4 has only CSPA observations.
    for g in GENES:
        obs = (_build(g)["verified_surface_expression"]["data"] or {}).get("observations", [])
        assert all(o["source"] == "CSPA" for o in obs)


def test_cell_line_evidence_is_labelled_as_cell_line():
    for gene in ("FGFR4", "TNFRSF17"):
        obs = _build(gene)["verified_surface_expression"]["data"]["observations"]
        assert {o["context"]["sample_type"] for o in obs} == {"cell line"}
    hpa_if = [o for o in _build("TNFRSF17")["membrane_localization"]["data"]["observations"]
              if o["assay"] == "ICC/IF"]
    assert hpa_if and all(o["context"]["sample_type"] == "cell line" for o in hpa_if)
    for gene in GENES:
        for name in ("membrane_localization", "tissue_protein_expression",
                     "verified_surface_expression"):
            for o in (_build(gene)[name]["data"] or {}).get("observations", []):
                assert "patient" not in o["context"]["sample_type"]


def test_every_observation_records_provenance_and_context():
    keys = {"source", "source_version", "source_id", "assay", "reliability", "context"}
    for gene in GENES:
        ev = _build(gene)
        for name in ("membrane_localization", "extracellular_accessibility",
                     "tissue_protein_expression", "verified_surface_expression"):
            for o in (ev[name]["data"] or {}).get("observations", []):
                assert keys <= set(o) and o["source_version"]
                assert {"species", "tissue", "cell_type_or_line", "disease"} <= set(o["context"])


def test_open_questions_always_listed():
    for gene in GENES:
        qs = " ".join(_build(gene)["open_questions"])
        assert "Antigen density" in qs and "patient samples" in qs


def test_gd2_is_a_related_antigen_not_surface_evidence():
    ev = _build("B4GALNT1")
    assert [r["antigen"] for r in ev["related_antigens"]] == ["GD2"]
    assert "not surface evidence" in ev["related_antigens"][0]["note"]
    assert "GD2" not in json.dumps({k: ev[k] for k in ev if k != "related_antigens"})


# --- fetchers: statuses ------------------------------------------------------

def _client(status, body=b"", headers=None):
    return httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(status, content=body, headers=headers or {})))


def test_hpa_not_in_atlas_is_empty_but_server_error_raises():
    assert asyncio.run(sf.fetch_hpa.__wrapped__("ENSG00000000001", "26", _client(404))) == {}
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(sf.fetch_hpa.__wrapped__("ENSG00000000001", "26", _client(503)))


def test_hpa_release_mismatch_fails_instead_of_mixing():
    body = (FIX / "CD276_hpa.xml").read_bytes()
    assert asyncio.run(sf.fetch_hpa.__wrapped__(ENSEMBL["CD276"], "26",
                                                _client(200, body)))["version"] == "26"
    with pytest.raises(sf.HPAVersionMismatch):
        asyncio.run(sf.fetch_hpa.__wrapped__(ENSEMBL["CD276"], "27", _client(200, body)))


def test_uniprot_topology_release_and_404():
    body = (FIX / "CD276_uniprot.json").read_bytes()
    got = asyncio.run(sf.fetch_uniprot_topology.__wrapped__(
        "Q5ZPR3", _client(200, body, {"x-uniprot-release": "2026_04"})))
    assert got["release"] == "2026_04" and got["accession"] == "Q5ZPR3"
    assert asyncio.run(sf.fetch_uniprot_topology.__wrapped__("Q00000", _client(404))) == {}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """No test here may reach a real server: the CSPA download is stubbed to fail."""
    async def refuse(url):
        raise AssertionError(f"unexpected network download of {url}")
    monkeypatch.setattr(sf, "_download_cspa", refuse)


def _tiny_xlsx(path, table_a=None):
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    def sheet(rows):
        cells = "".join(
            f"<row r='{i + 1}'>" + "".join(
                f"<c r='{chr(65 + j)}{i + 1}' t='inlineStr'><is><t>{v}</t></is></c>"
                for j, v in enumerate(row) if v != "") + "</row>"
            for i, row in enumerate(rows))
        return f"<worksheet xmlns='{m}'><sheetData>{cells}</sheetData></worksheet>"

    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f"<workbook xmlns='{m}' xmlns:r='{r}'><sheets>"
                   "<sheet name='Table_A' sheetId='1' r:id='rId1'/>"
                   "<sheet name='Table_B' sheetId='2' r:id='rId2'/></sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels",
                   "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/"
                   "relationships'><Relationship Id='rId1' Target='worksheets/a.xml'/>"
                   "<Relationship Id='rId2' Target='worksheets/b.xml'/></Relationships>")
        z.writestr("xl/worksheets/a.xml", table_a or sheet([
            ["organism", "Experiment tag", "ID_link", "protein probability", "num unique peps"],
            ["Human", "RD", "P22455", "1", "4"], ["Human", "Rh28", "P22455", "", "2"],
            ["Mouse", "X", "P22455", "1", "1"]]))
        z.writestr("xl/worksheets/b.xml", sheet([
            ["Organisme\n", "ID_link\n", "CSPA category"],
            ["Human", "P22455", "1 - high confidence"]]))


def test_cspa_reader_and_absence(tmp_path):
    path = tmp_path / "S1_File.xlsx"
    _tiny_xlsx(path)
    sf.load_cspa_index.cache_clear()
    sha = sf.sha256_file(path)
    got = asyncio.run(sf.fetch_cspa("P22455", path, sha))
    assert got["category"] == "1 - high confidence"
    assert [d["experiment_tag"] for d in got["detections"]] == ["RD", "Rh28"]
    assert got["detections"][1]["protein_probability"] == ""
    assert asyncio.run(sf.fetch_cspa("Q8N158", path, sha)) == {}  # not detected → unavailable


def test_cspa_context_table_covers_every_human_sample():
    ctx = sf.load_cspa_context()
    assert len(ctx) == 47
    assert {ctx[t]["sample_type"] for t in ctx} == {"line", "primary"}
    assert ctx["RD"]["sample_type"] == "line"


def test_cspa_disease_is_never_a_sample_type():
    """S1 lists SDM4/5/34/104 as "line" with the description "primary"; neither is a
    disease. The curated disease column names only what the source names."""
    ctx = sf.load_cspa_context()
    for tag, row in ctx.items():
        assert row["disease"].strip().lower() not in SAMPLE_TYPE_WORDS, tag
        assert (row["disease_basis"] in {"description", "origin", "sample name"}) == bool(
            row["disease"]), tag
    assert ctx["SDM4"]["disease"] == ctx["SDM34"]["disease"] == (
        "biphasic malignant pleural mesothelioma")
    assert ctx["SDM5"]["disease"] == "epithelial malignant pleural mesothelioma"
    assert ctx["SDM104"]["disease"] == ""  # origin is a tissue ("pleural mesothelium")
    assert ctx["IMR-32"]["disease"] == "neuroblastoma"
    assert ctx["Adipocytes"]["disease"] == ctx["NK cells"]["disease"] == ""


def test_cd276_cspa_context_keeps_type_description_and_disease_apart():
    obs = _build("CD276")["verified_surface_expression"]["data"]["observations"]
    by_cell = {o["context"]["cell_type_or_line"]: o["context"] for o in obs}
    assert all(c["disease"].lower() not in SAMPLE_TYPE_WORDS for c in by_cell.values())
    sdm = [c for cell, c in by_cell.items() if cell.startswith("SDM")]
    assert sdm, "CD276 is detected in the SDM mesothelioma samples"
    for c in sdm:
        assert c["sample_type"] == "cell line" and c["source_sample_type"] == "line"
        assert c["sample_description"] == "primary"
        assert c["disease"] in ("", "biphasic malignant pleural mesothelioma",
                                "epithelial malignant pleural mesothelioma")
        assert bool(c["disease"]) == (c["disease_basis"] == "origin")
    report = render_surface_section({"surface_evidence": _build("CD276")})
    assert "primary [" not in report and "source description: primary" in report


def test_a_sample_type_in_the_disease_column_is_dropped():
    ctx = {"X": {"sample_type": "line", "description": "primary", "origin": "",
                 "disease": "primary", "disease_basis": "description"}}
    cspa = {"accession": "P1", "dataset": "CSPA 2015", "category": "1 - high confidence",
            "detections": [{"experiment_tag": "X", "protein_probability": 1.0,
                            "unique_peptides": 2}]}
    obs = build_surface_evidence("G", None, None, cspa, ctx, [])[
        "verified_surface_expression"]["data"]["observations"]
    assert obs[0]["context"]["disease"] == "" and obs[0]["context"]["disease_basis"] == ""
    assert obs[0]["context"]["sample_description"] == "primary"


# --- the pipeline stage --------------------------------------------------------

def _identity(gene):
    return {"hgnc_symbol": gene, "related_antigens": related_antigens(gene), "xrefs": {
        "uniprot_accession": {"status": "ok", "value": _up(gene)["accession"]},
        "ensembl_id": {"status": "ok", "value": ENSEMBL[gene]}}}


def _install(monkeypatch, counts, fail=()):
    def fake(name, result):
        async def f(*a, **k):
            counts[name] = counts.get(name, 0) + 1
            if name in fail:
                raise httpx.ConnectError("down")
            return result(*a)
        return f
    monkeypatch.setattr(pipeline, "fetch_uniprot_topology",
                        fake("uniprot", lambda acc: _up(next(
                            g for g in GENES if _up(g)["accession"] == acc))))
    monkeypatch.setattr(pipeline, "fetch_hpa", fake("hpa", lambda ens, rel: _hpa(next(
        g for g in GENES if ENSEMBL[g] == ens))))
    monkeypatch.setattr(pipeline, "fetch_cspa", fake("cspa", lambda acc: _cspa(acc)))


def _run(gene, cfg):
    record = {"modality": {"modality_class": "antibody_accessible"}}
    calls = []
    with llm.usage_sink(calls.append):
        used = asyncio.run(pipeline.run_report_stage(
            gene, record, cfg, CachePolicy.from_config(cfg), _identity(gene),
            pipeline.RunContext()))
    assert calls == []  # zero LLM calls
    return record, used


def test_stage_off_by_default_and_on_attaches_four_fields(monkeypatch, tmp_path):
    counts = {}
    _install(monkeypatch, counts)
    record, _ = _run("GPC2", make_config(tmp_path))
    assert "surface_evidence" not in record and counts == {}
    record, used = _run("GPC2", make_config(tmp_path, enable_surface_evidence=True))
    assert _status(record["surface_evidence"]) == EXPECTED["GPC2"][0]
    assert set(used) == {"surface_uniprot", "surface_hpa", "surface_cspa"}
    assert record["surface_evidence"]["source_status"] == {
        "surface_uniprot": "ok", "surface_hpa": "ok", "surface_cspa": "unavailable"}
    # The protected, scored evidence_status is never written by this stage.
    assert "evidence_status" not in record


def test_warm_rerun_replays_snapshots_without_fetching(monkeypatch, tmp_path):
    counts = {}
    _install(monkeypatch, counts)
    cfg = make_config(tmp_path, enable_surface_evidence=True)
    cold, _ = _run("CD276", cfg)
    assert counts == {"uniprot": 1, "hpa": 1, "cspa": 1}
    warm, used = _run("CD276", cfg)
    assert counts == {"uniprot": 1, "hpa": 1, "cspa": 1}
    assert all(s["cache_hit"] for s in used.values())
    assert warm["surface_evidence"] == cold["surface_evidence"]


def test_hpa_release_is_in_the_hpa_snapshot_key(monkeypatch, tmp_path):
    counts = {}
    _install(monkeypatch, counts)
    _run("CD276", make_config(tmp_path, enable_surface_evidence=True))
    _run("CD276", make_config(tmp_path, enable_surface_evidence=True, hpa_release="27"))
    assert counts == {"uniprot": 1, "hpa": 2, "cspa": 1}


def test_source_failure_is_failed_not_unavailable_and_not_cached(monkeypatch, tmp_path):
    counts = {}
    _install(monkeypatch, counts, fail=("hpa",))
    cfg = make_config(tmp_path, enable_surface_evidence=True)
    record, used = _run("FGFR4", cfg)
    ev = record["surface_evidence"]
    assert ev["source_status"]["surface_hpa"] == "failed"
    assert "evidence_status" not in record and pipeline.has_failure(record)
    assert ev["tissue_protein_expression"]["status"] == "failed"
    assert ev["membrane_localization"]["status"] == "failed"
    assert ev["extracellular_accessibility"]["status"] == "ok"
    assert ev["verified_surface_expression"]["status"] == "ok"
    assert "surface_hpa" not in used
    _install(monkeypatch, counts)  # recovers next run: the failure was never cached
    record, _ = _run("FGFR4", cfg)
    assert counts["hpa"] == 2 and record["surface_evidence"]["source_status"]["surface_hpa"] == "ok"
    assert not pipeline.has_failure(record)


# --- invariants ----------------------------------------------------------------

def test_surface_fields_are_not_scored_fields():
    for name in ("surface_evidence", "membrane_localization", "extracellular_accessibility",
                 "tissue_protein_expression", "verified_surface_expression"):
        assert name not in SCORED_FIELDS
    assert "enable_surface_evidence" in CONFIG_FIELD_LAYERS
    assert "hpa_release" in CONFIG_FIELD_LAYERS


def test_surface_evidence_never_reaches_the_score():
    from src.network import build_target_network, compute_priority_scores

    base = {"A": {"confidence": 0.9}}
    rich = {"A": {"confidence": 0.9, "surface_evidence": {
        **_build("CD276"), "source_status": {"surface_uniprot": "ok", "surface_hpa": "failed",
                                             "surface_cspa": "ok"}}}}
    s1 = compute_priority_scores(build_target_network(base))[0]
    s2 = compute_priority_scores(build_target_network(rich))[0]
    assert s1["composite"] == pytest.approx(s2["composite"])
    assert not any(k.startswith("status_surface") for k in s2)


def test_report_section_renders_fields_context_and_related_antigen():
    from scripts.report_sections import render_evidence_sections

    html = render_evidence_sections({"surface_evidence": _build("B4GALNT1")})
    assert "Surface evidence" in html and "not used in the priority score" in html
    assert "single_pass_ii" in html and "extracellular domain: <b>no</b>" in html
    assert "Related antigen: <b>GD2</b>" in html and "Antigen density" in html
    html = render_evidence_sections({"surface_evidence": _build("FGFR4")})
    assert "[cell line]" in html and "Rh28" in html


# --- Phase 2 final: protected status, status semantics, download safety ------

def test_surface_stage_leaves_existing_evidence_status_untouched(monkeypatch, tmp_path):
    _install(monkeypatch, {})
    record = {"modality": {"modality_class": "antibody_accessible"},
              "evidence_status": {"pubmed": "ok", "gtex": "unavailable"}}
    before = json.dumps(record["evidence_status"], sort_keys=True)
    cfg = make_config(tmp_path, enable_surface_evidence=True)
    asyncio.run(pipeline.run_report_stage("MYCN", record, cfg, CachePolicy.from_config(cfg),
                                          _identity("MYCN"), pipeline.RunContext()))
    assert json.dumps(record["evidence_status"], sort_keys=True) == before
    assert "surface_evidence" in record


def test_has_failure_reads_only_the_declared_report_namespace():
    from src.evidence import REPORT_STATUS_NAMESPACES, has_failure

    assert REPORT_STATUS_NAMESPACES == ("surface_evidence",)
    assert has_failure({"surface_evidence": {"source_status": {"surface_cspa": "failed"}}})
    assert not has_failure({"surface_evidence": {"source_status": {"surface_cspa": "ok"}}})
    # A namespace not declared there is not consulted.
    assert not has_failure({"other": {"source_status": {"x": "failed"}}})


@pytest.mark.parametrize("gene", ("MYCN", "B4GALNT1"))
def test_status_ok_is_acquisition_not_surface_positivity(gene):
    ev = _build(gene)
    assert ev["membrane_localization"]["status"] == "ok"
    i = ev["interpretation"]
    assert i["plasma_membrane_annotated"] is False
    assert i["extracellular_domain_annotated"] in (None, False)
    assert i["surface_detected_by_mass_spec"] is None
    assert "acquisition" in i["status_meaning"]


def test_interpretation_flags_are_none_when_field_not_ok():
    ev = _build("CD276")
    ev["membrane_localization"] = {"status": "failed", "data": ev["membrane_localization"]["data"]}
    from src.surface import interpret_surface_evidence
    assert interpret_surface_evidence(ev)["plasma_membrane_annotated"] is None


def test_cd276_bare_membrane_is_unspecified_not_plasma_membrane():
    i = _build("CD276")["interpretation"]
    assert i["plasma_membrane_annotated"] is False
    assert i["unspecified_membrane_annotated"] is True
    assert i["surface_detected_by_mass_spec"] is True
    assert _build("GPC2")["interpretation"]["plasma_membrane_annotated"] is True


GOOD = b"pinned bytes"
GOOD_SHA = __import__("hashlib").sha256(GOOD).hexdigest()


def _patch_download(monkeypatch, payload, counter):
    async def dl(url):
        counter.append(url)
        if isinstance(payload, Exception):
            raise payload
        return payload
    monkeypatch.setattr(sf, "_download_cspa", dl)


def _leftovers(d):
    return sorted(p.name for p in d.iterdir() if p.name.endswith(".part"))


def test_cspa_download_verified_then_atomically_placed(monkeypatch, tmp_path):
    calls = []
    _patch_download(monkeypatch, GOOD, calls)
    path = tmp_path / "cspa" / "S1_File.xlsx"
    asyncio.run(sf.ensure_cspa_file(path, "u", GOOD_SHA))
    assert path.read_bytes() == GOOD and _leftovers(path.parent) == []
    asyncio.run(sf.ensure_cspa_file(path, "u", GOOD_SHA))  # verified copy: no download
    assert len(calls) == 1


def test_corrupt_download_never_becomes_the_cache_file(monkeypatch, tmp_path):
    _patch_download(monkeypatch, b"truncated", [])
    path = tmp_path / "S1_File.xlsx"
    with pytest.raises(sf.CSPAChecksumError):
        asyncio.run(sf.ensure_cspa_file(path, "u", GOOD_SHA))
    assert not path.exists() and _leftovers(tmp_path) == []


def test_interrupted_download_leaves_nothing(monkeypatch, tmp_path):
    _patch_download(monkeypatch, httpx.ReadError("connection reset"), [])
    path = tmp_path / "S1_File.xlsx"
    with pytest.raises(httpx.ReadError):
        asyncio.run(sf.ensure_cspa_file(path, "u", GOOD_SHA))
    assert not path.exists() and _leftovers(tmp_path) == []


def test_interrupted_write_leaves_no_partial_file(monkeypatch, tmp_path):
    _patch_download(monkeypatch, GOOD, [])

    def boom(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(sf.os, "replace", boom)
    path = tmp_path / "S1_File.xlsx"
    with pytest.raises(OSError):
        asyncio.run(sf.ensure_cspa_file(path, "u", GOOD_SHA))
    assert not path.exists() and _leftovers(tmp_path) == []


def test_corrupt_cached_file_is_replaced_not_parsed(monkeypatch, tmp_path):
    calls = []
    _patch_download(monkeypatch, GOOD, calls)
    path = tmp_path / "S1_File.xlsx"
    path.write_bytes(b"damaged")
    asyncio.run(sf.ensure_cspa_file(path, "u", GOOD_SHA))
    assert path.read_bytes() == GOOD and len(calls) == 1


def test_cspa_failure_is_failed_and_assembly_not_cached(monkeypatch, tmp_path):
    counts = {}
    _install(monkeypatch, counts, fail=("cspa",))
    record, used = _run("CD276", make_config(tmp_path, enable_surface_evidence=True))
    ev = record["surface_evidence"]
    assert ev["verified_surface_expression"]["status"] == "failed"
    assert ev["interpretation"]["surface_detected_by_mass_spec"] is None
    assert "surface_cspa" not in used and pipeline.has_failure(record)


def test_xlsx_reader_fails_explicitly(tmp_path):
    from src.xlsx import XLSXFormatError, read_sheet

    path = tmp_path / "t.xlsx"
    _tiny_xlsx(path)
    with pytest.raises(XLSXFormatError):
        list(read_sheet(path, "Missing"))
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    for i, cell in enumerate(("<c t='b'><v>1</v></c>", "<c r='A1' t='s'><v>7</v></c>",
                              "<c r='A1' t='e'><v>#N/A</v></c>")):
        bad = tmp_path / f"bad{i}.xlsx"
        _tiny_xlsx(bad, f"<worksheet xmlns='{m}'><sheetData><row r='1'>{cell}</row>"
                        "</sheetData></worksheet>")
        with pytest.raises(XLSXFormatError):
            list(read_sheet(bad, "Table_A"))


def test_cspa_layout_change_is_rejected(tmp_path):
    path = tmp_path / "S1_File.xlsx"
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    _tiny_xlsx(path, f"<worksheet xmlns='{m}'><sheetData><row r='1'>"
                     "<c r='A1' t='inlineStr'><is><t>organism</t></is></c></row>"
                     "</sheetData></worksheet>")
    sf.load_cspa_index.cache_clear()
    with pytest.raises(ValueError, match="pinned layout"):
        sf.load_cspa_index(str(path))


def test_hpa_release_is_pinned_not_auto_updated():
    from src.config import PipelineConfig

    assert PipelineConfig().hpa_release == "26"
    src = Path(sf.__file__).read_text()
    assert "hpa_release =" not in src and "HPA_RELEASE" in src  # only read, never set


# --- Phase 2 close-out: absent annotation wording; decision-cache keys --------

def test_report_says_absent_annotation_not_evidence_of_absence_for_cd276():
    from scripts.report_sections import render_evidence_sections

    html = render_evidence_sections({"surface_evidence": _build("CD276")})
    assert "Plasma membrane named in the record" in html
    assert "an absent annotation, not evidence of absence" in html
    assert "Detected on the surface by mass spectrometry (CSPA)</td><td>yes" in html
    note = _build("CD276")["interpretation"]["note"]
    assert "never evidence that the protein is absent" in note


def test_surface_evidence_leaves_decision_cache_keys_unchanged(monkeypatch, tmp_path):
    from src.orchestrator import (GeneInvestigation, available_actions, manifest_key,
                                  render_state)

    _install(monkeypatch, {})
    base = json.loads((Path(__file__).parent / "fixtures" / "baseline_v1" / "nb"
                       / "final_annotations.json").read_text())
    for gene in ("CD276", "GPC2", "MYCN", "B4GALNT1"):
        keys = {}
        for enabled in (False, True):
            cfg = make_config(tmp_path, enable_surface_evidence=enabled, enable_adaptive_loop=True)
            record = {**json.loads(json.dumps(base[gene])),
                      "modality": {"modality_class": "antibody_accessible"}}
            asyncio.run(pipeline.run_report_stage(
                gene, record, cfg, CachePolicy.from_config(cfg), _identity(gene),
                pipeline.RunContext()))
            assert ("surface_evidence" in record) is enabled
            offered = available_actions(cfg, record)
            keys[enabled] = (manifest_key(gene, record),
                             [(a.name, a.param) for a in offered],
                             render_state(GeneInvestigation(gene, record, {}), offered))
        assert keys[False] == keys[True], gene

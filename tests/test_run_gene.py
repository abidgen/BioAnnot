"""run_gene wiring and stat accounting (stage functions faked).

Cache *behavior* is covered end-to-end in test_cache.py; these tests pin the
orchestration: which stages run, which outcome bucket a gene lands in, and that
assembly attaches the structural evidence and per-source statuses.
"""

import asyncio

from tests.pipeline_fakes import config, fake_sources, import_pipeline, install

pipeline = import_pipeline()


def _run(cfg):
    stats = pipeline.RunStats()
    return asyncio.run(pipeline.run_gene("TP53", cfg, stats)), stats


def test_live_fetch_counts_as_success(monkeypatch, tmp_path):
    calls = install(monkeypatch, pipeline, tmp_path)
    result, stats = _run(config(tmp_path, enable_cellxgene=False))
    assert calls == {"fetch": 1, "extract": 1, "merge": 1}
    assert stats.genes_succeeded == 1 and stats.genes_remerged == 0
    assert result["tractability"]["score"] == 0.0
    assert result["known_drugs"] == []
    assert result["evidence_status"] == {
        "string": "observed_zero", "gtex": "ok", "cellxgene": "skipped",
        "tractability": "unavailable",
    }
    assert result["modality"]["modality_class"] == "no_direct_modality"


def test_all_cached_inputs_count_as_reassembled(monkeypatch, tmp_path):
    install(monkeypatch, pipeline, tmp_path, sources=fake_sources(hit=True))
    _, stats = _run(config(tmp_path, enable_cellxgene=False))
    assert stats.genes_remerged == 1 and stats.genes_succeeded == 0


def test_no_source_clears_gate_returns_none(monkeypatch, tmp_path):
    install(monkeypatch, pipeline, tmp_path, extracted=pipeline.ExtractResult(
        [{"gene_symbol": "TP53", "confidence": 0.1}], [], [], [], {}))
    result, stats = _run(config(tmp_path, enable_cellxgene=False))
    assert result is None
    assert (stats.genes_succeeded, stats.genes_cached, stats.genes_remerged) == (0, 0, 0)
    evidence = (tmp_path / "run" / "raw" / "TP53_raw.json").read_text()
    assert "insufficient_evidence" in evidence


def test_tractability_status_follows_opentargets(monkeypatch, tmp_path):
    ot = {"symbol": "TP53", "tractability": [{"id": "Approved Drug", "modality": "SM"}]}
    install(monkeypatch, pipeline, tmp_path, sources=fake_sources(opentargets=ot))
    result, _ = _run(config(tmp_path, enable_cellxgene=False))
    assert result["evidence_status"]["tractability"] == "ok"
    assert result["tractability"]["score"] == 1.0

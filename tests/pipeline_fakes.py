"""Shared fakes for tests that drive ``pipeline.run_gene`` without network/API.

Importing ``pipeline`` runs ``load_dotenv()``; :func:`import_pipeline`
snapshots and restores ``os.environ`` so that has no global side effect
(keeps test_config.py's clean-env assertions valid).
"""

from __future__ import annotations

import asyncio
import json
import os

from src import llm
from src.cache.hashing import content_hash
from src.cache.layers import dependency


def import_clean(name: str):
    """Import a module whose import runs ``load_dotenv()`` without letting
    ``.env`` leak into ``os.environ`` for the rest of the session."""
    import importlib

    snapshot = dict(os.environ)
    try:
        return importlib.import_module(name)
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def import_pipeline():
    return import_clean("pipeline")


def snap(source: str, data, status: str = "ok", hit: bool = False, gene: str = "TP53") -> dict:
    """A snapshot record shaped like src.cache.sources.fetch_snapshot's."""
    h = content_hash(data)
    return {"source": source, "gene": gene, "query_key": f"k-{source}", "status": status,
            "source_content_hash": h, "data": data, "cache_hit": hit,
            "dependency": dependency(f"sources/{source}", gene, f"k-{source}", h)}


def fake_sources(uniprot=None, opentargets=None, abstracts=None, hit=False) -> dict:
    pubmed = {"pmids": [a["pmid"] for a in abstracts or []], "abstracts": abstracts or []}
    identity = {"query_symbol": "TP53", "hgnc_symbol": "TP53", "xrefs": {},
                "related_antigens": []}
    return {
        "identity": snap("identity", identity, "ok", hit),
        "pubmed": snap("pubmed", pubmed, "ok" if abstracts else "unavailable", hit),
        "uniprot": snap("uniprot", uniprot or {}, "ok" if uniprot else "unavailable", hit),
        "opentargets": snap("opentargets", opentargets or {},
                            "ok" if opentargets else "unavailable", hit),
    }


def config(tmp_path, **overrides):
    from src.config import PipelineConfig

    c = PipelineConfig()
    c.cache_dir = str(tmp_path / "cache")
    for key, value in overrides.items():
        setattr(c, key, value)
    return c


def install(monkeypatch, pipeline, tmp_path, *, sources=None, extracted=None,
            merged=None, string=None, gtex_status="ok", cellxgene_enabled=False):
    """Patch every network/LLM touchpoint of run_gene with deterministic fakes.

    Fetch → ``sources`` (fake_sources()); extraction → ``extracted``
    (an ExtractResult); merge → ``merged``; STRING → ``string``; GTEx →
    an unflagged assessment with ``gtex_status``. Run-dir writes go to tmp_path.
    Returns a dict of call counters.
    """
    from unittest.mock import AsyncMock

    calls = {"fetch": 0, "extract": 0, "merge": 0}
    sources = sources if sources is not None else fake_sources()

    async def fetch(gene, cfg, policy):
        calls["fetch"] += 1
        return sources

    async def extract(gene, snaps, cfg, policy):
        calls["extract"] += 1
        return extracted or pipeline.ExtractResult(
            [{"gene_symbol": gene, "confidence": 0.9}], [{}], [], [], {})

    async def merge(gene, extractions, cfg, policy):
        calls["merge"] += 1
        if not extractions:
            return None, None, []
        return dict(merged or {"gene_symbol": gene, "pathways": []}), None, []

    run_dir = tmp_path / "run"
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline, "RUN_DIR", run_dir)
    monkeypatch.setattr(pipeline, "ANNOTATIONS_JSONL", run_dir / "ann.jsonl")
    monkeypatch.setattr(pipeline, "run_fetch_stage", fetch)
    monkeypatch.setattr(pipeline, "run_extract_stage", extract)
    monkeypatch.setattr(pipeline, "run_merge_stage", merge)
    monkeypatch.setattr(pipeline, "_reactome_ref", lambda: set())
    monkeypatch.setattr(pipeline, "snapshot_source", AsyncMock(
        side_effect=lambda source, gene, cfg, policy: snap(source, string or [], "ok"
                                                           if string else "observed_zero")))
    monkeypatch.setattr(pipeline, "assess_safety", lambda gene: {
        "status": gtex_status, "safety_flag": False, "safety_penalty": 1.0})
    return calls


# ── A whole fake world: sources + model, for real-cache integration tests ────

UNIPROT = {"accession": "P04637", "gene_name": "TP53", "function_text": "tumor suppressor",
           "go_terms": []}
OPENTARGETS = {"ensembl_id": "ENSG00000141510", "symbol": "TP53", "pathways": [],
               "tractability": [], "known_drugs": [], "disease_associations": []}
ABSTRACTS = [{"pmid": "12345678", "abstract": "TP53 in cancer."}]


class World:
    """Fake sources + fake API, with call counters and editable responses."""

    def __init__(self, monkeypatch, tmp_path):
        self.tmp = tmp_path
        self.data = {"pubmed": {"pmids": ["12345678"], "abstracts": ABSTRACTS},
                     "uniprot": dict(UNIPROT), "opentargets": dict(OPENTARGETS),
                     "string": [], "cellxgene": {},
                     "identity": {"query_symbol": "TP53", "hgnc_symbol": "TP53",
                                  "xrefs": {}}}
        self.fetches = {k: 0 for k in self.data}
        self.llm = {"pubmed": 0, "uniprot": 0, "opentargets": 0, "merge": 0}
        self.responses = {
            "pubmed": {"confidence": 0.9, "pathways": []},
            "uniprot": {"confidence": 0.9},
            "opentargets": {"confidence": 0.9},
            "merge": {"confidence": 0.9, "pathways": []},
        }
        self.gtex_status = "ok"

        def spec(name, classify):
            async def fetch():
                self.fetches[name] += 1
                return json.loads(json.dumps(self.data[name]))
            return (lambda gene, cfg, ids: fetch(), classify)

        specs = {name: spec(name, _pipeline().SOURCE_SPECS[name][1])
                 for name in _pipeline().SOURCE_SPECS}
        monkeypatch.setattr(_pipeline(), "SOURCE_SPECS", specs)

        async def fake_api(model, system_prompt, messages, schema, max_tokens, label, **_):
            return self.respond(label, messages)

        monkeypatch.setattr(llm, "_call_api", fake_api)
        monkeypatch.setattr(_pipeline(), "assess_safety", lambda gene: {
            "status": self.gtex_status, "safety_flag": False, "safety_penalty": 1.0})
        monkeypatch.setattr(_pipeline(), "_reactome_ref", lambda: set())
        run = tmp_path / "run"
        (run / "raw").mkdir(parents=True)
        monkeypatch.setattr(_pipeline(), "RUN_DIR", run)
        monkeypatch.setattr(_pipeline(), "ANNOTATIONS_JSONL", run / "ann.jsonl")

    @staticmethod
    def source_of(label: str, messages: list) -> str:
        content = messages[0]["content"]
        if label.startswith("merge_annotations"):
            return "merge"
        if "Accession:" in content:
            return "uniprot"
        if "Ensembl ID:" in content:
            return "opentargets"
        return "pubmed"

    def respond(self, label: str, messages: list):
        """The fake model: one response per source, counted; raises if the
        configured response is an exception."""
        source = self.source_of(label, messages)
        self.llm[source] += 1
        response = self.responses[source]
        if isinstance(response, Exception):
            raise response
        return ({"gene_symbol": "TP53", "functions": [source], **response},
                {"input_tokens": 10, "output_tokens": 5})

    def config(self, **overrides):
        return config(self.tmp, enable_cellxgene=False, **overrides)

    def run(self, **overrides):
        stats = _pipeline().RunStats()
        # As pipeline.main(): LLM usage reaches stats at the call boundary.
        with llm.usage_sink(stats.add_call):
            result = asyncio.run(_pipeline().run_gene("TP53", self.config(**overrides), stats))
        return result, stats

    def reset_counts(self):
        self.fetches = {k: 0 for k in self.fetches}
        self.llm = {k: 0 for k in self.llm}




def _pipeline():
    return import_pipeline()

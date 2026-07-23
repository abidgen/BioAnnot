"""Tests for auto-derived CellxGene Census tissue resolution (src/census_tissue.py).

The live Census vocabulary fetch and the LLM mapping are both mocked, so these are
deterministic and offline. The real disease→tissue mappings (neuroblastoma →
adrenal gland, etc.) are verified live, not here — mocking the LLM would make such
assertions tautological.
"""

import asyncio
import json

import pytest

from src import census_tissue as ct
from src.config import config


# A small stand-in for the Census tissue_general vocabulary.
VOCAB = [
    "adrenal gland", "central nervous system", "lung", "musculature",
    "brain", "kidney", "liver",
]


def _run(coro):
    return asyncio.run(coro)


def _fake_llm(tissues, rationale="because"):
    """Return an async call_tool stand-in that yields the given tool result.

    Plain strings are wrapped as classified "origin" entries; pass a dict to
    control ``classification``/``reason`` explicitly.
    """
    entries = [
        t if isinstance(t, dict)
        else {"tissue": t, "classification": "origin", "reason": "r"}
        for t in tissues
    ]

    async def _call(*args, **kwargs):
        return {"tissues": entries, "rationale": rationale}, {}
    return _call


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Per-test cache dir, clean env, and a restored config.census_tissue."""
    monkeypatch.setenv("CENSUS_TISSUE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CENSUS_TISSUE", raising=False)
    monkeypatch.setattr(config, "auto_census_tissue", True)
    monkeypatch.setattr(config, "refresh_census_tissue", False)
    monkeypatch.setattr(config, "census_tissue_max", 3)
    monkeypatch.setattr(config, "census_tissue", "lung")
    monkeypatch.setattr(config, "census_version", "2024-07-01")
    # Vocabulary fetch is mocked everywhere; a test opts back in explicitly.
    monkeypatch.setattr(ct, "_fetch_census_vocab",
                        lambda: (_ for _ in ()).throw(AssertionError("vocab fetched")))
    yield


# --- _llm_map_tissues validation ---

def test_llm_valid_tissues_used(monkeypatch):
    monkeypatch.setattr(ct, "call_tool",
                        _fake_llm(["adrenal gland", "central nervous system"]))
    out = _run(ct._llm_map_tissues("neuroblastoma", VOCAB))
    assert out["tissues"] == ["adrenal gland", "central nervous system"]


def test_llm_invalid_dropped_valid_kept(monkeypatch):
    # "sympathetic ganglia" is not in the vocab → dropped; the valid one survives.
    monkeypatch.setattr(ct, "call_tool",
                        _fake_llm(["sympathetic ganglia", "adrenal gland"]))
    out = _run(ct._llm_map_tissues("neuroblastoma", VOCAB))
    assert out["tissues"] == ["adrenal gland"]


def test_llm_all_invalid_empty(monkeypatch):
    monkeypatch.setattr(ct, "call_tool", _fake_llm(["bogus", "nonsense"]))
    out = _run(ct._llm_map_tissues("neuroblastoma", VOCAB))
    assert out["tissues"] == []


def test_llm_casing_normalized_and_capped(monkeypatch):
    monkeypatch.setattr(config, "census_tissue_max", 2)
    monkeypatch.setattr(ct, "call_tool",
                        _fake_llm(["Adrenal Gland", "BRAIN", "kidney", "liver"]))
    out = _run(ct._llm_map_tissues("x", VOCAB))
    # Canonical vocab casing, deduped, capped at 2.
    assert out["tissues"] == ["adrenal gland", "brain"]


def test_llm_neither_entries_dropped(monkeypatch):
    # The model grades its own picks; "neither" = metastasis/diagnosis site.
    monkeypatch.setattr(ct, "call_tool", _fake_llm([
        {"tissue": "adrenal gland", "classification": "origin", "reason": "arises here"},
        {"tissue": "liver", "classification": "neither",
         "reason": "metastatic site only"},
        {"tissue": "central nervous system", "classification": "lineage",
         "reason": "neural crest derivative"},
    ]))
    out = _run(ct._llm_map_tissues("neuroblastoma", VOCAB))
    assert out["tissues"] == ["adrenal gland", "central nervous system"]


def test_llm_all_neither_empty(monkeypatch):
    monkeypatch.setattr(ct, "call_tool", _fake_llm([
        {"tissue": "liver", "classification": "neither", "reason": "spreads to"},
    ]))
    assert _run(ct._llm_map_tissues("neuroblastoma", VOCAB))["tissues"] == []


def test_llm_returns_classification_details(monkeypatch):
    monkeypatch.setattr(ct, "call_tool", _fake_llm([
        {"tissue": "Adrenal Gland", "classification": "origin", "reason": "arises here"},
    ]))
    out = _run(ct._llm_map_tissues("neuroblastoma", VOCAB))
    assert out["details"] == [
        {"tissue": "adrenal gland", "classification": "origin", "reason": "arises here"}
    ]


def test_llm_bare_string_entry_tolerated(monkeypatch):
    # Schema-ignoring model returning plain strings still yields a usable pick.
    async def _call(*a, **k):
        return {"tissues": ["adrenal gland"], "rationale": "x"}, {}
    monkeypatch.setattr(ct, "call_tool", _call)
    assert _run(ct._llm_map_tissues("neuroblastoma", VOCAB))["tissues"] == \
        ["adrenal gland"]


def test_llm_failure_returns_empty(monkeypatch):
    async def _boom(*a, **k):
        raise RuntimeError("api down")
    monkeypatch.setattr(ct, "call_tool", _boom)
    out = _run(ct._llm_map_tissues("x", VOCAB))
    assert out["tissues"] == []


# --- ensure_census_tissue behavior ---

def test_all_invalid_defaults_to_lung_no_cache(monkeypatch):
    monkeypatch.setattr(ct, "_fetch_census_vocab", lambda: VOCAB)
    monkeypatch.setattr(ct, "call_tool", _fake_llm(["bogus"]))
    out = _run(ct.ensure_census_tissue("neuroblastoma"))
    assert out == ["lung"]
    assert config.census_tissue == "lung"
    assert not ct.census_tissue_cache_path("neuroblastoma").exists()  # unwritten


def test_manual_override_noops(monkeypatch):
    monkeypatch.setenv("CENSUS_TISSUE", "kidney")
    # _fetch_census_vocab is the throwing stub; a no-op must not reach it.
    assert _run(ct.ensure_census_tissue("neuroblastoma")) is None


def test_auto_disabled_noops(monkeypatch):
    monkeypatch.setattr(config, "auto_census_tissue", False)
    assert _run(ct.ensure_census_tissue("neuroblastoma")) is None


def test_derive_writes_cache_and_sets_config(monkeypatch):
    monkeypatch.setattr(ct, "_fetch_census_vocab", lambda: VOCAB)
    monkeypatch.setattr(ct, "call_tool",
                        _fake_llm(["adrenal gland", "central nervous system"]))
    out = _run(ct.ensure_census_tissue("neuroblastoma"))
    assert out == ["adrenal gland", "central nervous system"]
    assert config.census_tissue == "adrenal gland,central nervous system"
    rec = json.loads(ct.census_tissue_cache_path("neuroblastoma").read_text())
    assert rec["tissues"] == ["adrenal gland", "central nervous system"]
    assert rec["census_version"] == "2024-07-01"
    # Per-tissue classifications are persisted so a cached mapping is auditable.
    assert [d["classification"] for d in rec["tissue_details"]] == ["origin", "origin"]


def test_cache_hit_skips_fetch_and_llm(monkeypatch):
    # Seed a valid cache; ensure must not fetch vocab (throwing stub) or call LLM.
    ct._write_cache("neuroblastoma", ["adrenal gland"], "seed")
    def _no_llm(*a, **k):
        raise AssertionError("LLM called on cache hit")
    monkeypatch.setattr(ct, "call_tool", _no_llm)
    out = _run(ct.ensure_census_tissue("neuroblastoma"))
    assert out == ["adrenal gland"]
    assert config.census_tissue == "adrenal gland"


def test_census_version_change_rederives(monkeypatch):
    # Cache written under an old version → load returns None → re-derivation runs.
    path = ct.census_tissue_cache_path("neuroblastoma")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "context": "neuroblastoma", "tissues": ["kidney"],
        "census_version": "1999-01-01", "generated_at": "x",
    }))
    assert ct.load_cached_census_tissue("neuroblastoma") is None  # version mismatch
    monkeypatch.setattr(ct, "_fetch_census_vocab", lambda: VOCAB)
    monkeypatch.setattr(ct, "call_tool", _fake_llm(["adrenal gland"]))
    out = _run(ct.ensure_census_tissue("neuroblastoma"))
    assert out == ["adrenal gland"]


def test_refresh_forces_rederive(monkeypatch):
    ct._write_cache("neuroblastoma", ["kidney"], "old")
    monkeypatch.setattr(config, "refresh_census_tissue", True)
    monkeypatch.setattr(ct, "_fetch_census_vocab", lambda: VOCAB)
    monkeypatch.setattr(ct, "call_tool", _fake_llm(["adrenal gland"]))
    out = _run(ct.ensure_census_tissue("neuroblastoma"))
    assert out == ["adrenal gland"]


def test_vocab_fetch_failure_defaults_to_lung(monkeypatch):
    def _boom():
        raise RuntimeError("census unreachable")
    monkeypatch.setattr(ct, "_fetch_census_vocab", _boom)
    out = _run(ct.ensure_census_tissue("neuroblastoma"))
    assert out == ["lung"]
    assert config.census_tissue == "lung"


# --- resolve_census_tissue (pure) ---

def test_resolve_manual_wins(monkeypatch):
    monkeypatch.setenv("CENSUS_TISSUE", "brain, kidney")
    assert ct.resolve_census_tissue("neuroblastoma") == ["brain", "kidney"]


def test_resolve_cache_then_default(monkeypatch):
    assert ct.resolve_census_tissue("neuroblastoma") == ["lung"]  # nothing cached
    ct._write_cache("neuroblastoma", ["adrenal gland"], "x")
    assert ct.resolve_census_tissue("neuroblastoma") == ["adrenal gland"]

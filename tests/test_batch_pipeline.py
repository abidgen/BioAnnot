"""Batch mode = live pipeline with LLM calls deferred to the Batch API (Step 4b).

A fake Message Batches client answers each recorded request through the same
fake model the live path uses, so batch and live output can be compared
directly.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.pipeline_fakes import World, import_clean, import_pipeline

pipeline = import_pipeline()
batch_pipeline = import_clean("batch_pipeline")


class FakeBatches:
    def __init__(self, world: World, refuse: set[str] | None = None):
        self.world, self.refuse, self.submitted = world, refuse or set(), []

    def create(self, requests):
        self.submitted.append(requests)
        return SimpleNamespace(id=f"b{len(self.submitted)}", processing_status="in_progress",
                               request_counts={})

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended", request_counts={})

    def results(self, batch_id):
        for req in self.submitted[int(batch_id[1:]) - 1]:
            params = req["params"]
            label = "merge_annotations" if "sources)" in params["messages"][0]["content"] \
                else "extract_from_text"
            source = self.world.source_of(label, params["messages"])
            if source in self.refuse:
                message = SimpleNamespace(stop_reason="refusal", content=[], usage=None)
            else:
                data, usage = self.world.respond(label, params["messages"])
                message = SimpleNamespace(
                    stop_reason="end_turn",
                    content=[SimpleNamespace(type="text", text=json.dumps(data))],
                    usage=SimpleNamespace(**usage))
            yield SimpleNamespace(custom_id=req["custom_id"], result=SimpleNamespace(
                type="succeeded", message=message))


def _client(world, **kw):
    return SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(world, **kw)))


def _strip(record):
    return {k: v for k, v in record.items() if k not in ("merged_at", "_from_cache")}


@pytest.fixture
def world(monkeypatch, tmp_path):
    return World(monkeypatch, tmp_path)


def test_batch_output_matches_live_output(world, tmp_path):
    live, _ = world.run(cache_dir=str(tmp_path / "live_cache"))

    cfg = world.config(cache_dir=str(tmp_path / "batch_cache"))
    client = _client(world)
    summary = asyncio.run(batch_pipeline.prime_cache(["TP53"], cfg, client, poll_seconds=0))
    assert summary == {"extract": {"ok": 3, "refused": 0, "failed": 0},
                       "merge": {"ok": 1, "refused": 0, "failed": 0}}

    world.reset_counts()
    batch, _ = world.run(cache_dir=str(tmp_path / "batch_cache"))
    assert sum(world.llm.values()) == 0          # every LLM call was primed
    assert _strip(batch) == _strip(live)
    # Same structured shapes as live mode — the old batch path had none of these.
    for key in ("pathway_details", "tractability", "known_drugs", "string_interactors",
                "safety_assessment", "evidence_status", "modality"):
        assert key in batch


def test_each_source_is_its_own_request_so_nothing_is_truncated_away(world):
    # Regression: the old combined text let ~20 abstracts fill the word budget
    # and cut the UniProt / OpenTargets sections off entirely.
    world.data["pubmed"]["abstracts"] = [
        {"pmid": f"1000000{i}", "abstract": "word " * 400} for i in range(20)]
    cfg = world.config()
    recorder = asyncio.run(batch_pipeline.record_extractions(
        ["TP53"], cfg, pipeline.CachePolicy.from_config(cfg)))
    contents = [r["params"]["messages"][0]["content"] for r in recorder.requests.values()]
    assert len(contents) == 3
    assert any("Accession: P04637" in c for c in contents)
    assert any("Ensembl ID: ENSG00000141510" in c for c in contents)


def test_batch_requests_match_the_live_call_shape(world):
    cfg = world.config()
    recorder = asyncio.run(batch_pipeline.record_extractions(
        ["TP53"], cfg, pipeline.CachePolicy.from_config(cfg)))
    h, rec = next(iter(recorder.requests.items()))
    req = batch_pipeline.batch_request(h, rec["params"])
    assert req["custom_id"] == h
    assert req["params"]["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in req["params"] and "tool_choice" not in req["params"]


def test_batch_refusal_is_logged_not_cached(world, tmp_path):
    cfg = world.config()
    summary = asyncio.run(batch_pipeline.prime_cache(
        ["TP53"], cfg, _client(world, refuse={"pubmed"}), poll_seconds=0))
    assert summary["extract"]["refused"] == 1
    attempts = (tmp_path / "cache" / "attempts.jsonl").read_text().splitlines()
    assert [json.loads(a)["outcome"] for a in attempts].count("refused") == 1


def test_warm_cache_submits_nothing(world):
    world.run()
    client = _client(world)
    asyncio.run(batch_pipeline.prime_cache(["TP53"], world.config(), client, poll_seconds=0))
    assert client.messages.batches.submitted == []

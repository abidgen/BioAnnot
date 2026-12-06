"""Autonomous discovery (plan Step 8) + the launcher's discovery protocol."""

import asyncio
import json

import httpx

from src import discovery as disc
from src.utils import load_gene_list
from webapp import runner as wr


def _ot_client(seen_orders):
    rows = {
        "genetic_association": [
            {"score": 0.9, "target": {"id": "E1", "approvedSymbol": "ALK"},
             "datatypeScores": [{"id": "genetic_association", "score": 0.8},
                                {"id": "literature", "score": 0.6}]},
            {"score": 0.8, "target": {"id": "E2", "approvedSymbol": "PHOX2B"},
             "datatypeScores": [{"id": "genetic_association", "score": 0.7}]},
            # top by overall score but nothing in THIS channel → not this channel's
            {"score": 0.95, "target": {"id": "E3", "approvedSymbol": "MYCN"},
             "datatypeScores": [{"id": "literature", "score": 0.9}]},
        ],
        "somatic_mutation": [
            {"score": 0.7, "target": {"id": "E1", "approvedSymbol": "ALK"},
             "datatypeScores": [{"id": "somatic_mutation", "score": 0.6}]},
            {"score": 0.5, "target": {"id": "E4", "approvedSymbol": "ATRX"},
             "datatypeScores": [{"id": "somatic_mutation", "score": 0.4}]},
        ],
    }

    def handler(request):
        body = json.loads(request.content)
        if "search(" in body["query"]:
            return httpx.Response(200, json={"data": {"search": {"hits": [
                {"id": "EFO_0000621", "name": "neuroblastoma"}]}}})
        order = body["variables"]["order"]
        seen_orders.append(order)
        return httpx.Response(200, json={"data": {"disease": {"associatedTargets": {
            "count": 3, "rows": rows.get(order, [])}}}})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _discover(channels=("genetic_association", "somatic_mutation")):
    seen = []

    async def go():
        async with _ot_client(seen) as c:
            return await disc.discover_targets_for_disease.__wrapped__(
                "neuroblastoma", list(channels), 10, c)
    return asyncio.run(go()), seen


def test_union_of_channels_each_ranked_on_its_own_score():
    out, orders = _discover()
    assert orders == ["genetic_association", "somatic_mutation"]   # not one aggregate cut
    by = {c["gene"]: c for c in out["candidates"]}
    assert set(by) == {"ALK", "PHOX2B", "ATRX"}          # MYCN had no channel evidence
    assert by["ALK"]["channels"] == ["genetic_association", "somatic_mutation"]
    assert by["ATRX"]["channels"] == ["somatic_mutation"]


def test_literature_triage_is_metadata_never_a_filter():
    out, _ = _discover()
    by = {c["gene"]: c for c in out["candidates"]}
    assert by["ALK"]["literature_support"] is True
    assert by["ATRX"]["literature_support"] is False and "still included" in by["ATRX"]["reason"]


def test_gene_file_matches_input_format(tmp_path):
    out, _ = _discover()
    genes = disc.write_inventory(tmp_path, out)
    assert load_gene_list(str(tmp_path / "target_genes.txt")) == genes


def test_inventory_starts_pending_and_survives_interruption(tmp_path):
    out, _ = _discover()
    genes = disc.write_inventory(tmp_path, out)
    disc.append_status(tmp_path, genes[0], "ranked")         # then the run dies
    result = disc.consolidate(tmp_path)
    statuses = {c["gene"]: c["status"] for c in result["candidates"]}
    assert statuses[genes[0]] == "ranked"
    assert all(statuses[g] == "pending" for g in genes[1:])


def test_all_four_terminal_statuses_reachable():
    final = {"A": {}}
    failed = {"B": "ConnectTimeout"}
    assert disc.terminal_status("A", final, failed, set())[0] == "ranked"
    assert disc.terminal_status("B", final, failed, set())[0] == "processing_failure"
    assert disc.terminal_status("C", final, failed, {"C"})[0] == "unresolved_identity"
    assert disc.terminal_status("D", final, failed, set())[0] == "insufficient_evidence"


# --- launcher protocol ---------------------------------------------------------

def _state(tmp_path, phase="discovery"):
    s = wr.RunState(run_id="r", run_dir=tmp_path, genes=[], disease_context="nb",
                    overrides={})
    s.phase = phase
    return s


def test_runner_reads_gene_file_after_discovery_line(tmp_path):
    out, _ = _discover()
    disc.write_inventory(tmp_path, out)
    state = _state(tmp_path)
    line = "x | INFO | bio_annot.pipeline | " + disc.DISCOVERY_LINE.format(status="done", n=3)
    assert wr.DISCOVERY_RE.search(line)
    wr.adopt_discovered_genes(state)
    assert state.genes == ["ALK", "ATRX", "PHOX2B"] and state.phase == "annotation"
    assert state.gene_status == {g: "queued" for g in state.genes}


def test_empty_discovery_initializes_an_empty_list(tmp_path):
    disc.write_inventory(tmp_path, {"candidates": []})
    state = _state(tmp_path)
    wr.adopt_discovered_genes(state)
    assert state.genes == [] and state.gene_status == {}


def test_cancel_message_distinguishes_phase(tmp_path, monkeypatch):
    class Proc:
        pid = 1
        def poll(self):
            return 0 if killed else None
    killed = []
    monkeypatch.setattr(wr.os, "getpgid", lambda pid: 1)
    monkeypatch.setattr(wr.os, "killpg", lambda pgid, sig: killed.append(sig))
    for phase, text in (("discovery", "during discovery"), ("annotation", "web interface")):
        killed.clear()
        r = wr.PipelineRunner()
        r._proc, r._state = Proc(), _state(tmp_path, phase)
        assert r.cancel() is True
        assert text in r._state.error


def test_app_requires_genes_only_without_discovery():
    from fastapi.testclient import TestClient
    from webapp.app import app

    client = TestClient(app)
    resp = client.post("/api/run", json={"genes": "", "overrides": {"disease_context": "nb"}})
    assert resp.status_code == 400
    assert "turn on target discovery" in resp.json()["errors"][0]

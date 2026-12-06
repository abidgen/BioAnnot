"""Conversational interface (plan Step 7): read-only tools on fixture runs, the
confirmation gate on the one mutating tool, and the tool loop."""

import json
import shutil
from types import SimpleNamespace

import pytest

from src import agent_tools as at
from tests.pipeline_fakes import import_clean
from webapp import runs as runs_mod

FIX = "tests/fixtures/baseline_v1"


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    for run_id, panel in (("20260724_172605", "rms"), ("20260817_233042", "nb")):
        d = root / run_id
        d.mkdir(parents=True)
        for f in ("final_annotations.json", "prioritized_targets.tsv"):
            shutil.copy(f"{FIX}/{panel}/{f}", d / f)
    monkeypatch.setattr(runs_mod, "RUNS_ROOT", root)
    return root


def test_list_runs_newest_first(runs_root):
    assert [r["run_id"] for r in at.list_runs()] == ["20260817_233042", "20260724_172605"]


def test_ranking_defaults_to_latest_run(runs_root):
    out = at.get_priority_ranking(top_n=2)
    assert out["run_id"] == "20260817_233042" and len(out["rows"]) == 2
    assert "composite" in out["rows"][0]


def test_gene_annotation_and_safety_explanation(runs_root):
    rec = at.get_gene_annotation("fgfr4", "20260724_172605")
    assert rec["gene"] == "FGFR4" and "tractability" in rec
    why = at.explain_safety_flag("FGFR4", "20260724_172605")
    assert why["explanation"].startswith("Tier 1")


def test_search_across_runs(runs_root):
    hits = {h["gene"]: h["runs"] for h in at.search_cached_genes("CD2")}
    assert set(hits["CD276"]) == {"20260724_172605", "20260817_233042"}


def test_errors_come_back_as_tool_results(runs_root):
    tools = at.build_tools(confirm=lambda s: False)
    text, is_error = at.execute(tools, "get_gene_annotation", {"gene": "NOPE", "run_id": None})
    assert is_error and "not in run" in json.loads(text)["error"]


def test_strict_schemas_require_every_property():
    for tool in at.build_tools(confirm=lambda s: False).values():
        schema = tool.definition()["input_schema"]
        assert tool.definition()["strict"] is True
        assert set(schema["required"]) == set(schema["properties"])
        assert schema["additionalProperties"] is False


def test_run_requires_confirmation(runs_root):
    started = []
    runner = SimpleNamespace(start=lambda genes, ov: started.append(genes) or
                             SimpleNamespace(run_id="r1"))
    asked = []
    tools = at.build_tools(confirm=lambda s: asked.append(s) or False, runner=runner)
    text, _ = at.execute(tools, "run_pipeline_for_genes",
                         {"genes": ["MYCN"], "disease_context": None})
    assert json.loads(text)["started"] is False and started == []
    assert "paid model calls" in asked[0]
    tools = at.build_tools(confirm=lambda s: True, runner=runner)
    text, _ = at.execute(tools, "run_pipeline_for_genes",
                         {"genes": ["mycn", "cd276"], "disease_context": None})
    assert json.loads(text)["started"] is True and started == [["MYCN", "CD276"]]


def test_tool_loop_executes_tools_then_answers(runs_root):
    cli = import_clean("agent_cli")
    replies = [
        SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(
            type="tool_use", id="t1", name="list_runs", input={"limit": 1})]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(
            type="text", text="Your latest run is the NB panel.")]),
    ]
    sent = []

    def create(**kw):
        sent.append(kw)
        return replies[len(sent) - 1]
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    messages = [{"role": "user", "content": "latest run?"}]
    answer = cli.respond(client, messages, at.build_tools(lambda s: False), "m")
    assert answer == "Your latest run is the NB panel."
    assert sent[0]["tool_choice"] == {"type": "auto"}
    tool_result = messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and "20260817_233042" in tool_result["content"]

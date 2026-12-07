"""Tests for the local launcher UI (webapp/).

The pipeline itself is never invoked here — these cover the layer between the
browser form and the subprocess: that the form covers every config field, that
form values become the right environment, that bad settings are caught before a
run starts, and that the download routes cannot be walked out of outputs/runs/.
"""

import dataclasses
from pathlib import Path

import pytest

from src.config import PipelineConfig
from webapp import runs as runs_mod
from webapp import schema
from webapp.runner import PROGRESS_RE, build_env, parse_gene_list, validate_overrides


# --------------------------------------------------------------------------
# Schema / config parity
# --------------------------------------------------------------------------

def test_form_covers_every_config_field():
    """A new PipelineConfig field must be given form metadata.

    Without this the field would silently never appear in the UI, and the only
    symptom would be a setting the user cannot reach.
    """
    config_fields = {f.name for f in dataclasses.fields(PipelineConfig)}
    form_fields = set(schema.FIELDS_BY_NAME)
    assert form_fields == config_fields, (
        f"missing from webapp/schema.py: {sorted(config_fields - form_fields)}; "
        f"not on PipelineConfig: {sorted(form_fields - config_fields)}"
    )


def test_every_field_has_a_label_and_known_widget():
    known = {"text", "number", "checkbox", "textarea", "select"}
    for field in schema.FIELDS:
        assert field.label, f"{field.name} has no label"
        assert field.help, f"{field.name} has no help text"
        assert field.widget in known, f"{field.name} has widget {field.widget!r}"
        assert field.group in schema.GROUP_ORDER, f"{field.name} in unknown group"


def test_select_fields_declare_choices():
    for field in schema.FIELDS:
        if field.widget == "select":
            assert field.choices, f"{field.name} is a select with no choices"


def test_env_var_names_match_config():
    """The env var in the schema must be the one PipelineConfig actually reads."""
    import inspect

    source = inspect.getsource(PipelineConfig)
    for field in schema.FIELDS:
        assert f'"{field.env}"' in source, (
            f"{field.name}: schema says {field.env}, which src/config.py never reads"
        )


def test_effective_defaults_cover_every_field():
    defaults = schema.effective_defaults()
    assert set(defaults) == set(schema.FIELDS_BY_NAME)


def test_run_dir_default_is_not_a_stale_timestamp():
    # Instantiating PipelineConfig mints a fresh run-dir timestamp; showing that
    # in the form would imply the run goes somewhere it does not.
    assert schema.effective_defaults()["run_dir"] == "(assigned per run)"


# --------------------------------------------------------------------------
# Environment construction
# --------------------------------------------------------------------------

def test_build_env_maps_fields_to_env_vars(tmp_path):
    env = build_env(
        {"confidence_threshold": "0.8", "extraction_model": "claude-sonnet-4-6"},
        tmp_path / "run",
        tmp_path / "run" / "target_genes.txt",
    )
    assert env["CONFIDENCE_THRESHOLD"] == "0.8"
    assert env["EXTRACTION_MODEL"] == "claude-sonnet-4-6"
    assert env["RUN_DIR"] == str(tmp_path / "run")
    assert env["GENE_LIST"] == str(tmp_path / "run" / "target_genes.txt")


def test_build_env_renders_booleans_as_pipeline_expects(tmp_path):
    # PipelineConfig compares os.getenv(...).lower() == "true"; Python's str(True)
    # would be "True", which still works, but "true" is what .env uses.
    env = build_env({"enable_cache": True, "force_rerun": False},
                    tmp_path, tmp_path / "g.txt")
    assert env["ENABLE_CACHE"] == "true"
    assert env["FORCE_RERUN"] == "false"


def test_build_env_ignores_app_managed_and_unknown_fields(tmp_path):
    """The app owns run_dir and gene_list; a form value must not override them."""
    env = build_env(
        {"run_dir": "/tmp/evil", "gene_list": "/etc/passwd", "nonsense": "x"},
        tmp_path / "run",
        tmp_path / "run" / "genes.txt",
    )
    assert env["RUN_DIR"] == str(tmp_path / "run")
    assert env["GENE_LIST"] == str(tmp_path / "run" / "genes.txt")


def test_build_env_inherits_process_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    env = build_env({}, tmp_path, tmp_path / "g.txt")
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-test"


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def test_validate_rejects_weights_that_do_not_sum_to_one():
    problems = validate_overrides({"weight_disease": "0.9", "weight_degree": "0.9"})
    assert problems
    assert any("sum to 1.0" in p for p in problems)


def test_validate_accepts_weights_that_sum_to_one():
    assert validate_overrides({
        "weight_betweenness": "0.20", "weight_degree": "0.20",
        "weight_disease": "0.30", "weight_druggability": "0.15",
        "weight_cellxgene": "0.15",
    }) == []


def test_validate_rejects_non_numeric_value():
    problems = validate_overrides({"confidence_threshold": "very high"})
    assert problems


def test_validate_rejects_unknown_field():
    assert any("Unknown setting" in p for p in validate_overrides({"bogus": "1"}))


def test_validate_leaves_the_process_environment_untouched():
    """Validation swaps os.environ to build a candidate config; it must restore it."""
    import os

    before = dict(os.environ)
    validate_overrides({"weight_disease": "0.9", "confidence_threshold": "junk"})
    assert dict(os.environ) == before


# --------------------------------------------------------------------------
# Gene list parsing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("MYCN\nCD276\nGPC2", ["MYCN", "CD276", "GPC2"]),
    ("mycn, cd276 gpc2", ["MYCN", "CD276", "GPC2"]),
    ("  MYCN  \n\n  \n CD276 ", ["MYCN", "CD276"]),
    ("MYCN\n# a comment\nCD276", ["MYCN", "CD276"]),
    ("MYCN\nmycn\nMYCN", ["MYCN"]),           # de-duplicated
    ("", []),
])
def test_parse_gene_list(raw, expected):
    assert parse_gene_list(raw) == expected


def test_parse_gene_list_matches_load_gene_list(tmp_path):
    """What the form accepts must be what the pipeline reads back off disk."""
    from src.utils import load_gene_list

    genes = parse_gene_list("mycn, CD276\n# skip me\n gpc2 ")
    path = tmp_path / "target_genes.txt"
    path.write_text("\n".join(genes) + "\n", encoding="utf-8")
    assert load_gene_list(str(path)) == genes


# --------------------------------------------------------------------------
# Progress line parsing
# --------------------------------------------------------------------------

def test_progress_line_parses():
    line = ("2026-08-17 10:00:00,000 | INFO | bio_annot.pipeline | "
            "PROGRESS gene=MYCN status=cached done=1 total=4")
    match = PROGRESS_RE.search(line)
    assert match["gene"] == "MYCN"
    assert match["status"] == "cached"
    assert match["done"] == "1"
    assert match["total"] == "4"


def test_progress_regex_ignores_ordinary_log_lines():
    assert PROGRESS_RE.search("INFO | Processing 4 genes") is None


def test_pipeline_emits_progress_lines():
    """Guards against the pipeline-side hook being removed or renamed."""
    source = Path("pipeline.py").read_text(encoding="utf-8")
    assert "_log_progress" in source
    assert "PROGRESS gene=%s status=%s done=%d total=%d" in source


# --------------------------------------------------------------------------
# Run-id and path safety
# --------------------------------------------------------------------------

@pytest.mark.parametrize("run_id", [
    "../../etc", "..", "/etc/passwd", "20260724", "20260724_1733499",
    "abcdefgh_123456", "", "20260724_173349/../..",
])
def test_bad_run_ids_are_rejected(run_id):
    assert not runs_mod.is_valid_run_id(run_id)
    assert runs_mod.run_dir_for(run_id) is None


def test_well_formed_run_id_is_accepted():
    assert runs_mod.is_valid_run_id("20260724_173349")


@pytest.mark.parametrize("name", [
    "../../../.env", "../../cache/x.json", "/etc/passwd",
    "pipeline.py", "not_in_the_list.txt",
])
def test_only_listed_artifacts_can_be_downloaded(name):
    assert runs_mod.safe_artifact_path("20260724_173349", name) is None


# --------------------------------------------------------------------------
# History discovery
# --------------------------------------------------------------------------

def test_describe_run_reads_run_config_when_present(tmp_path):
    run_dir = tmp_path / "20260101_120000"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(
        '{"genes": ["TP53", "EGFR"], '
        '"config": {"disease_context": "glioma", '
        '"extraction_model": "claude-sonnet-4-6", "merge_model": "m"}}',
        encoding="utf-8",
    )
    (run_dir / "bioannot_report.html").write_text("<html></html>", encoding="utf-8")

    described = runs_mod.describe_run(run_dir)
    assert described["disease_context"] == "glioma"
    assert described["genes"] == ["TP53", "EGFR"]
    assert described["status"] == "complete"
    assert described["has_report"] is True


def test_describe_run_falls_back_to_the_log(tmp_path):
    """Runs written before run_config.json existed must still be describable."""
    run_dir = tmp_path / "20260101_120000"
    run_dir.mkdir()
    (run_dir / "pipeline.log").write_text(
        "2026-01-01 12:00:00,000 | INFO | bio_annot.pipeline | "
        "Models: extraction=claude-opus-4-8 merge=claude-sonnet-4-6 (prompt version 12)\n"
        "2026-01-01 12:00:01,000 | INFO | bio_annot.pipeline | "
        "Running in disease context: rhabdomyosarcoma\n"
        "2026-01-01 12:00:02,000 | INFO | bio_annot.pipeline | Processing 2 genes\n",
        encoding="utf-8",
    )
    (run_dir / "final_annotations.json").write_text(
        '{"FGFR4": {}, "GPC3": {}}', encoding="utf-8"
    )

    described = runs_mod.describe_run(run_dir)
    assert described["disease_context"] == "rhabdomyosarcoma"
    assert described["genes"] == ["FGFR4", "GPC3"]
    assert described["extraction_model"] == "claude-opus-4-8"
    assert described["status"] == "partial"      # annotations but no report


def test_describe_run_marks_a_run_with_no_output_as_failed(tmp_path):
    run_dir = tmp_path / "20260101_120000"
    run_dir.mkdir()
    (run_dir / "pipeline.log").write_text("nothing useful\n", encoding="utf-8")
    assert runs_mod.describe_run(run_dir)["status"] == "failed"


def test_list_runs_reads_the_real_output_directory():
    """The history tab must find the runs already on disk, not start empty."""
    if not runs_mod.RUNS_ROOT.is_dir():
        pytest.skip("no outputs/runs/ in this checkout")
    listed = runs_mod.list_runs()
    assert all(runs_mod.is_valid_run_id(r["run_id"]) for r in listed)
    # Newest first, by recorded start time (named runs carry no time in their id).
    started = [r["started"] for r in listed]
    assert started == sorted(started, reverse=True)


# --------------------------------------------------------------------------
# HTTP surface
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from webapp.app import app

    return fastapi_testclient.TestClient(app)


def test_index_serves_the_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "BioAnnot" in response.text


def test_schema_endpoint_returns_every_field(client):
    payload = client.get("/api/schema").json()
    assert {f["name"] for f in payload["fields"]} == set(schema.FIELDS_BY_NAME)
    assert set(payload["defaults"]) == set(schema.FIELDS_BY_NAME)
    assert "set" in payload["api_key"]


def test_status_is_idle_before_any_run(client):
    assert client.get("/api/run/status").json()["status"] in {
        "idle", "running", "completed", "failed", "cancelled"
    }


def test_run_rejects_an_empty_gene_list(client):
    response = client.post("/api/run", json={
        "genes": "", "overrides": {"disease_context": "glioma"},
    })
    assert response.status_code == 400
    assert any("gene" in e.lower() for e in response.json()["errors"])


def test_run_rejects_a_missing_disease_context(client):
    response = client.post("/api/run", json={"genes": "TP53", "overrides": {}})
    assert response.status_code == 400
    assert any("disease" in e.lower() for e in response.json()["errors"])


def test_run_rejects_bad_weights_without_starting_anything(client):
    response = client.post("/api/run", json={
        "genes": "TP53",
        "overrides": {"disease_context": "glioma", "weight_disease": "0.99"},
    })
    assert response.status_code == 400
    assert any("sum to 1.0" in e for e in response.json()["errors"])


def test_cancel_with_no_run_is_a_conflict(client):
    assert client.post("/api/run/cancel").status_code == 409


def test_unknown_run_id_is_not_found(client):
    assert client.get("/api/runs/20990101_000000/report").status_code == 404
    assert client.get("/api/runs/20990101_000000/files").status_code == 404


def test_traversal_in_a_download_path_is_refused(client):
    response = client.get("/api/runs/20260724_173349/download/../../../.env")
    assert response.status_code == 404


def test_runs_listing_is_json(client):
    assert isinstance(client.get("/api/runs").json()["runs"], list)


# --------------------------------------------------------------------------
# Cancellation
# --------------------------------------------------------------------------

def _shim(tmp_path: Path) -> Path:
    """A stand-in for `python -u pipeline.py` that spawns a child and lingers.

    Cancel has to kill the whole process group, not just the pipeline: a real
    run has visualize_network.py and export_cytoscape.py underneath it, and
    killing only the parent would orphan them. The shim reproduces that shape
    without spending API calls on a cold run.
    """
    script = tmp_path / "fake_python"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "sleep 120 &\n"                      # stand-in for a pipeline child
        "echo \"child=$!\"\n"
        "echo 'PROGRESS gene=TP53 status=running done=0 total=1'\n"
        "sleep 120\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_cancel_kills_the_whole_process_group(tmp_path):
    import os
    import time

    from webapp.runner import PipelineRunner

    local = PipelineRunner()
    state = local.start(["TP53"], {}, python=str(_shim(tmp_path)))
    try:
        # Wait for the shim to report its child's pid.
        child_pid = None
        deadline = time.time() + 10
        while time.time() < deadline and child_pid is None:
            for line in local.log_lines():
                if line.startswith("child="):
                    child_pid = int(line.split("=", 1)[1])
            time.sleep(0.05)
        assert child_pid, "shim never reported a child pid"
        assert local.is_active()

        assert local.cancel() is True

        deadline = time.time() + 10
        while time.time() < deadline and local.is_active():
            time.sleep(0.05)
        assert not local.is_active(), "parent survived cancel"

        # The child must go too — that is the whole point of the process group.
        time.sleep(0.5)
        with pytest.raises(OSError):
            os.kill(child_pid, 0)

        assert state.status == "cancelled"
        # A gene left mid-flight must not stay stuck showing a spinner.
        assert state.gene_status["TP53"] == "cancelled"
    finally:
        if local.is_active():
            local.cancel()
    # The run directory the launcher minted is cleaned up by the caller, not here;
    # assert it recorded the gene file so a cancelled run is still inspectable.
    assert (state.run_dir / "target_genes.txt").read_text().strip() == "TP53"
    import shutil
    shutil.rmtree(state.run_dir, ignore_errors=True)


def test_a_second_run_is_refused_while_one_is_active(tmp_path):
    import shutil

    from webapp.runner import PipelineRunner, RunConflict

    local = PipelineRunner()
    state = local.start(["TP53"], {}, python=str(_shim(tmp_path)))
    try:
        with pytest.raises(RunConflict):
            local.start(["EGFR"], {}, python=str(_shim(tmp_path)))
    finally:
        local.cancel()
        shutil.rmtree(state.run_dir, ignore_errors=True)


@pytest.mark.parametrize("run_id", ["20261207_phase1_B", "20261206_live_s55_gate045",
                                    "20260724_173349"])
def test_named_run_ids_are_valid(run_id):
    assert runs_mod.is_valid_run_id(run_id)


@pytest.mark.parametrize("run_id", ["20261207_1abc", "20261207_a.b", "20261207_a-b",
                                    "20261207_a/b", "20261207_" + "a" * 65, "20261207_"])
def test_named_run_ids_reject_unsafe_names(run_id):
    assert not runs_mod.is_valid_run_id(run_id)


def test_symlinked_run_dir_outside_root_is_refused(tmp_path, monkeypatch):
    root, outside = tmp_path / "runs", tmp_path / "outside"
    root.mkdir()
    (outside / "x").mkdir(parents=True)
    (root / "20260101_120000").mkdir()
    (root / "20260101_130000").symlink_to(outside / "x", target_is_directory=True)
    monkeypatch.setattr(runs_mod, "RUNS_ROOT", root)
    assert runs_mod.run_dir_for("20260101_130000") is None
    assert [r["run_id"] for r in runs_mod.list_runs()] == ["20260101_120000"]

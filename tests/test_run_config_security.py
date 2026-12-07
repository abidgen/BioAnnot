"""Credentials stay out of run artifacts (V2 Phase 3A security remediation).

``run_config.json`` used to record every config field, the NCBI key and email
included, and the launcher offered it for download. These tests cover the
allowlist that now decides what is recorded, the historical sanitizer, the
launcher's download and form routes, and the MCP config view. All credential
values here are synthetic.
"""

import dataclasses
import io
import json
import zipfile

import pytest

from scripts import sanitize_run_configs as sanitizer
from src import agent_tools
from src.cache import fields
from src.cache.hashing import stable_hash
from src.config import PipelineConfig
from webapp import runs as runs_mod
from webapp import schema

FAKE_KEY = "FAKEncbiKEY0123456789abcdef0123456789"
FAKE_EMAIL = "synthetic.person@example.invalid"
FAKE_VALUES = (FAKE_KEY, FAKE_EMAIL)


def _leaks(data) -> list[str]:
    text = data if isinstance(data, str) else (
        data.decode("utf-8", "replace") if isinstance(data, bytes) else json.dumps(data))
    return [v for v in FAKE_VALUES if v in text]


def _legacy_run_config(run_dir, extra: dict | None = None) -> dict:
    """A run_config.json as written before the allowlist: every field, credentials too."""
    cfg = {"disease_context": "rhabdomyosarcoma", "extraction_model": "claude-sonnet-4-6",
           "merge_model": "claude-sonnet-4-6", "run_dir": str(run_dir), "max_tokens": 4096,
           "safety_penalty": 0.75,  # a field that no longer exists: must survive
           "ncbi_email": FAKE_EMAIL, "ncbi_api_key": FAKE_KEY, **(extra or {})}
    payload = {"run_id": run_dir.name, "started_at": "2026-12-01T10:00:00+00:00",
               "genes": ["FGFR4"], "prompt_version": "14", "config": cfg}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ── the allowlist ────────────────────────────────────────────────────────────

def test_every_no_cache_effect_field_is_classified():
    """A new run-control field must be declared recorded or credential."""
    assert fields.NO_CACHE_EFFECT == fields.RECORDED_RUN_FIELDS | fields.CREDENTIAL_FIELDS
    assert not fields.RECORDED_RUN_FIELDS & fields.CREDENTIAL_FIELDS


def test_credential_fields_are_real_config_fields_and_never_recorded():
    names = {f.name for f in dataclasses.fields(PipelineConfig)}
    assert fields.CREDENTIAL_FIELDS <= names
    assert not fields.CREDENTIAL_FIELDS & fields.recorded_config_fields()
    assert not fields.CREDENTIAL_FIELDS & set(fields.CONFIG_FIELD_LAYERS)


def test_recorded_fields_that_look_like_credentials_are_reviewed():
    suspicious = {f for f in fields.recorded_config_fields() if fields.SECRET_NAME_RE.search(f)}
    assert suspicious <= fields.REVIEWED_NON_SECRET_FIELDS
    assert not any(fields.is_credential_name(f) for f in fields.recorded_config_fields())


def test_recordable_config_keeps_science_and_drops_credentials():
    cfg = dataclasses.replace(PipelineConfig(), ncbi_api_key=FAKE_KEY, ncbi_email=FAKE_EMAIL)
    recorded = fields.recordable_config(dataclasses.asdict(cfg))
    assert not _leaks(json.dumps(recorded, default=str))
    assert not fields.CREDENTIAL_FIELDS & set(recorded)
    for name in ("disease_context", "extraction_model", "max_tokens", "gene_list", "run_dir"):
        assert name in recorded


def test_strip_credentials_keeps_legacy_fields():
    clean, removed = fields.strip_credentials(
        {"ncbi_api_key": FAKE_KEY, "ncbi_email": FAKE_EMAIL, "some_token": "x",
         "max_tokens": 1, "safety_penalty": 0.75})
    assert removed == ["ncbi_api_key", "ncbi_email", "some_token"]
    assert clean == {"max_tokens": 1, "safety_penalty": 0.75}


# ── the writer ───────────────────────────────────────────────────────────────

def test_pipeline_writes_run_config_without_credentials(tmp_path, monkeypatch):
    import pipeline

    cfg = dataclasses.replace(pipeline.config, ncbi_api_key=FAKE_KEY, ncbi_email=FAKE_EMAIL)
    monkeypatch.setattr(pipeline, "config", cfg)
    pipeline._write_run_config(tmp_path, ["CD276"])
    text = (tmp_path / "run_config.json").read_text(encoding="utf-8")
    payload = json.loads(text)
    assert not _leaks(text)
    assert not fields.CREDENTIAL_FIELDS & set(payload["config"])
    assert set(payload["omitted_fields"]) == fields.CREDENTIAL_FIELDS
    assert payload["config"]["disease_context"] == cfg.disease_context
    assert set(payload["config"]) == fields.recorded_config_fields() & set(
        dataclasses.asdict(cfg))


# ── the historical sanitizer ─────────────────────────────────────────────────

def test_sanitizer_dry_run_changes_nothing_and_prints_no_values(tmp_path, capsys):
    run = tmp_path / "runs" / "20261201_100000"
    _legacy_run_config(run)
    before = (run / "run_config.json").read_bytes()
    sanitizer.main([str(tmp_path)])
    assert (run / "run_config.json").read_bytes() == before
    out = capsys.readouterr().out
    assert "would sanitize" in out and "ncbi_api_key" in out and not _leaks(out)


def test_sanitizer_removes_credentials_and_preserves_provenance(tmp_path, capsys):
    run = tmp_path / "runs" / "20261201_100000"
    original = _legacy_run_config(run, {"other_secret": "s3cr3t"})
    raw = (run / "run_config.json").read_bytes()
    expected_hash = stable_hash({k: v for k, v in sorted(original["config"].items())
                                 if k != "run_dir"})

    sanitizer.main(["--apply", str(tmp_path)])
    out = capsys.readouterr().out
    text = (run / "run_config.json").read_text(encoding="utf-8")
    payload = json.loads(text)
    assert not _leaks(text) and not _leaks(out) and "s3cr3t" not in text

    record = payload["sanitization"]
    assert record["removed_fields"] == ["ncbi_api_key", "ncbi_email", "other_secret"]
    assert record["original_config_hash"] == expected_hash
    assert record["original_file_sha256"] == __import__("hashlib").sha256(raw).hexdigest()
    assert record["sanitized_config_hash"] == sanitizer.config_hash(payload["config"])
    # Everything else is kept, including a field PipelineConfig no longer has.
    kept = {k: v for k, v in original["config"].items()
            if k not in record["removed_fields"]}
    assert payload["config"] == kept
    assert {k: payload[k] for k in ("run_id", "started_at", "genes", "prompt_version")} == {
        k: original[k] for k in ("run_id", "started_at", "genes", "prompt_version")}

    # Idempotent: a second pass finds nothing to do.
    after = (run / "run_config.json").read_bytes()
    sanitizer.main(["--apply", str(tmp_path)])
    assert (run / "run_config.json").read_bytes() == after


def test_sanitizer_skips_symlinks_and_files_outside_root(tmp_path):
    outside = tmp_path / "outside" / "20261201_100000"
    _legacy_run_config(outside)
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "run_config.json").symlink_to(outside / "run_config.json")
    before = (outside / "run_config.json").read_bytes()
    sanitizer.main(["--apply", str(root)])
    assert (outside / "run_config.json").read_bytes() == before


# ── the launcher ─────────────────────────────────────────────────────────────

@pytest.fixture
def legacy_runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    _legacy_run_config(root / "20261201_100000")
    (root / "20261201_100000" / "final_annotations.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runs_mod, "RUNS_ROOT", root)
    return root


@pytest.fixture
def client():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from webapp.app import app

    return fastapi_testclient.TestClient(app)


def test_download_serves_run_config_without_credentials(legacy_runs, client):
    r = client.get("/api/runs/20261201_100000/download/run_config.json")
    assert r.status_code == 200
    assert not _leaks(r.content)
    served = json.loads(r.content)
    assert served["config"]["disease_context"] == "rhabdomyosarcoma"
    assert served["config"]["safety_penalty"] == 0.75
    assert not fields.CREDENTIAL_FIELDS & set(served["config"])
    # The file on disk is not modified by serving it.
    assert FAKE_KEY in (legacy_runs / "20261201_100000" / "run_config.json").read_text()


def test_zip_download_holds_no_credentials(legacy_runs, client):
    r = client.get("/api/runs/20261201_100000/download")
    assert r.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
        names = archive.namelist()
        assert "20261201_100000/run_config.json" in names
        for name in names:
            assert not _leaks(archive.read(name)), name


def test_unreadable_run_config_is_not_served_raw(legacy_runs, client):
    (legacy_runs / "20261201_100000" / "run_config.json").write_text(
        f'{{"config": {{"ncbi_api_key": "{FAKE_KEY}"', encoding="utf-8")  # truncated JSON
    r = client.get("/api/runs/20261201_100000/download/run_config.json")
    assert r.status_code == 404 and not _leaks(r.content)
    z = client.get("/api/runs/20261201_100000/download")
    with zipfile.ZipFile(io.BytesIO(z.content)) as archive:
        assert all(not _leaks(archive.read(n)) for n in archive.namelist())


def test_form_defaults_never_carry_credentials(monkeypatch, client):
    monkeypatch.setenv("NCBI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("NCBI_EMAIL", FAKE_EMAIL)
    defaults = schema.effective_defaults()
    assert defaults["ncbi_api_key"] == "" and defaults["ncbi_email"] == ""
    r = client.get("/api/schema")
    assert r.status_code == 200 and not _leaks(r.content)


# ── the MCP config view ──────────────────────────────────────────────────────

def test_mcp_config_view_drops_credentials_and_keeps_token_counts():
    view = agent_tools.safe_config({"ncbi_api_key": FAKE_KEY, "ncbi_email": FAKE_EMAIL,
                                    "max_tokens": 4096, "thinking_headroom_tokens": 1024,
                                    "disease_context": "rhabdomyosarcoma"})
    assert not _leaks(view)
    assert view == {"disease_context": "rhabdomyosarcoma", "max_tokens": 4096,
                    "thinking_headroom_tokens": 1024}

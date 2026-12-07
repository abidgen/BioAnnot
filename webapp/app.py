"""FastAPI app behind the BioAnnot launcher.

Binds to 127.0.0.1 only — this is a local tool for one person, not a service.
There is no auth because there is no network exposure; the path handling is
still defensive, because a traversal bug in a download route is cheap to
prevent and expensive to discover.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import zipfile
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

# Must precede the src.config import: PipelineConfig reads os.environ at
# instantiation, and the schema's "effective defaults" are only right if .env
# has already been loaded.
load_dotenv()

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import (  # noqa: E402
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles  # noqa: E402

from webapp import runs as runs_mod  # noqa: E402
from webapp.runner import (  # noqa: E402
    REPO_ROOT,
    RunConflict,
    parse_gene_list,
    runner,
    validate_overrides,
)
from webapp.schema import (  # noqa: E402
    FIELDS,
    GROUP_ORDER,
    api_key_status,
    effective_defaults,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="BioAnnot", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Configuration form
# --------------------------------------------------------------------------

@app.get("/api/schema")
async def get_schema() -> JSONResponse:
    """Field descriptors plus their current effective values.

    The browser builds the entire form from this, so adding a config field and
    giving it schema metadata is all that's needed for it to appear.
    """
    return JSONResponse({
        "groups": list(GROUP_ORDER),
        "fields": [asdict(f) for f in FIELDS],
        "defaults": effective_defaults(),
        "api_key": api_key_status(),
    })


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

@app.post("/api/run")
async def start_run(request: Request) -> JSONResponse:
    payload = await request.json()
    genes = parse_gene_list(payload.get("genes", ""))
    overrides = payload.get("overrides") or {}

    problems: list[str] = []
    discovering = str(overrides.get("enable_discovery", "")).lower() in ("true", "1", "on")
    if not genes and not discovering:
        problems.append("Enter at least one gene symbol, or turn on target discovery.")
    if not str(overrides.get("disease_context", "")).strip():
        problems.append("Enter a disease context.")
    problems.extend(validate_overrides(overrides))
    if problems:
        return JSONResponse({"errors": problems}, status_code=400)

    try:
        state = runner.start(genes, overrides)
    except RunConflict as exc:
        return JSONResponse({"errors": [str(exc)]}, status_code=409)
    return JSONResponse(state.as_dict())


@app.get("/api/run/status")
async def run_status() -> JSONResponse:
    state = runner.state
    if state is None:
        return JSONResponse({"status": "idle"})
    return JSONResponse(state.as_dict())


@app.post("/api/run/cancel")
async def cancel_run() -> JSONResponse:
    if not runner.cancel():
        return JSONResponse({"errors": ["No run is in progress."]}, status_code=409)
    return JSONResponse({"status": "cancelling"})


@app.get("/api/run/stream")
async def stream_run(request: Request) -> StreamingResponse:
    """Server-sent events: log lines as they arrive, plus periodic status.

    The runner's log follower blocks on a condition variable, so it is run in a
    worker thread and drained from the event loop rather than polled.
    """
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def pump() -> None:
        try:
            for line in runner.follow():
                loop.call_soon_threadsafe(queue.put_nowait, line)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    loop.run_in_executor(None, pump)

    async def events():
        while True:
            try:
                line = await asyncio.wait_for(queue.get(), timeout=2.0)
            except asyncio.TimeoutError:
                # Heartbeat doubling as a status refresh, so the progress bar
                # keeps moving during long quiet stretches (a cold PubMed fetch
                # can log nothing for a while).
                yield _sse("status", runner.state.as_dict() if runner.state else {})
                if await request.is_disconnected():
                    return
                continue
            if line is None:
                yield _sse("status", runner.state.as_dict() if runner.state else {})
                yield _sse("end", {})
                return
            yield _sse("log", {"line": line})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# --------------------------------------------------------------------------
# History and downloads
# --------------------------------------------------------------------------

@app.get("/api/runs")
async def list_runs() -> JSONResponse:
    return JSONResponse({"runs": runs_mod.list_runs()})


@app.get("/api/runs/{run_id}/report", response_class=HTMLResponse)
async def get_report(run_id: str) -> FileResponse:
    path = runs_mod.safe_artifact_path(run_id, "bioannot_report.html")
    if path is None:
        raise HTTPException(status_code=404, detail="No report for that run.")
    return FileResponse(path, media_type="text/html")


@app.get("/api/runs/{run_id}/files")
async def get_files(run_id: str) -> JSONResponse:
    if runs_mod.run_dir_for(run_id) is None:
        raise HTTPException(status_code=404, detail="No such run.")
    return JSONResponse({"files": runs_mod.list_artifacts(run_id)})


@app.get("/api/runs/{run_id}/download/{name:path}")
async def download_file(run_id: str, name: str) -> FileResponse:
    path = runs_mod.safe_artifact_path(run_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail="No such file in that run.")
    filename = f"{run_id}_{Path(name).name}"
    if path.name in runs_mod.SANITIZED_ON_SERVE:
        content = runs_mod.served_bytes(path)
        if content is None:
            raise HTTPException(status_code=404, detail="That file could not be read.")
        return Response(content, media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})
    return FileResponse(path, filename=filename, media_type="application/octet-stream")


@app.get("/api/runs/{run_id}/download")
async def download_zip(run_id: str) -> StreamingResponse:
    run_dir = runs_mod.run_dir_for(run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail="No such run.")

    # Runs are tens of MB at most, so building the archive in memory keeps this
    # simple and avoids leaving temp files behind.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in runs_mod.list_artifacts(run_id):
            path = runs_mod.safe_artifact_path(run_id, entry["name"])
            if path is None:
                continue
            arcname = f"{run_id}/{entry['name']}"
            if path.name in runs_mod.SANITIZED_ON_SERVE:
                content = runs_mod.served_bytes(path)
                if content is not None:
                    archive.writestr(arcname, content)
            else:
                archive.write(path, arcname=arcname)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.zip"'},
    )


# --------------------------------------------------------------------------
# Shutdown
# --------------------------------------------------------------------------

@app.post("/api/quit")
async def quit_server() -> JSONResponse:
    """Stop the server from the UI, so no terminal is needed to shut it down."""
    if runner.is_active():
        return JSONResponse(
            {"errors": ["A run is still in progress — cancel it first."]},
            status_code=409,
        )
    asyncio.get_running_loop().call_later(
        0.3, lambda: os.kill(os.getpid(), signal.SIGTERM)
    )
    return JSONResponse({"status": "shutting down"})


__all__ = ["app", "REPO_ROOT"]

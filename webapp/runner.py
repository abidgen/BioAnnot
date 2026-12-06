"""Runs pipeline.py as a subprocess and tracks its progress.

Why a subprocess rather than importing the pipeline: ``pipeline.py`` freezes its
run directory at import, ``src/extractor.py`` and ``src/merger.py`` snapshot model
names into module constants at import, ``setup_logging()`` clears the root
logger's handlers (which would take uvicorn's logging with it), and
``ensure_census_tissue()`` mutates the shared config singleton. Per-request env
overrides could not work in-process without a substantial refactor of core code.
Spawning a child with its own environment is also the pattern ``pipeline.py``
already uses for visualize_network.py and export_cytoscape.py.

This is a single-user local tool, so exactly one run may be active at a time; a
second submission is rejected rather than queued.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

from src.config import PipelineConfig
from webapp.schema import FIELDS_BY_NAME, to_env_value

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = REPO_ROOT / "outputs" / "runs"

# Matches the structured line pipeline.py emits per gene, e.g.
#   PROGRESS gene=MYCN status=cached done=1 total=4
PROGRESS_RE = re.compile(
    r"PROGRESS gene=(?P<gene>\S+) status=(?P<status>\S+) "
    r"done=(?P<done>\d+) total=(?P<total>\d+)"
)

# A gene in one of these states will not change again this run.
TERMINAL_STATUSES = frozenset({"done", "cached", "failed"})

# Log lines kept in memory for a client that connects mid-run. A cold run's log
# is a few thousand lines, so this holds all of it without growing unbounded.
LOG_BUFFER_LINES = 5000

# Seconds to wait for a cancelled pipeline to exit on SIGTERM before SIGKILL.
CANCEL_GRACE_SECONDS = 5.0


class RunConflict(RuntimeError):
    """Raised when a run is requested while another is still active."""


@dataclass
class RunState:
    """Everything the UI needs to know about one run."""

    run_id: str
    run_dir: Path
    genes: list[str]
    disease_context: str
    overrides: dict[str, str]
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    status: str = "running"  # running | completed | failed | cancelled
    returncode: int | None = None
    gene_status: dict[str, str] = field(default_factory=dict)
    error: str = ""
    # "discovery" until the child announces its discovered gene list, then
    # "annotation" — lets a cancel say which phase it interrupted.
    phase: str = "annotation"

    @property
    def elapsed(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    @property
    def done_count(self) -> int:
        return sum(1 for s in self.gene_status.values() if s in TERMINAL_STATUSES)

    @property
    def report_ready(self) -> bool:
        return (self.run_dir / "bioannot_report.html").is_file()

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir.relative_to(REPO_ROOT)),
            "status": self.status,
            "disease_context": self.disease_context,
            "genes": self.genes,
            "gene_status": {g: self.gene_status.get(g, "queued") for g in self.genes},
            "done": self.done_count,
            "total": len(self.genes),
            "elapsed": round(self.elapsed, 1),
            "returncode": self.returncode,
            "report_ready": self.report_ready,
            "error": self.error,
            "phase": self.phase,
        }


class PipelineRunner:
    """Owns the at-most-one active pipeline subprocess."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._state: RunState | None = None
        self._log: deque[str] = deque(maxlen=LOG_BUFFER_LINES)
        # Bumped on every appended line so streaming clients can wait for work
        # instead of polling on a timer.
        self._log_event = threading.Condition()
        self._reader: threading.Thread | None = None

    # -- introspection ----------------------------------------------------

    @property
    def state(self) -> RunState | None:
        return self._state

    def is_active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def log_lines(self) -> list[str]:
        with self._log_event:
            return list(self._log)

    # -- launching --------------------------------------------------------

    def start(
        self,
        genes: list[str],
        overrides: dict[str, str],
        python: str | None = None,
    ) -> RunState:
        """Write this run's inputs to disk and spawn pipeline.py.

        ``overrides`` maps PipelineConfig field names to display values; only
        fields the user actually changed should be passed, so anything omitted
        keeps falling through to .env and the dataclass defaults.
        """
        with self._lock:
            if self.is_active():
                raise RunConflict("A run is already in progress.")

            run_id = _mint_run_id()
            run_dir = RUNS_ROOT / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            gene_file = run_dir / "target_genes.txt"
            gene_file.write_text("\n".join(genes) + "\n", encoding="utf-8")

            env = build_env(overrides, run_dir, gene_file)

            # -u: without unbuffered output the child's log arrives in one lump
            #     at exit and the progress bar never moves.
            # cwd: every path inside the pipeline is relative to the repo root.
            # start_new_session: gives the child its own process group, so cancel
            #     can take down visualize_network.py and export_cytoscape.py too.
            proc = subprocess.Popen(
                [python or sys.executable, "-u", "pipeline.py"],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            state = RunState(
                run_id=run_id,
                run_dir=run_dir,
                genes=list(genes),
                disease_context=env.get("DISEASE_CONTEXT", ""),
                overrides=dict(overrides),
            )
            state.gene_status = {g: "queued" for g in genes}
            if env.get("ENABLE_DISCOVERY", "false").lower() == "true":
                state.phase = "discovery"   # gene list arrives from the child

            self._proc = proc
            self._state = state
            with self._log_event:
                self._log.clear()
                self._log_event.notify_all()

            self._reader = threading.Thread(
                target=self._consume_output, args=(proc, state), daemon=True
            )
            self._reader.start()
            return state

    def _consume_output(self, proc: subprocess.Popen, state: RunState) -> None:
        """Drain the child's stdout, parsing progress lines as they arrive."""
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                match = PROGRESS_RE.search(line)
                if match:
                    state.gene_status[match["gene"]] = match["status"]
                elif DISCOVERY_RE.search(line):
                    adopt_discovered_genes(state)
                self._append(line)
        finally:
            proc.stdout.close()
            returncode = proc.wait()
            state.returncode = returncode
            state.finished_at = time.time()
            if state.status != "cancelled":
                state.status = "completed" if returncode == 0 else "failed"
                if returncode != 0:
                    state.error = f"pipeline.py exited with code {returncode}"
            # Genes still mid-flight when the process ended never got a terminal
            # line; leaving them "running" would show a stuck spinner forever.
            for gene, gene_state in state.gene_status.items():
                if gene_state not in TERMINAL_STATUSES:
                    state.gene_status[gene] = (
                        "cancelled" if state.status == "cancelled" else "failed"
                    )
            self._append(f"[bioannot] run {state.status} (exit {returncode})")

    def _append(self, line: str) -> None:
        with self._log_event:
            self._log.append(line)
            self._log_event.notify_all()

    # -- streaming --------------------------------------------------------

    def follow(self, from_index: int = 0) -> Iterator[str]:
        """Yield log lines from ``from_index`` onward, blocking for new ones.

        Ends when the process has exited and the buffer is exhausted. The index
        is into the run's line sequence; because the buffer is bounded, a client
        that connects late simply starts from the oldest retained line.
        """
        index = from_index
        while True:
            with self._log_event:
                total = len(self._log)
                if index < total:
                    # deque slicing isn't supported; take a snapshot instead.
                    pending = list(self._log)[index:]
                    index = total
                else:
                    if not self.is_active():
                        return
                    self._log_event.wait(timeout=1.0)
                    continue
            yield from pending

    # -- cancelling -------------------------------------------------------

    def cancel(self) -> bool:
        """Stop the active run and its children. Returns False if none active."""
        proc = self._proc
        state = self._state
        if proc is None or state is None or proc.poll() is not None:
            return False

        state.status = "cancelled"
        state.error = ("Cancelled during discovery (no genes annotated yet)."
                       if state.phase == "discovery"
                       else "Cancelled from the web interface.")
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            return False

        os.killpg(pgid, signal.SIGTERM)
        deadline = time.time() + CANCEL_GRACE_SECONDS
        while time.time() < deadline:
            if proc.poll() is not None:
                return True
            time.sleep(0.1)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return True


DISCOVERY_RE = re.compile(r"DISCOVERY status=done\b")


def adopt_discovered_genes(state: RunState) -> None:
    """Initialize the gene list from the file discovery wrote atomically before
    announcing itself — the line carries no gene identities, the file does."""
    path = state.run_dir / "target_genes.txt"
    genes = [g.strip().upper() for g in path.read_text(encoding="utf-8").splitlines()
             if g.strip() and not g.startswith("#")] if path.exists() else []
    state.genes = genes
    state.gene_status = {g: "queued" for g in genes}
    state.phase = "annotation"


def _mint_run_id() -> str:
    """A timestamped run id, matching the pipeline's own naming.

    Loops on collision so two runs started in the same second cannot share a
    directory (and silently interleave their artifacts).
    """
    while True:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        if not (RUNS_ROOT / run_id).exists():
            return run_id
        time.sleep(1.0)


def build_env(
    overrides: dict[str, str], run_dir: Path, gene_file: Path
) -> dict[str, str]:
    """Compose the child's environment: the server's, plus this run's settings."""
    env = dict(os.environ)
    for name, value in overrides.items():
        form_field = FIELDS_BY_NAME.get(name)
        if form_field is None or form_field.app_managed:
            continue  # unknown key, or one the app owns — never user-settable
        env[form_field.env] = to_env_value(form_field, value)
    env["RUN_DIR"] = str(run_dir)
    env["GENE_LIST"] = str(gene_file)
    return env


def validate_overrides(overrides: dict[str, str]) -> list[str]:
    """Check a candidate run's settings, returning human-readable problems.

    Instantiates a real ``PipelineConfig`` under the proposed environment, so a
    bad value surfaces as a form error instead of a subprocess that dies three
    seconds in with a traceback the user cannot see.
    """
    problems: list[str] = []
    candidate = dict(os.environ)
    for name, value in overrides.items():
        form_field = FIELDS_BY_NAME.get(name)
        if form_field is None:
            problems.append(f"Unknown setting: {name}")
            continue
        if form_field.app_managed:
            continue
        candidate[form_field.env] = to_env_value(form_field, value)

    # PipelineConfig reads os.environ through default_factory, so swap it in.
    original = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(candidate)
        try:
            PipelineConfig()
        except ValueError as exc:
            problems.append(str(exc))  # e.g. scoring weights must sum to 1.0
        except Exception as exc:  # noqa: BLE001 — surface any coercion failure
            problems.append(f"Invalid setting: {exc}")
    finally:
        os.environ.clear()
        os.environ.update(original)
    return problems


def parse_gene_list(raw: str) -> list[str]:
    """Turn the textarea's contents into a clean gene list.

    Accepts newlines, commas, or spaces as separators, and applies the same
    rules as ``src.utils.load_gene_list`` (uppercase, skip blanks and #
    comments) so what the form accepts is what the pipeline will read back.
    """
    genes: list[str] = []
    seen: set[str] = set()
    # Comments are dropped a line at a time, before splitting: doing it the
    # other way round turns "# a comment" into three separate gene symbols,
    # because only the "#" token itself would look like a comment.
    for line in (raw or "").splitlines():
        if line.strip().startswith("#"):
            continue
        for chunk in re.split(r"[\s,]+", line):
            token = chunk.strip()
            if not token:
                continue
            symbol = token.upper()
            if symbol not in seen:
                seen.add(symbol)
                genes.append(symbol)
    return genes


runner = PipelineRunner()

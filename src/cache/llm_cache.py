"""LLM-call caching (extract / merge layers) and the refusal attempt log.

The pipeline opens an :func:`llm_cache_scope` around a stage; every
``src.llm.call_tool`` inside it (in that asyncio task) is then keyed by
``llm_request_hash`` — the full *effective* request: model, system prompt,
rendered messages, output schema, max_tokens and API version. Any change that
can change the output changes the key; anything that can't (e.g. a
``known_drugs`` change that never reaches the OpenTargets prompt) leaves it.

Each call is one record (PubMed / UniProt / OpenTargets extraction are three
records, not one per gene) holding the validated result and its
``llm_result_hash``. The scope collects the records it served or wrote so the
assembly layer can depend on their result hashes.

**Attempt log vs. evidence cache.** Only successful results enter the cache.
Every attempt — including refusals — is appended to ``attempts.jsonl``. A
refused request is retried on later runs until it has been attempted
``max_attempts`` times in total, after which it is no longer sent and is
surfaced for human review; it never silently loops nor silently vanishes.
"""

from __future__ import annotations

import contextvars
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from src.cache.hashing import content_hash, stable_hash
from src.cache.layers import CachePolicy, dependency
from src.cache.store import utc_now_iso

log = logging.getLogger("bio_annot.cache.llm")

# The Messages API version this SDK sends; part of every request hash.
API_VERSION = "2023-06-01"

ATTEMPTS_FILE = "attempts.jsonl"

# Usage reported for a cache hit: no tokens were spent.
CACHED_USAGE = {"input_tokens": 0, "output_tokens": 0,
                "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                "served_from_cache": True}


def llm_request_hash(request: dict) -> str:
    return stable_hash({**request, "api_version": API_VERSION})


# ── Attempt log ──────────────────────────────────────────────────────────────

@dataclass
class AttemptLog:
    path: Path

    def append(self, gene: str, label: str, request_hash: str, outcome: str,
               detail: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"at": utc_now_iso(), "gene": gene, "label": label,
                 "request_hash": request_hash, "outcome": outcome}
        if detail:
            entry["detail"] = detail
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def outcomes(self, request_hash: str) -> list[str]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        out = []
        for line in lines:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("request_hash") == request_hash:
                out.append(entry.get("outcome", ""))
        return out


class RefusalNeedsReview(RuntimeError):
    """A request was refused ``max_attempts`` times; it is not sent again."""


# ── Scope ────────────────────────────────────────────────────────────────────

@dataclass
class LLMCacheScope:
    policy: CachePolicy
    layer_name: str  # "extract" or "merge"
    gene: str
    max_attempts: int = 2
    records: list[dict] = field(default_factory=list)

    @property
    def attempts(self) -> AttemptLog:
        return AttemptLog(Path(self.policy.root) / ATTEMPTS_FILE)

    def lookup(self, request_hash: str) -> dict | None:
        if not self.policy.can_read(self.layer_name):
            return None
        record = self.policy.layer(self.layer_name).read(self.gene, request_hash)
        if record is not None:
            self._collect(record, request_hash, hit=True)
        return record

    def log_attempt(self, request_hash: str, label: str, outcome: str,
                    detail: str = "") -> None:
        if self.policy.enabled:
            self.attempts.append(self.gene, label, request_hash, outcome, detail)

    def check_refusal_budget(self, request_hash: str, label: str) -> None:
        refusals = self.attempts.outcomes(request_hash).count("refused")
        if refusals >= self.max_attempts:
            raise RefusalNeedsReview(
                f"{label}: refused {refusals}x for this exact request — "
                "left for human review (see attempts.jsonl)"
            )

    def store(self, request_hash: str, label: str, result: dict, usage: dict) -> dict:
        record = {"gene": self.gene, "label": label, "llm_request_hash": request_hash,
                  "llm_result_hash": content_hash(result), "result": result,
                  "usage": usage}
        if self.policy.enabled:
            record = self.policy.layer(self.layer_name).write(self.gene, request_hash, record)
        self._collect(record, request_hash, hit=False)
        return record

    def _collect(self, record: dict, request_hash: str, hit: bool) -> None:
        self.records.append({
            "label": record.get("label", ""),
            "llm_request_hash": request_hash,
            "llm_result_hash": record["llm_result_hash"],
            "cache_hit": hit,
            "record": record,
            "dependency": dependency(self.layer_name, self.gene, request_hash,
                                     record["llm_result_hash"]),
        })


# ── Request recorder (Batch API priming) ─────────────────────────────────────
#
# batch_pipeline.py runs the *live* stages with a recorder active: a cache miss
# records the exact rendered request instead of calling the API and returns a
# placeholder, so the stages complete. The recorded requests go out as one
# Message Batch; the results are stored in the same cache layers, after which
# the live pipeline runs entirely on cache hits — batch and live output are
# structurally identical by construction.

PLACEHOLDER = {"gene_symbol": "", "functions": [], "pathways": [], "confidence": 0.0}


@dataclass
class RequestRecorder:
    requests: dict[str, dict] = field(default_factory=dict)

    def add(self, scope: LLMCacheScope, request_hash: str, label: str,
            params: dict) -> None:
        self.requests[request_hash] = {"gene": scope.gene, "layer": scope.layer_name,
                                       "label": label, "params": params}


_RECORDER: contextvars.ContextVar[RequestRecorder | None] = contextvars.ContextVar(
    "llm_request_recorder", default=None
)


def current_recorder() -> RequestRecorder | None:
    return _RECORDER.get()


@contextmanager
def recording(recorder: RequestRecorder):
    token = _RECORDER.set(recorder)
    try:
        yield recorder
    finally:
        _RECORDER.reset(token)


_SCOPE: contextvars.ContextVar[LLMCacheScope | None] = contextvars.ContextVar(
    "llm_cache_scope", default=None
)


def current_scope() -> LLMCacheScope | None:
    return _SCOPE.get()


@contextmanager
def llm_cache_scope(scope: LLMCacheScope):
    """Route every ``call_tool`` in this task through ``scope`` until exit."""
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)

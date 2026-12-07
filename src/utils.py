"""Shared utilities: logging, retry decorator, PMID validation, input loaders."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path

import httpx
from tenacity import (
    before_sleep_log,
    retry as _tenacity_retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.redact import RedactingFormatter

LOG_DIR = Path("outputs")
LOG_FILE = LOG_DIR / "pipeline.log"

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

# HTTP client loggers that log every request URL at INFO. NCBI URLs carry
# api_key= and email=, so routine request logging is off (warnings and errors
# still show); src/redact.py scrubs whatever credentials reach a log anyway.
_QUIET_LOGGERS = ("httpx", "httpcore")

PMID_RE = re.compile(r"^\d{7,8}$")

# Anthropic activates prompt caching only when the cached prefix is at least this
# many tokens (Opus/Sonnet). Used by the extractor/merger to sanity-check that
# their static system+tools prefix is large enough to cache.
CACHE_MIN_TOKENS = 1024


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token), no network call.

    Used at import time to confirm a cacheable prefix clears CACHE_MIN_TOKENS
    without paying for an API count_tokens round-trip. JSON (tool schemas) tends
    to tokenize denser than this, so the estimate is conservative (under-counts),
    meaning a prefix that clears the threshold here clears it for real.
    """
    return len(text) // 4


def setup_logging(level: str = "INFO", log_dir: str | Path | None = None) -> logging.Logger:
    """Configure root logging to stdout and a ``pipeline.log`` file.

    ``log_dir`` chooses where the log file is written; it defaults to ``outputs/``
    for backward compatibility, but the pipelines pass their timestamped run
    directory so each run keeps its own log alongside its other artifacts.

    Returns the package logger ("bio_annot").
    """
    log_dir = Path(log_dir) if log_dir is not None else LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    # Redacts credentials from the whole formatted line, exception tracebacks
    # included (src/redact.py).
    formatter = RedactingFormatter(_LOG_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Avoid duplicate handlers if called more than once.
    root.handlers.clear()
    root.addHandler(stream_handler)
    root.addHandler(file_handler)
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("bio_annot")


def resolve_run_dir() -> Path:
    """Directory of the run whose artifacts a *reader* tool should load.

    Runs write into a timestamped ``outputs/runs/<ts>/`` directory (see
    ``PipelineConfig.run_dir``) with ``outputs/latest`` pointing at the newest one.
    Reader tools (visualization, cytoscape export, synonym rebuild) resolve which
    run to read here, in priority order:

      1. ``$RUN_DIR`` if it names an existing directory — lets a caller pin a
         specific run (the pipeline sets this when it spawns build_synonyms.py so
         the child reads the exact run just written, not a fresh timestamp).
      2. ``outputs/latest`` — the most recent run.
      3. ``outputs/`` — legacy pre-timestamp layout / first-run fallback.
    """
    env_dir = os.getenv("RUN_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    latest = Path("outputs/latest")
    if latest.exists():
        return latest
    return Path("outputs")


# Module-level logger used by the retry decorator's before_sleep hook.
_retry_log = logging.getLogger("bio_annot.retry")

#: Retry decorator for HTTP-bound coroutines/functions.
#: 4 attempts, exponential backoff (2s..30s), retrying on httpx transport
#: and HTTP status errors, logging each retry.
retry = _tenacity_retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(min=2, max=30),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError)),
    before_sleep=before_sleep_log(_retry_log, logging.WARNING),
    reraise=True,
)


def validate_pmids(pmids: list[str]) -> list[str]:
    """Keep only strings that look like valid PMIDs (7-8 digits).

    Anything that does not match is logged and dropped. Never invents or
    passes through unvalidated PMIDs.
    """
    log = logging.getLogger("bio_annot.utils")
    valid: list[str] = []
    for pmid in pmids:
        s = str(pmid).strip()
        if PMID_RE.match(s):
            valid.append(s)
        else:
            log.warning("Dropping invalid PMID: %r", pmid)
    return valid


DEFAULT_DISEASE_CONTEXT = "cancer"
DEFAULT_DISEASE_TERMS = "cancer,tumor,carcinoma,sarcoma,lymphoma,leukemia"

# A generic catch-all disease term. Deliberately NOT part of the primary PubMed
# OR-clause: "disease" matches nearly every biomedical abstract, so including it
# admitted clearly off-target papers (an Alzheimer's microglia paper and a colon
# adenocarcinoma paper both ranked inside GPC2's top 20 under a neuroblastoma
# context). It is now used only by ``broad_query_clause()``, for the low-yield
# backfill query in src/fetchers/pubmed.py.
_GENERIC_QUERY_TERM = "disease"
# How many of the (broad-first) DISEASE_TERMS to fold into the PubMed query,
# keeping the Entrez OR-clause focused rather than exhaustive.
_PUBMED_QUERY_TERM_COUNT = 2


def _disease_slug(context: str) -> str:
    """Filesystem-safe slug for a disease label (cache filename stem)."""
    slug = re.sub(r"[^a-z0-9]+", "_", context.strip().lower()).strip("_")
    return slug or "context"


def disease_terms_cache_path(context: str) -> Path:
    """Path to the auto-derived disease-terms cache file for ``context``.

    Reads ``DISEASE_TERMS_CACHE_DIR`` directly (default ``refs/disease_terms/``)
    to keep this module free of a config import, matching how the rest of this
    function family resolves its environment.
    """
    cache_dir = os.getenv("DISEASE_TERMS_CACHE_DIR", "refs/disease_terms/")
    return Path(cache_dir) / f"{_disease_slug(context)}.json"


def build_disease_payload(
    context: str,
    scoring_terms,
    preferred_query_terms: list[str] | None = None,
) -> dict:
    """Assemble the ``load_disease_context()`` return shape from a term list.

    Shared by the manual-override path, the auto-derived cache population
    (``src.disease_terms``), and the unconfigured fallback so all three emit an
    identical structure:

      - ``scoring_terms``: a lowercased set (the context is always included),
        used for disease-name matching during scoring.
      - ``pubmed_query_terms``: a short, deduped, order-preserving OR-clause —
        the context, then ``preferred_query_terms`` (or the first few scoring
        terms). The generic "disease" catch-all is deliberately excluded; see
        ``_GENERIC_QUERY_TERM`` and ``broad_query_clause()``.
    """
    terms = [str(t).strip() for t in scoring_terms if str(t).strip()]
    scoring_set = {context.lower()} | {t.lower() for t in terms}

    query_source = preferred_query_terms if preferred_query_terms else terms
    query_source = [q for q in query_source if str(q).strip()][:_PUBMED_QUERY_TERM_COUNT]

    pubmed_query_terms: list[str] = []
    seen: set[str] = set()
    for term in [context, *query_source]:
        lowered = str(term).lower().strip()
        if lowered and lowered not in seen:
            seen.add(lowered)
            pubmed_query_terms.append(lowered)

    return {
        "context": context,
        "pubmed_query_terms": pubmed_query_terms,
        "scoring_terms": scoring_set,
    }


def broad_query_clause(payload: dict) -> str:
    """PubMed OR-clause including the generic "disease" catch-all.

    Only for the low-yield backfill in ``src.fetchers.pubmed.search_pmids``: when
    the precise gene-anchored query returns fewer candidates than the extraction
    budget, this widens the net so a sparsely-published gene still gets abstracts.
    The precise query (``payload["pubmed_query_terms"]``) deliberately omits the
    catch-all — see ``_GENERIC_QUERY_TERM``.
    """
    terms = list(payload.get("pubmed_query_terms", []))
    if _GENERIC_QUERY_TERM not in {t.lower() for t in terms}:
        terms.append(_GENERIC_QUERY_TERM)
    return " OR ".join(terms)


def load_cached_disease_terms(context: str) -> dict | None:
    """Load the auto-derived disease-terms cache for ``context``, or None.

    Returns the ``load_disease_context()`` shape (``scoring_terms`` as a set)
    when a valid cache file exists, else ``None`` (missing or malformed — the
    caller falls back). Populated by ``src.disease_terms.ensure_disease_terms``.
    """
    path = disease_terms_cache_path(context)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        query = [str(t) for t in data.get("pubmed_query_terms", []) if str(t).strip()]
        scoring = {str(t).lower() for t in data.get("scoring_terms", []) if str(t).strip()}
    except (json.JSONDecodeError, OSError, AttributeError) as exc:
        logging.getLogger("bio_annot.utils").warning(
            "Ignoring malformed disease-terms cache %s: %s", path, exc
        )
        return None
    if not query or not scoring:
        return None
    scoring.add(context.lower())
    return {"context": context, "pubmed_query_terms": query, "scoring_terms": scoring}


def load_disease_context() -> dict:
    """Resolve the active disease context from the environment.

    Reads ``DISEASE_CONTEXT`` (a single label, e.g. "cancer"). Term resolution
    follows a three-way precedence:

      1. **Manual override** — if ``DISEASE_TERMS`` is set (comma-separated),
         it wins verbatim, exactly as before.
      2. **Auto-derived cache** — otherwise, if
         ``refs/disease_terms/{slug}.json`` exists (populated once at startup by
         ``src.disease_terms.ensure_disease_terms`` from MeSH + an LLM pass), use
         it. This lets a single ``DISEASE_CONTEXT`` label replace the manual list.
      3. **Fallback** — no manual terms and no cache yet: the historical default
         cancer set when unconfigured, else the context label alone until the
         cache populates.

    Returns ``{context, pubmed_query_terms, scoring_terms}`` (see
    ``build_disease_payload``).
    """
    context = (
        os.getenv("DISEASE_CONTEXT", DEFAULT_DISEASE_CONTEXT).strip()
        or DEFAULT_DISEASE_CONTEXT
    )

    raw_terms = os.getenv("DISEASE_TERMS")
    if raw_terms is not None and raw_terms.strip():
        terms = [t.strip() for t in raw_terms.split(",") if t.strip()] or [context]
        return build_disease_payload(context, terms)

    cached = load_cached_disease_terms(context)
    if cached is not None:
        return cached

    if context.lower() == DEFAULT_DISEASE_CONTEXT:
        fallback_terms = [t.strip() for t in DEFAULT_DISEASE_TERMS.split(",") if t.strip()]
    else:
        fallback_terms = [context]
    return build_disease_payload(context, fallback_terms)


def load_gene_list(path: str) -> list[str]:
    """Read a gene-symbol file: strip whitespace, skip blanks and # comments.

    Returns uppercase gene symbols.
    """
    genes: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            genes.append(stripped.upper())
    return genes


def load_ref_set(path: str) -> set[str]:
    """Read a refs/*.txt file into a set of stripped, non-blank, non-comment lines."""
    refs: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            refs.add(stripped)
    return refs

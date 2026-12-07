"""Auto-derive the CellxGene Census tissue set from the disease context.

Mirrors ``src/disease_terms.py``. The CellxGene fetcher grounds ``cellular_states``
in per-cell-type expression within one or more broad ``tissue_general`` values,
hand-set today via ``CENSUS_TISSUE``. This derives a **ranked** tissue set from
``DISEASE_CONTEXT`` once at startup and caches it — many diseases span more than
one tissue (neuroblastoma: adrenal gland + central nervous system), so the fetcher
queries ``tissue_general in [...]``.

``tissue_general`` is a **controlled vocabulary**, so a derived value must be a
real Census term or the query returns zero cells. We fetch the live vocabulary
from Census ``summary_cell_counts`` (small, ~9s — not a full ``obs`` scan) and
force the LLM's ranked choices into it, capped at ``config.census_tissue_max``,
with a "lung" default when nothing valid survives.

The resolved set is written back onto ``config.census_tissue`` (comma-joined) so
the final cache key (``make_full_key`` reads ``config.census_tissue``) tracks it —
a ``REFRESH_CENSUS_TISSUE`` run whose set changes invalidates the enriched cache.
The CellxGene fetcher reads ``config.census_tissue`` at call time. A manual
``CENSUS_TISSUE`` override or ``AUTO_CENSUS_TISSUE=false`` skips derivation.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import re
from pathlib import Path

from src.config import config
from src.llm import call_tool
from src.untrusted import with_untrusted_clause, wrap_source

log = logging.getLogger("bio_annot.census_tissue")

DEFAULT_TISSUE = "lung"

MAPPING_TOOL = [{
    "name": "map_disease_tissue",
    "description": (
        "Map a disease context to the CellxGene Census tissue_general terms it "
        "ORIGINATES from or is developmentally derived from, ranked most relevant "
        "first, each classified as origin, lineage, or neither."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "tissues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tissue": {
                            "type": "string",
                            "description": (
                                "A term copied verbatim from the provided allowed "
                                "vocabulary list."
                            ),
                        },
                        "classification": {
                            "type": "string",
                            "enum": ["origin", "lineage", "neither"],
                            "description": (
                                "'origin' = a primary tissue the disease arises in; "
                                "'lineage' = a tissue of the developmental lineage the "
                                "disease derives from; 'neither' = a site of metastasis, "
                                "diagnosis, treatment, or other secondary involvement. "
                                "Label honestly — 'neither' entries are discarded."
                            ),
                        },
                        "reason": {
                            "type": "string",
                            "description": (
                                "One sentence justifying this tissue and its "
                                "classification."
                            ),
                        },
                    },
                    "required": ["tissue", "classification", "reason"],
                },
                "description": (
                    "Tissues of origin/lineage, ranked most relevant first."
                ),
            },
            "rationale": {
                "type": "string",
                "description": "Brief overall reason for the tissue selection.",
            },
        },
        "required": ["tissues", "rationale"],
    },
}]

_MAPPING_SYSTEM_PROMPT = (
    "You are a biomedical expert. Identify the tissues where this disease "
    "ORIGINATES and the developmental lineage it derives from. These tissues are "
    "used to measure NORMAL cell-type expression as biological grounding for "
    "target annotation — the Census contains no tumor cells, so sites of "
    "metastasis or secondary involvement provide no disease-relevant signal and "
    "must be excluded. Include the primary tissue of origin and, where the lineage "
    "genuinely spans multiple tissues (e.g. a neural crest derivative present in "
    "both adrenal and sympathetic nervous tissue), include those. Do not include "
    "tissues where the disease merely spreads to, is diagnosed in, or is treated "
    "in.\n\n"
    "Do not return a term that is a superset of another term you have already "
    "selected — whether anatomically (e.g. 'endocrine gland' alongside 'adrenal "
    "gland') or developmentally (e.g. 'embryo', which spans all lineages rather "
    "than selecting for one). Each returned tissue must add cell types that are "
    "specific to the disease lineage. If the vocabulary has no term that expresses "
    "a lineage precisely, omit it rather than substituting a broader or "
    "anatomically distinct term — an imprecise tissue contributes noise, not "
    "grounding. Returning a single tissue is correct and expected when only one "
    "vocabulary term genuinely fits.\n\n"
    "Classify every tissue you return as 'origin', 'lineage', or 'neither', and "
    "give a one-sentence reason for each. You MUST return only terms that appear "
    "exactly (verbatim) in the provided allowed vocabulary; never invent or "
    "paraphrase a tissue name."
)
_MAPPING_SYSTEM_PROMPT = with_untrusted_clause(_MAPPING_SYSTEM_PROMPT)


def _slug(context: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", context.strip().lower()).strip("_")
    return slug or "context"


def census_tissue_cache_path(context: str) -> Path:
    """Path to the auto-derived Census-tissue cache file for ``context``.

    Reads ``CENSUS_TISSUE_CACHE_DIR`` directly (default ``refs/census_tissue/``)
    to stay config-import-light, matching ``disease_terms``.
    """
    cache_dir = os.getenv("CENSUS_TISSUE_CACHE_DIR", "refs/census_tissue/")
    return Path(cache_dir) / f"{_slug(context)}.json"


def load_cached_census_tissue(context: str) -> list[str] | None:
    """Load the cached ranked tissue set for ``context``, or None.

    Returns ``None`` when the cache is missing, malformed, empty, or was derived
    against a **different** ``census_version`` (so a ``CENSUS_VERSION`` change
    auto-triggers re-derivation).
    """
    path = census_tissue_cache_path(context)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Ignoring malformed census-tissue cache %s: %s", path, exc)
        return None
    if data.get("census_version") != config.census_version:
        log.info(
            "Census version changed (%s → %s); re-deriving tissue for %r.",
            data.get("census_version"), config.census_version, context,
        )
        return None
    tissues = [str(t).strip() for t in data.get("tissues", []) if str(t).strip()]
    return tissues or None


def _write_cache(
    context: str,
    tissues: list[str],
    rationale: str,
    details: list[dict] | None = None,
) -> None:
    """Persist the derived ranked tissue set (with census_version + timestamp).

    ``details`` carries the per-tissue ``{tissue, classification, reason}`` the
    model returned, so a cached mapping can be audited without re-deriving it.
    """
    path = census_tissue_cache_path(context)
    record = {
        "context": context,
        "tissues": tissues,
        "tissue_details": details or [],
        "rationale": rationale,
        "census_version": config.census_version,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    log.info("Wrote census tissue(s) for %r → %s (%s)", context, tissues, path)


def _fetch_census_vocab() -> list[str]:
    """Return the human ``tissue_general`` vocabulary from the Census, or [].

    Reads the small pre-aggregated ``summary_cell_counts`` table (~1.7k rows, a
    few seconds) rather than scanning the full per-cell ``obs`` (tens of millions
    of rows). Blocking — call via ``asyncio.to_thread``.
    """
    import cellxgene_census

    with cellxgene_census.open_soma(census_version=config.census_version) as census:
        df = (census["census_info"]["summary_cell_counts"]
              .read().concat().to_pandas())

    mask = df["category"] == "tissue_general"
    if "organism" in df.columns:
        mask = mask & (df["organism"] == "Homo sapiens")
    labels = sorted({str(x) for x in df.loc[mask, "label"].dropna().tolist()})
    log.info("Census tissue_general vocabulary: %d terms", len(labels))
    return labels


def _entry_fields(raw) -> tuple[str, str, str]:
    """Normalize one ``tissues`` entry to ``(tissue, classification, reason)``.

    Accepts the classified object shape and tolerates a bare string (treated as
    an unclassified ``"origin"``) so a model that ignores the schema still yields
    a usable pick rather than an empty set.
    """
    if isinstance(raw, dict):
        return (
            str(raw.get("tissue", "")).strip(),
            str(raw.get("classification", "")).strip().lower(),
            str(raw.get("reason", "")).strip(),
        )
    return str(raw).strip(), "origin", ""


async def _llm_map_tissues(context: str, allowed: list[str]) -> dict:
    """Map ``context`` to ranked origin/lineage tissues (temp 0), validated.

    Returns ``{"tissues": [...canonical, capped...], "details": [...],
    "rationale": str}``. Entries the model itself labels ``"neither"`` (metastasis,
    diagnosis, or treatment sites — no disease-relevant signal in a normal-cell
    Census) are dropped, as are picks outside ``allowed``. ``tissues`` may be empty
    (nothing survived or the call failed) — the caller applies the "lung" default.
    """
    allowed_sorted = sorted(allowed)
    user = (
        f"Disease context: {context}\n\n"
        "Allowed tissue_general vocabulary (choose ONLY from these, verbatim):\n"
        + wrap_source("cellxgene_census:tissue_general", "\n".join(allowed_sorted))
    )
    try:
        result, _usage = await call_tool(
            model=config.census_tissue_model,
            system_prompt=_MAPPING_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
            tools=MAPPING_TOOL,
            tool_name="map_disease_tissue",
            max_tokens=1024,
            label=f"census_tissue[{context}]",
        )
    except Exception as exc:  # noqa: BLE001 — never fail a run over tissue mapping
        log.warning("LLM tissue mapping failed for %r: %s", context, exc)
        return {"tissues": [], "details": [], "rationale": ""}

    canonical = {t.lower(): t for t in allowed}
    details: list[dict] = []
    seen: set[str] = set()
    out_of_vocab: list[str] = []
    rejected: list[str] = []
    for raw in result.get("tissues", []):
        name, classification, reason = _entry_fields(raw)
        canon = canonical.get(name.lower())
        if not canon:
            out_of_vocab.append(name)
            continue
        # The model grades its own picks; "neither" means metastasis/diagnosis/
        # treatment site, which carries no signal in a normal-cell Census.
        if classification == "neither":
            rejected.append(canon)
            continue
        if canon in seen:
            continue
        seen.add(canon)
        details.append(
            {"tissue": canon, "classification": classification, "reason": reason}
        )

    if out_of_vocab:
        log.info("Dropped %d out-of-vocabulary tissue(s) for %r: %s",
                 len(out_of_vocab), context, out_of_vocab)
    if rejected:
        log.info("Dropped %d tissue(s) self-labelled 'neither' for %r: %s",
                 len(rejected), context, rejected)

    details = details[: max(1, config.census_tissue_max)]
    return {
        "tissues": [d["tissue"] for d in details],
        "details": details,
        "rationale": result.get("rationale", ""),
    }


def resolve_census_tissue(context: str) -> list[str]:
    """Resolve the ranked tissue set for ``context`` (no network).

    Precedence: manual ``CENSUS_TISSUE`` env (comma-separated) > cache file >
    ``["lung"]``. Used by ``ensure_census_tissue`` and safe for standalone reads.
    """
    manual = os.getenv("CENSUS_TISSUE")
    if manual and manual.strip():
        return [t.strip() for t in manual.split(",") if t.strip()]
    cached = load_cached_census_tissue(context)
    if cached:
        return cached
    return [DEFAULT_TISSUE]


async def ensure_census_tissue(context: str) -> list[str] | None:
    """Populate the Census-tissue cache for ``context`` if needed (startup hook).

    No-ops (returns ``None``) when a manual ``CENSUS_TISSUE`` override is set or
    ``AUTO_CENSUS_TISSUE`` is disabled. On a fresh, version-matching cache hit it
    applies the cached set to ``config.census_tissue`` without any network/LLM
    call. Otherwise it fetches the live vocabulary + an LLM ranking, writes the
    cache, and sets ``config.census_tissue`` (comma-joined) so the enriched cache
    key tracks the resolved set. Degrades to ``["lung"]`` (cache unwritten, so it
    retries) if the vocabulary or the mapping yields nothing.
    """
    manual = os.getenv("CENSUS_TISSUE")
    if manual and manual.strip():
        log.info("CENSUS_TISSUE set manually (%s); skipping derivation.", manual)
        return None
    if not config.auto_census_tissue:
        log.info("AUTO_CENSUS_TISSUE disabled; using default/config census tissue.")
        return None

    cached = load_cached_census_tissue(context)
    if cached is not None and not config.refresh_census_tissue:
        config.census_tissue = ",".join(cached)
        log.info("Census-tissue cache hit for %r → %s; reusing.", context, cached)
        return cached

    log.info("Deriving Census tissue for %r (vocabulary + LLM)…", context)
    try:
        vocab = await asyncio.to_thread(_fetch_census_vocab)
    except Exception as exc:  # noqa: BLE001 — vocab fetch must not abort the run
        log.warning("Census vocabulary fetch failed for %r: %s", context, exc)
        vocab = []
    if not vocab:
        config.census_tissue = DEFAULT_TISSUE
        log.warning(
            "No Census vocabulary for %r; defaulting census tissue to %s "
            "(cache unwritten, retries next run).", context, DEFAULT_TISSUE,
        )
        return [DEFAULT_TISSUE]

    mapping = await _llm_map_tissues(context, vocab)
    tissues = mapping["tissues"]
    if not tissues:
        config.census_tissue = DEFAULT_TISSUE
        log.warning(
            "No valid tissue derived for %r; defaulting to %s (cache unwritten).",
            context, DEFAULT_TISSUE,
        )
        return [DEFAULT_TISSUE]

    _write_cache(
        context, tissues, mapping.get("rationale", ""), mapping.get("details", [])
    )
    config.census_tissue = ",".join(tissues)
    log.info("Census tissue for %r → %s", context, tissues)
    return tissues

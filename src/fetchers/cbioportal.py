"""cBioPortal panel fetcher (plan Step 2) — one study, one call per run.

Returns a JSON-serializable *panel snapshot* for the whole target panel: the
deduplicated cohort, which samples were **profiled** for each gene (the correct
denominator — an absent mutation call on an unprofiled sample is not evidence
of wild-type), which were **altered**, and per-sample TMB for the optional
hypermutation sensitivity analysis. Statistics live in ``src/cbioportal.py``.

Cohort rules (prespecified, panel-independent):
  * One sample per patient: prefer a primary-tumor sample, then the
    lexicographically smallest sample ID. Computed over the whole study before
    any gene is considered, so adding a gene to the panel can never change
    which sample is kept for another gene.
  * Profiled and altered samples are kept **per alteration type** (mutation,
    copy number). A sample sequenced for mutations but without copy-number data
    has *unknown* CNA status, not "no amplification" — so the "any alteration"
    analysis (``src/cbioportal.py``) counts only samples profiled for **every**
    configured type, and each type is also analysed on its own denominator.
    Within one type, several profiles are unioned.
  * Nothing is excluded for hypermutation here — that is an opt-in, labeled
    sensitivity analysis downstream, never a silent default.

Endpoints follow the public cBioPortal REST API (``/api``); they are exercised
against mocked responses in tests and still need a live confirmation run.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from src.utils import retry

log = logging.getLogger("bio_annot.cbioportal")

CBIOPORTAL_API = "https://www.cbioportal.org/api"

# Configured profile type → cBioPortal molecularAlterationType.
PROFILE_TYPES = {
    "MUTATION_EXTENDED": "MUTATION_EXTENDED",
    "COPY_NUMBER_ALTERATION": "COPY_NUMBER_ALTERATION",
}
TMB_ATTRIBUTE = "TMB_NONSYNONYMOUS"


def dedupe_samples(samples: list[dict]) -> tuple[list[dict], int]:
    """One sample per patient (primary tumor first, then smallest sample ID).

    Returns ``(kept, n_dropped)``; kept samples are sorted by sample ID so the
    snapshot (and its content hash) is order-stable.
    """
    best: dict[str, dict] = {}
    for s in samples:
        rank = (0 if "primary" in (s.get("sampleType") or "").lower() else 1, s["sampleId"])
        current = best.get(s["patientId"])
        if current is None or rank < current[0]:
            best[s["patientId"]] = (rank, s)
    kept = sorted((s for _, s in best.values()), key=lambda s: s["sampleId"])
    return [{"sampleId": s["sampleId"], "patientId": s["patientId"]} for s in kept], \
        len(samples) - len(kept)


async def _get(client: httpx.AsyncClient, path: str, **params) -> Any:
    resp = await client.get(f"{CBIOPORTAL_API}{path}", params=params or None)
    resp.raise_for_status()
    return resp.json()


async def _post(client: httpx.AsyncClient, path: str, body: dict, **params) -> Any:
    resp = await client.post(f"{CBIOPORTAL_API}{path}", json=body, params=params or None)
    resp.raise_for_status()
    return resp.json()


async def _profiled_samples(
    client: httpx.AsyncClient, profile_id: str, sample_list: str,
    entrez_ids: list[int], panel_cache: dict,
) -> dict[int, set[str]]:
    """``{entrez: {sampleId profiled for it in this profile}}``."""
    rows = await _post(client, f"/molecular-profiles/{profile_id}/gene-panel-data/fetch",
                       {"sampleListId": sample_list})
    out: dict[int, set[str]] = {e: set() for e in entrez_ids}
    for row in rows:
        if not row.get("profiled"):
            continue
        panel_id = row.get("genePanelId")
        if not panel_id:  # whole-exome/genome: every gene profiled
            for e in entrez_ids:
                out[e].add(row["sampleId"])
            continue
        if panel_id not in panel_cache:
            panel = await _get(client, f"/gene-panels/{panel_id}")
            panel_cache[panel_id] = {g["entrezGeneId"] for g in panel.get("genes", [])}
        for e in entrez_ids:
            if e in panel_cache[panel_id]:
                out[e].add(row["sampleId"])
    return out


async def _altered_samples(
    client: httpx.AsyncClient, profile_id: str, alteration_type: str,
    sample_list: str, entrez_ids: list[int],
) -> dict[int, set[str]]:
    body = {"entrezGeneIds": entrez_ids, "sampleListId": sample_list}
    if alteration_type == "MUTATION_EXTENDED":
        rows = await _post(client, f"/molecular-profiles/{profile_id}/mutations/fetch",
                           body, projection="SUMMARY")
    else:
        rows = await _post(client, f"/molecular-profiles/{profile_id}/discrete-copy-number/fetch",
                           body, discreteCopyNumberEventType="HOMDEL_AND_AMP")
    out: dict[int, set[str]] = {e: set() for e in entrez_ids}
    for row in rows:
        if row.get("entrezGeneId") in out:
            out[row["entrezGeneId"]].add(row["sampleId"])
    return out


@retry
async def fetch_panel_snapshot(
    study: str, entrez_by_gene: dict[str, int], profile_types: list[str],
    client: httpx.AsyncClient | None = None,
) -> dict:
    """Fetch the panel snapshot for ``study`` and the genes in ``entrez_by_gene``.

    Genes without a validated Entrez ID are listed under ``unresolved`` and get
    no profiled/altered data (downstream status ``not_profiled`` is wrong for
    them — they are ``unavailable``; the stats module handles that).
    """
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    try:
        sample_list = f"{study}_all"
        resolved = {g: int(e) for g, e in entrez_by_gene.items() if e}
        entrez_ids = sorted(set(resolved.values()))
        profiles = [p for p in await _get(client, f"/studies/{study}/molecular-profiles")
                    if p.get("molecularAlterationType") in
                    {PROFILE_TYPES[t] for t in profile_types if t in PROFILE_TYPES}]
        samples, dropped = dedupe_samples(await _get(client, f"/studies/{study}/samples"))
        kept = {s["sampleId"] for s in samples}

        types = sorted({p["molecularAlterationType"] for p in profiles})
        profiled = {t: {e: set() for e in entrez_ids} for t in types}
        altered = {t: {e: set() for e in entrez_ids} for t in types}
        panel_cache: dict = {}
        for profile in profiles:
            pid, ptype = profile["molecularProfileId"], profile["molecularAlterationType"]
            prof, alt = await asyncio.gather(
                _profiled_samples(client, pid, sample_list, entrez_ids, panel_cache),
                _altered_samples(client, pid, ptype, sample_list, entrez_ids),
            )
            for e in entrez_ids:
                profiled[ptype][e] |= prof[e] & kept
                altered[ptype][e] |= alt[e] & kept & prof[e]

        tmb_rows = await _get(client, f"/studies/{study}/clinical-data",
                              clinicalDataType="SAMPLE", attributeId=TMB_ATTRIBUTE)
        tmb = {}
        for row in tmb_rows:
            try:
                if row["sampleId"] in kept:
                    tmb[row["sampleId"]] = float(row["value"])
            except (KeyError, TypeError, ValueError):
                continue

        log.info("cBioPortal %s: %d patients (%d duplicate samples dropped), %d profiles",
                 study, len(samples), dropped, len(profiles))
        return {
            "study": study,
            "profiles": [{"id": p["molecularProfileId"],
                          "type": p["molecularAlterationType"]} for p in profiles],
            "samples": samples,
            "duplicate_samples_dropped": dropped,
            "genes": {g: e for g, e in sorted(resolved.items())},
            "unresolved": sorted(g for g, e in entrez_by_gene.items() if not e),
            "alteration_types": types,
            # {alteration type: {entrez: [sampleId]}}
            "profiled": {t: {str(e): sorted(profiled[t][e]) for e in entrez_ids}
                         for t in types},
            "altered": {t: {str(e): sorted(altered[t][e]) for e in entrez_ids}
                        for t in types},
            "tmb": dict(sorted(tmb.items())),
        }
    finally:
        if own:
            await client.aclose()

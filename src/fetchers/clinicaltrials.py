"""ClinicalTrials.gov competitive landscape (plan Step 3c) — report-only.

:func:`fetch_trials` runs one API v2 search per term (the gene symbol and its
cached PubMed aliases, or a curated antigen name), each restricted to the
disease context. **Every query keeps its own ``total_count``** and is labeled
``partial (top N of total_count)`` when it retrieved fewer than it matched —
never one global label. Studies are deduplicated across queries by NCT ID, and
each study records which queries surfaced it.

Direct-target and related-antigen searches are separate calls whose results the
caller stores under separate keys (``direct_target_evidence`` vs
``related_antigen_evidence``); they are never merged into one list.
"""

from __future__ import annotations

import logging

import httpx
import pandas as pd

from src.utils import retry

log = logging.getLogger("bio_annot.clinicaltrials")

CTGOV_API = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = ("NCTId,BriefTitle,Phase,OverallStatus,LeadSponsorName,InterventionName,"
          "StartDate")


def _study(raw: dict) -> dict:
    ps = raw.get("protocolSection") or {}
    ident = ps.get("identificationModule") or {}
    return {
        "nct_id": ident.get("nctId"),
        "title": ident.get("briefTitle"),
        "phases": (ps.get("designModule") or {}).get("phases") or [],
        "status": (ps.get("statusModule") or {}).get("overallStatus"),
        "start_date": ((ps.get("statusModule") or {}).get("startDateStruct") or {}).get("date"),
        "sponsor": ((ps.get("sponsorCollaboratorsModule") or {}).get("leadSponsor")
                    or {}).get("name"),
        "interventions": [i.get("name") for i in
                          (ps.get("armsInterventionsModule") or {}).get("interventions") or []],
    }


async def search_trials(client: httpx.AsyncClient, term: str, condition: str,
                        max_results: int) -> dict:
    params = {"query.term": term, "countTotal": "true", "pageSize": max_results,
              "fields": FIELDS}
    if condition:
        params["query.cond"] = condition
    resp = await client.get(CTGOV_API, params=params)
    resp.raise_for_status()
    body = resp.json()
    studies = [_study(s) for s in body.get("studies") or []]
    total = int(body.get("totalCount") or len(studies))
    return {
        "query": term, "condition": condition, "total_count": total,
        "retrieved_count": len(studies),
        "label": (f"partial (top {len(studies)} of {total})" if len(studies) < total
                  else f"complete ({total})"),
        "studies": studies,
    }


def summarize(studies: list[dict]) -> dict:
    """Phase / status / sponsor counts over deduplicated studies (vectorized)."""
    if not studies:
        return {"by_phase": {}, "by_status": {}, "top_sponsors": {}}
    df = pd.DataFrame(studies)
    phases = df.explode("phases")["phases"].fillna("NA")
    return {
        "by_phase": phases.value_counts().sort_index().to_dict(),
        "by_status": df["status"].fillna("UNKNOWN").value_counts().to_dict(),
        "top_sponsors": df["sponsor"].fillna("UNKNOWN").value_counts().head(5).to_dict(),
    }


@retry
async def fetch_trials(terms: list[str], condition: str, max_results: int,
                       client: httpx.AsyncClient | None = None) -> dict:
    """Search each term; dedupe by NCT ID; keep per-query totals and labels."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    try:
        queries = [await search_trials(client, t, condition, max_results)
                   for t in dict.fromkeys(t for t in terms if t)]
    finally:
        if own:
            await client.aclose()
    by_id: dict[str, dict] = {}
    for q in queries:
        for study in q.pop("studies"):
            entry = by_id.setdefault(study["nct_id"], {**study, "matched_queries": []})
            entry["matched_queries"].append(q["query"])
    studies = sorted(by_id.values(), key=lambda s: s["nct_id"] or "")
    return {"queries": queries, "studies": studies, "summary": summarize(studies)}

"""Autonomous target discovery (plan Step 8).

Runs as the first step of ``pipeline.main()`` inside the already-spawned child
process (so it reads the submitted environment and sits under the launcher's
existing process-group cancel), then hands the normal pipeline a gene list.

Candidate selection: OpenTargets' overall association score already folds in
literature and known-drug evidence, so cutting on it would bake that bias into
discovery. Instead each configured **evidence datatype channel** (genetic
association, somatic mutation, …) is queried *ordered by that datatype's own
score*; the top candidates of each channel are unioned, deduplicated, and each
candidate records which channel(s) surfaced it.

Literature support is recorded as metadata (``{"literature_support", "reason"}``),
never used to include or exclude a candidate. Downstream, every candidate ends
in exactly one recorded terminal status — ``ranked``, ``insufficient_evidence``
(failed the confidence gate), ``unresolved_identity`` or ``processing_failure``
— so no outcome looks like "never discovered".

Files, mirroring annotations.jsonl / final_annotations.json:
``discovery_candidates.jsonl`` (full inventory written first with every
candidate ``pending``, then one status line per candidate as it resolves) and a
consolidated ``discovery_candidates.json`` at the end.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx

from src.cache.store import atomic_write_json, utc_now_iso
from src.utils import retry

log = logging.getLogger("bio_annot.discovery")

OPENTARGETS_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"
DISCOVERY_LINE = "DISCOVERY status={status} genes={n}"
JSONL = "discovery_candidates.jsonl"
JSON = "discovery_candidates.json"
TERMINAL = ("ranked", "insufficient_evidence", "unresolved_identity", "processing_failure")

_DISEASE_SEARCH = """
query ($q: String!) {
  search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 1}) {
    hits { id name }
  }
}"""

_ASSOCIATED = """
query ($efo: String!, $size: Int!, $order: String!) {
  disease(efoId: $efo) {
    id name
    associatedTargets(page: {index: 0, size: $size}, orderByScore: $order) {
      count
      rows { score target { id approvedSymbol } datatypeScores { id score } }
    }
  }
}"""


async def _gql(client: httpx.AsyncClient, query: str, variables: dict) -> dict:
    resp = await client.post(OPENTARGETS_GRAPHQL, json={"query": query, "variables": variables})
    resp.raise_for_status()
    body = resp.json()
    if body.get("errors"):
        raise RuntimeError(f"OpenTargets GraphQL errors: {str(body['errors'])[:300]}")
    return body.get("data") or {}


@retry
async def discover_targets_for_disease(
    disease_term: str, channels: list[str], limit_per_channel: int,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """Union of per-channel top candidates → ``{disease, candidates}``.

    A candidate enters a channel only with a positive score *in that channel*;
    the channel list is preserved per candidate.
    """
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    try:
        hits = ((await _gql(client, _DISEASE_SEARCH, {"q": disease_term}))
                .get("search") or {}).get("hits") or []
        if not hits:
            return {"disease": None, "query": disease_term, "candidates": []}
        efo = hits[0]["id"]
        by_symbol: dict[str, dict] = {}
        for channel in channels:
            data = await _gql(client, _ASSOCIATED,
                              {"efo": efo, "size": limit_per_channel, "order": channel})
            rows = (((data.get("disease") or {}).get("associatedTargets") or {})
                    .get("rows") or [])
            for row in rows:
                scores = {d["id"]: d["score"] for d in row.get("datatypeScores") or []}
                if not scores.get(channel):
                    continue
                symbol = (row.get("target") or {}).get("approvedSymbol", "").upper()
                if not symbol:
                    continue
                entry = by_symbol.setdefault(symbol, {
                    "gene": symbol, "ensembl_id": row["target"].get("id"),
                    "channels": [], "channel_scores": {},
                    "overall_score": row.get("score"),
                    **literature_triage(scores),
                })
                entry["channels"].append(channel)
                entry["channel_scores"][channel] = scores[channel]
        candidates = sorted(by_symbol.values(), key=lambda c: c["gene"])
        return {"disease": {"id": efo, "name": hits[0].get("name")},
                "query": disease_term, "candidates": candidates}
    finally:
        if own:
            await client.aclose()


def literature_triage(datatype_scores: dict) -> dict:
    """Metadata only — never a filter at discovery time."""
    lit = datatype_scores.get("literature") or 0
    return {"literature_support": bool(lit),
            "reason": (f"OpenTargets literature datatype score {lit:.2f}" if lit
                       else "no OpenTargets literature evidence (still included)")}


# ── run-directory protocol ────────────────────────────────────────────────────

def write_inventory(run_dir: Path, discovery: dict) -> list[str]:
    """Write the gene list (atomically, same format as inputs/target_genes.txt)
    and the full pending inventory. Returns the genes."""
    genes = [c["gene"] for c in discovery["candidates"]]
    tmp = Path(run_dir) / ".target_genes.txt.part"
    tmp.write_text("".join(f"{g}\n" for g in genes), encoding="utf-8")
    tmp.replace(Path(run_dir) / "target_genes.txt")
    with open(Path(run_dir) / JSONL, "w", encoding="utf-8") as f:
        f.write(json.dumps({"event": "discovery", "at": utc_now_iso(),
                            "disease": discovery.get("disease"),
                            "query": discovery.get("query")}) + "\n")
        for c in discovery["candidates"]:
            f.write(json.dumps({**c, "status": "pending"}) + "\n")
    return genes


def append_status(run_dir: Path, gene: str, status: str, reason: str = "") -> None:
    assert status in TERMINAL, status
    with open(Path(run_dir) / JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"gene": gene, "status": status, "reason": reason,
                            "at": utc_now_iso()}) + "\n")


def terminal_status(gene: str, final_annotations: dict, failed: dict,
                    identity_unresolved: set) -> tuple[str, str]:
    """Precedence: a processing error, then identity, then the gate."""
    if gene in failed:
        return "processing_failure", failed[gene]
    if gene in final_annotations:
        return "ranked", ""
    if gene in identity_unresolved:
        return "unresolved_identity", "HGNC could not resolve this symbol"
    return "insufficient_evidence", "no source cleared the confidence gate"


def consolidate(run_dir: Path) -> dict:
    """Fold the JSONL log into ``discovery_candidates.json`` (latest status wins;
    candidates never resolved stay ``pending``)."""
    header, by_gene = {}, {}
    for line in (Path(run_dir) / JSONL).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("event") == "discovery":
            header = entry
        elif entry.get("gene"):
            by_gene.setdefault(entry["gene"], {}).update(entry)
    out = {**header, "candidates": [by_gene[g] for g in sorted(by_gene)]}
    atomic_write_json(Path(run_dir) / JSON, out)
    return out

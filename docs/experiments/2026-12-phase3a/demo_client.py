"""Phase 3A demonstration: a real MCP client (mcp 2.3.0 SDK, stdio) against the
read-only server, answering the five checkpoint questions from existing runs only.

The server is launched inside an unprivileged network namespace
(``unshare -rn``), so it has no network at all: any external request would fail
loudly. The client is scripted (no model in the loop, so no paid call). Before
and after, every file under ``outputs/`` is fingerprinted (size + mtime) to show
nothing was written.

Usage (repo root):  python docs/experiments/2026-12-phase3a/demo_client.py OUT_JSON
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

REPO = Path(__file__).resolve().parents[3]


def fingerprint(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()}


async def main(out_path: str) -> None:
    unshare = shutil.which("unshare")
    command, args = ((unshare, ["-rn", sys.executable, "mcp_server.py"]) if unshare
                     else (sys.executable, ["mcp_server.py"]))
    params = StdioServerParameters(command=command, args=args, cwd=str(REPO),
                                   env={"PYTHONDONTWRITEBYTECODE": "1"})
    before = fingerprint(REPO / "outputs")
    transcript: list[dict] = []

    async with Client(params) as client:
        async def ask(name: str, arguments: dict) -> dict:
            r = await client.call_tool(name, arguments)
            body = (r.structured_content or {}).get("result") if not r.is_error else " ".join(
                getattr(c, "text", "") for c in r.content)
            transcript.append({"tool": name, "arguments": arguments, "is_error": r.is_error,
                               "result": body})
            return body

        listed = (await client.list_tools()).tools
        runs = await ask("list_runs", {"limit": 20})
        rms = next(r["run_id"] for r in runs if r["disease_context"] == "rhabdomyosarcoma")
        nb = next(r["run_id"] for r in runs if r["disease_context"] == "neuroblastoma")
        adaptive = [r["run_id"] for r in runs if r["disease_context"] == "neuroblastoma"]

        answers = {}
        # Q1 — Why is FGFR4 penalized in the last RMS run?
        safety = await ask("explain_safety_flag", {"gene": "FGFR4", "run_id": rms})
        ranking = await ask("get_priority_ranking", {"run_id": rms, "top_n": 10})
        answers["Q1"] = {"run": rms, "safety": safety,
                         "fgfr4_row": next(r for r in ranking["rows"] if r["gene"] == "FGFR4")}

        # Q2 — What surface evidence supports CD276? (any run that has it)
        hits = await ask("search_cached_genes", {"query": "CD276"})
        with_surface = []
        for run_id in hits[0]["runs"] if hits else []:
            rec = await ask("get_gene_annotation", {"gene": "CD276", "run_id": run_id})
            if isinstance(rec, dict) and rec.get("surface_evidence"):
                with_surface.append({"run": run_id, "surface_evidence": rec["surface_evidence"]})
        answers["Q2"] = {"runs_holding_CD276": hits[0]["runs"] if hits else [],
                         "runs_with_surface_evidence": with_surface}

        # Q3 — Compare CD276 and GPC2 in neuroblastoma (latest NB run).
        nb_rank = await ask("get_priority_ranking", {"run_id": nb, "top_n": 10})
        pair = {}
        for gene in ("CD276", "GPC2"):
            rec = await ask("get_gene_annotation", {"gene": gene, "run_id": nb})
            pair[gene] = {
                "rank_row": next(r for r in nb_rank["rows"] if r["gene"] == gene),
                "modality": (rec.get("modality") or {}).get("modality_class"),
                "tractability": {k: (rec.get("tractability") or {}).get(k)
                                 for k in ("score", "top_bucket")},
                "known_drugs": [d.get("name") for d in rec.get("known_drugs") or []][:5],
                "safety": (await ask("explain_safety_flag",
                                     {"gene": gene, "run_id": nb}))["explanation"]}
        answers["Q3"] = {"run": nb, "genes": pair}

        # Q4 — Why did the GPC2 adaptive investigation stop?
        traces = {}
        for run_id in adaptive:
            t = await ask("get_decision_trace", {"gene": "GPC2", "run_id": run_id})
            if t.get("investigated"):
                traces[run_id] = t
        answers["Q4"] = traces

        # Q5 — Did enabling surface evidence change the ranking?
        flags = {}
        for r in runs:
            prov = await ask("get_run_provenance", {"run_id": r["run_id"], "gene": None})
            flags[r["run_id"]] = (prov["config"].get("enable_surface_evidence")
                                  if isinstance(prov, dict) and prov.get("has_run_config")
                                  else "no run_config")
        compare = await ask("compare_runs", {"run_a": adaptive[1], "run_b": adaptive[0]})
        answers["Q5"] = {"enable_surface_evidence_by_run": flags,
                         "compare_latest_two_nb_runs": {
                             k: compare[k] for k in ("run_a", "run_b", "same_ranking_order",
                                                     "config_differences")}}

        # Boundaries seen from the client side.
        probes = [await ask("get_gene_annotation", {"gene": "CD276", "run_id": "../../.env"}),
                  await ask("get_run_provenance", {"run_id": "20261207_phase1_B/../..",
                                                   "gene": None})]

    after = fingerprint(REPO / "outputs")
    result = {
        "server_command": [Path(command).name] + [Path(a).name if "/" in a else a for a in args],
        "network_namespace_isolated": bool(unshare),
        "tools": [{"name": t.name, "read_only_hint": t.annotations.read_only_hint,
                   "input_schema": t.input_schema} for t in listed],
        "answers": answers, "boundary_probes": probes,
        "tool_calls": len(transcript),
        "tool_errors": sum(t["is_error"] for t in transcript),
        "outputs_unchanged": before == after, "outputs_files_checked": len(before),
    }
    Path(out_path).write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: v for k, v in result.items() if k not in ("tools", "answers")},
                     indent=1, default=str))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))

"""Cost of a run from its log, counting every LLM call (V2 Phase 1B).

    python docs/experiments/2026-12-phase1/tally_cost.py LOG [LOG ...]

RunStats' "Est. cost" omits decision calls and the broaden_literature
extraction (their usage is discarded in src/orchestrator.py), so the budget is
tracked from the per-call token lines src/llm.py logs for *every* live call:
extraction, merge, decisions, helpers, fallbacks and retried attempts.
Cache hits log no token line and cost nothing. Priced with src/models.py at
the requested model (Phase 1 uses claude-sonnet-4-6 everywhere, no fallback).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.models import call_cost  # noqa: E402

MODEL = "claude-sonnet-4-6"
LINE = re.compile(r"\| src\.llm \| (?P<label>[a-z_]+)\((?P<what>[^)]*)\).*?tokens: input=(?P<i>\d+) "
                  r"output=(?P<o>\d+) cache_read=(?P<cr>\d+) cache_created=(?P<cc>\d+)")
HIT = re.compile(r"\| src\.llm \| (?P<label>[a-z_]+)\(.*LLM cache hit")


def tally(log: Path) -> dict:
    calls, hits, cost = Counter(), Counter(), 0.0
    tokens = Counter()
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := LINE.search(line):
            usage = {"input_tokens": int(m["i"]), "output_tokens": int(m["o"]),
                     "cache_read_input_tokens": int(m["cr"]),
                     "cache_creation_input_tokens": int(m["cc"])}
            calls[m["label"]] += 1
            tokens.update(usage)
            cost += call_cost(MODEL, usage)
        elif m := HIT.search(line):
            hits[m["label"]] += 1
    return {"log": log.name, "live_calls": dict(calls), "live_calls_total": sum(calls.values()),
            "cache_hits": dict(hits), "tokens": dict(tokens), "cost_usd": round(cost, 4)}


if __name__ == "__main__":
    results = [tally(Path(p)) for p in sys.argv[1:]]
    for r in results:
        print(json.dumps(r, indent=1))
    print(f"TOTAL cost_usd={sum(r['cost_usd'] for r in results):.4f}")

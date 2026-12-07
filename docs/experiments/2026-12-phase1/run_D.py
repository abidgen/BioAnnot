"""Run D — DETERMINISTIC INTEGRATION (V2 Phase 1B). Not a scientific run. $0 in LLM calls.

    env <D settings> python docs/experiments/2026-12-phase1/run_D.py RECORDS_JSON OUT_JSON [--replay]

Exercises the real execution and replay paths whatever the model chose in run B:
``pipeline.maybe_investigate`` → ``orchestrator.investigate`` → ``llm_decide`` →
``call_tool`` (request hash, decisions-layer cache, attempt log) →
``make_action_runner`` (real public-API fetches through the source cache).

Only the network call to the model is replaced: ``src.llm._call_api`` becomes a
stub that always selects ``trials_wide`` and ``chembl_include_homology`` when
offered (both free public APIs), else returns sufficient=true. The Anthropic
client itself is replaced by one that raises, so no paid call is possible.

Run with ``CACHE_DIR=outputs/cache_phase1_D`` so stub decisions never share a
cache with real ones, and ``ADAPTIVE_PRECHECK_CONFIDENCE=1.01`` to bypass the
pre-check for this run only.

``--replay`` (run C'): the stub raises if reached. A pass means every decision
came from the decisions-layer cache and the supplements match run D's.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

import pipeline  # noqa: E402  (reads RUN_DIR at import; set it in the env)
from src import llm  # noqa: E402
from src.cache.layers import CachePolicy  # noqa: E402
from src.orchestrator import SCORED_FIELDS  # noqa: E402

STUB_MODEL = "stub-deterministic-no-llm"
PICK = ("trials_wide", "chembl_include_homology")
stub_calls: list[str] = []


def _offered(messages: list[dict]) -> list[dict]:
    text = messages[0]["content"]
    menu = text.split("choose only from these:\n", 1)[1].split("\n\nCurrent record state:", 1)[0]
    return json.loads(menu)


def install_stub(replay: bool) -> None:
    async def stub_call_api(model, system_prompt, messages, schema, max_tokens, label,
                            effort="", timeout=None, max_retries=None):
        stub_calls.append(label)
        if replay:
            raise RuntimeError(f"replay reached the model for {label}")
        picks = [{"action": o["action"], "param": o["param"]}
                 for o in _offered(messages) if o["action"] in PICK]
        decision = ({"sufficient": False, "invoke": picks,
                     "rationale": "deterministic integration stub"} if picks else
                    {"sufficient": True, "invoke": [],
                     "rationale": "deterministic integration stub: nothing to pick"})
        return decision, {"input_tokens": 0, "output_tokens": 0,
                          "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                          "model": STUB_MODEL}

    def no_client():
        raise RuntimeError("run D must not create an Anthropic client")

    llm._call_api = stub_call_api
    llm.get_async_client = no_client
    llm.get_client = no_client


async def main(records_path: Path, out: Path, replay: bool) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    install_stub(replay)
    cfg = pipeline.config
    assert cfg.enable_adaptive_loop and cfg.adaptive_precheck_confidence > 1.0, \
        "run D needs ENABLE_ADAPTIVE_LOOP=true and ADAPTIVE_PRECHECK_CONFIDENCE>1"
    assert "cache_phase1_D" in cfg.cache_dir, "run D must use its own CACHE_DIR"
    policy = CachePolicy.from_config(cfg)
    records = json.loads(records_path.read_text(encoding="utf-8"))
    context = pipeline.RunContext()
    supplements = {}
    for gene in sorted(records):
        record = copy.deepcopy(records[gene])
        record.pop("report_supplement", None)
        before = copy.deepcopy({k: record.get(k) for k in SCORED_FIELDS})
        await pipeline.maybe_investigate(gene, record, cfg, policy, context)
        supplements[gene] = record["report_supplement"]
        assert before == {k: record.get(k) for k in SCORED_FIELDS}, f"scored field changed: {gene}"
    result = {"label": "deterministic integration (not a scientific run)",
              "mode": "replay (C')" if replay else "fresh (D)",
              "stub_model_calls": stub_calls, "budget_remaining": context.budget.remaining,
              "supplements": supplements}
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"mode": result["mode"], "stub_model_calls": stub_calls,
                      "outcomes": {g: s["outcome"] for g, s in supplements.items()}}, indent=1))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2]), "--replay" in sys.argv))

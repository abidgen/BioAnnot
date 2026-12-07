"""Phase 4 feasibility probe (offline, free): can each cached extraction be mapped to its
source deterministically by re-rendering its request hash from the cached snapshots?
No .env, no network, no model call."""
import asyncio, json, os, socket, sys, tempfile
from pathlib import Path
REPO = Path(sys.argv[1]); RUNS = sys.argv[2:]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import dotenv; dotenv.load_dotenv = lambda *a, **k: False          # never read .env
def _no_net(*a, **k): raise RuntimeError("network blocked")
socket.socket.connect = _no_net; socket.create_connection = _no_net
ENV = {"extraction_model": "EXTRACTION_MODEL", "merge_model": "MERGE_MODEL", "max_tokens": "MAX_TOKENS",
       "extraction_max_words": "EXTRACTION_MAX_WORDS", "llm_effort": "LLM_EFFORT",
       "thinking_headroom_tokens": "THINKING_HEADROOM_TOKENS", "disease_context": "DISEASE_CONTEXT"}
run = RUNS[0]
cfg = json.load(open(f"outputs/runs/{run}/run_config.json"))["config"]
for k, e in ENV.items():
    if cfg.get(k) not in (None, ""): os.environ[e] = str(cfg[k])
from src import llm
async def _boom(*a, **k): raise RuntimeError("model call blocked")
llm._call_with_fallback = _boom
import pipeline
from src.cache.layers import CachePolicy
from src.cache.llm_cache import LLMCacheScope, RequestRecorder, llm_cache_scope, recording
from src.extractor import extract_from_text, extract_from_uniprot, extract_from_opentargets
c = pipeline.config
policy = CachePolicy(root=Path(tempfile.mkdtemp()), read_extract=False, read_merge=False)
out = {}
for p in sorted(Path(f"outputs/runs/{run}/raw").glob("*_raw.json")):
    r = json.load(open(p)); gene = r["gene"]; s = r["sources"]
    pm, up, ot = s["pubmed"]["data"] or {}, s["uniprot"]["data"] or {}, s["opentargets"]["data"] or {}
    rendered = {}
    async def go():
        for src, coro in (("pubmed", lambda: extract_from_text(gene, pipeline.pubmed_text(pm.get("abstracts") or [], c.extraction_max_words), pm.get("pmids") or [], pathway_candidates=pipeline.pathway_candidates(up, ot))),
                          ("uniprot", lambda: extract_from_uniprot(gene, up) if up else None),
                          ("opentargets", lambda: extract_from_opentargets(gene, ot) if ot else None)):
            rec = RequestRecorder()
            with llm_cache_scope(LLMCacheScope(policy, "extract", gene, 1)), recording(rec):
                co = coro()
                if co is None: continue
                await co
            (h,) = rec.requests; rendered[h] = src
    asyncio.run(go())
    stored = [l["llm_request_hash"] for l in r["llm"] if l["label"].startswith("extract_from_text")]
    out[gene] = {"stored": len(stored), "mapped": {h: rendered.get(h, "UNMAPPED") for h in stored},
                 "cache_files_exist": all(Path(f"outputs/cache/extract/{gene}_{h}.json").is_file() for h in stored)}
print(json.dumps({run: out}, indent=1))

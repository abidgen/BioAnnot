"""Phase 4 feasibility: deterministic claim tracing on cached data only (no model)."""
import json, re, sys, collections
from pathlib import Path
REPO = Path(sys.argv[1]); MAP = json.load(open(sys.argv[2]))
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
tot = collections.Counter()
for run, genes in MAP.items():
    fa = json.load(open(REPO / f"outputs/runs/{run}/final_annotations.json"))
    for gene, m in genes.items():
        raw = json.load(open(REPO / f"outputs/runs/{run}/raw/{gene}_raw.json"))
        per = {src: json.load(open(REPO / f"outputs/cache/extract/{gene}_{h}.json"))["result"]
               for h, src in m["mapped"].items()}
        absx = {a["pmid"]: norm(a.get("abstract") or "") for a in (raw["sources"]["pubmed"]["data"] or {}).get("abstracts", [])}
        rec = fa[gene]
        def items(r, f):
            v = r.get(f) or []
            if f == "disease_associations": return [d["disease"] for d in v]
            if f == "druggability_notes": return [v] if v else []
            return [x for x in v if not (f == "cellular_states" and str(x).startswith("CellxGene: "))]
        for f in ("functions", "cellular_states", "disease_associations", "interactors", "druggability_notes"):
            for claim in items(rec, f):
                tot[f, "claims"] += 1
                srcs = [s for s, r in per.items() if norm(claim) in {norm(x) for x in items(r, f)}]
                if srcs: tot[f, "exact_in_extraction"] += 1
                if len(srcs) > 1: tot[f, "exact_in_2+_sources"] += 1
                if "pubmed" in srcs:
                    hits = [p for p, t in absx.items() if norm(claim) and norm(claim) in t]
                    tot[f, "pubmed_item_phrase_in_abstract"] += bool(hits)
                    tot[f, "pubmed_items"] += 1
        for d in rec.get("pathway_details") or []:
            tot["pathways", "claims"] += 1
            tot["pathways", d["provenance"]] += 1
            q = norm(d.get("supporting_evidence") or "")
            if q:
                tot["pathways", "with_quote"] += 1
                hits = [p for p, t in absx.items() if q in t]
                tot["pathways", "quote_verbatim_in_1_abstract"] += len(hits) == 1
                tot["pathways", "quote_verbatim_in_2+_abstracts"] += len(hits) > 1
for k in sorted(tot): print(f"{k[0]:22s} {k[1]:32s} {tot[k]}")

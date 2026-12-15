"""Suggestions 2 and 1 (sparse side): BM25 variants over the 102 dev questions, no model server needed.

  doc_path     baseline: tokens(path + text)          (what data/index/bm25 holds)
  doc_nopath   tokens(text)                           -> suggestion 2, the path ablation
  unit_body    units, body only, doc = max unit       -> suggestion 1, units alone
  unit_hdr     units + path + class.symbol header     -> suggestion 1, units + parent header
Writes results/coderag/lists_<variant>.json (top 100 doc ids per query) and sparse_report.json.
"""
import json, sys, time
import bm25s
from common import *
from units import split_units
sys.path.insert(0, str(ROOT / "src"))
from fsrag.index import tokenize  # noqa: E402

s = settings()
docs = load_corpus(s)
queries = dev_queries(s)
qtoks = {q.query_id: tokenize(q.question) for q in queries}


def build(texts):
    t0 = time.time()
    r = bm25s.BM25()
    r.index([tokenize(t) for t in texts], show_progress=False)
    print(f"  indexed {len(texts):,} texts in {time.time()-t0:.0f}s", flush=True)
    return r


def search_docs(r, owner: list[int] | None, k_units=1000, k_docs=100) -> dict[str, list[str]]:
    out = {}
    for q in queries:
        toks = qtoks[q.query_id]
        n = r.scores["num_docs"] if hasattr(r, "scores") else None
        idx, sc = r.retrieve([toks], k=min(k_units if owner else k_docs, len(owner or docs)), show_progress=False)
        best: dict[int, float] = {}
        for i, v in zip(idx[0], sc[0]):
            if v <= 0:
                continue
            d = owner[int(i)] if owner else int(i)
            if d not in best:            # results are sorted, first hit = max unit score
                best[d] = float(v)
        out[q.query_id] = [docs[d].doc_id for d in list(best)[:k_docs]]
    return out


variants: dict[str, dict] = {}
print("doc_path"); r = build([f"{d.path}\n{d.text}" for d in docs]); variants["doc_path"] = search_docs(r, None)
print("doc_nopath"); r = build([d.text for d in docs]); variants["doc_nopath"] = search_docs(r, None)
del r

owner, body, hdr = [], [], []
for i, d in enumerate(docs):
    for h, b in split_units(d.path, d.text):
        owner.append(i); body.append(b)
        hdr.append(f"{d.path}\n{h}\n{b}" if h else f"{d.path}\n{b}")
print(f"{len(owner):,} units from {len(docs):,} chunks")
print("unit_body"); r = build(body); variants["unit_body"] = search_docs(r, owner)
print("unit_hdr"); r = build(hdr); variants["unit_hdr"] = search_docs(r, owner)

# sanity: the baseline must reproduce the stored BM25 top 20 of the main runs
stored = {}
for line in open(ROOT / "results/split5050/runs/retrieval_dev.jsonl"):
    j = json.loads(line)
    if j["mode"] == "bm25":
        stored[j["query_id"]] = j["top20"]
same = sum(variants["doc_path"][q][:20] == stored[q] for q in stored)
print(f"baseline reproduces stored bm25 top-20 exactly for {same}/{len(stored)} queries")

for name, l in variants.items():
    save_lists("bm25_" + name, l)
rep = report(queries, variants, "doc_path", "BM25 only: path ablation (#2) and units (#1)")
rep["baseline_reproduces_stored_top20"] = f"{same}/{len(stored)}"
(OUT / "sparse_report.json").write_text(json.dumps(rep, indent=1))
print_report(rep)

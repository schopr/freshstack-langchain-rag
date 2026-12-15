"""Suggestion 2 + 1 inside the full hybrid_hyde pipeline (needs the host model server, embeddings only).

Dense and HyDE ranked lists (top 100) are computed once from data/index/embeddings.npy with
cached HyDE texts, then fused with each BM25 variant from run_sparse.py using the project's RRF.
Reads lists_bm25_*.json; writes NEW files only (safeio.new_path).
"""
import hashlib, json, sys
import numpy as np
from common import *
from safeio import write_new, new_path
sys.path.insert(0, str(ROOT / "src"))
from fsrag import llm  # noqa: E402
from fsrag.retrieve import QUERY_INSTRUCT, rrf, _clip  # noqa: E402

s = settings()
docs = load_corpus(s)
ids = [d.doc_id for d in docs]
queries = dev_queries(s)
emb = np.load(s.index_dir / "embeddings.npy").astype(np.float32)
hyde = {}
for line in open(s.data_dir / "cache" / "hyde.jsonl"):
    r = json.loads(line); hyde[r["key"]] = r["text"]
hkey = lambda q: hashlib.sha1(f"{s.gen_model}\n{q}".encode()).hexdigest()
missing = [q.query_id for q in queries if hkey(q.question) not in hyde]
assert not missing, f"no cached HyDE text for {len(missing)} dev queries"

qv = llm.embed(s, [QUERY_INSTRUCT + _clip(q.question) for q in queries])
hv = llm.embed(s, [hyde[hkey(q.question)] for q in queries])


def top(v, k=100):
    sims = emb @ v
    t = np.argpartition(-sims, k)[:k]
    return [ids[i] for i in t[np.argsort(-sims[t])]]


dense = {q.query_id: top(qv[i]) for i, q in enumerate(queries)}
hyd = {q.query_id: top(hv[i]) for i, q in enumerate(queries)}
p = new_path(OUT / "lists_dense.json"); p.write_text(json.dumps(dense))
p = new_path(OUT / "lists_hyde.json"); p.write_text(json.dumps(hyd))

variants = {}
for name in ("doc_path", "doc_nopath", "unit_body", "unit_hdr"):
    bm = load_lists("bm25_" + name)
    variants["hybrid_hyde/" + name] = {q: rrf([bm[q], dense[q], hyd[q]], s.rrf_k)[:100] for q in bm}
    variants["hybrid/" + name] = {q: rrf([bm[q], dense[q]], s.rrf_k)[:100] for q in bm}

stored = {}
for line in open(ROOT / "results/split5050/runs/retrieval_dev.jsonl"):
    j = json.loads(line)
    if j["mode"] in ("hybrid", "hybrid_hyde"):
        stored[(j["mode"], j["query_id"])] = j["top20"]
for m in ("hybrid", "hybrid_hyde"):
    same = sum(variants[f"{m}/doc_path"][q][:20] == stored[(m, q)] for q in dense)
    print(f"{m}/doc_path reproduces stored top-20 for {same}/{len(dense)} queries")
for n, l in variants.items():
    p = new_path(OUT / f"lists_{n.replace('/', '_')}.json"); p.write_text(json.dumps(l))

for m in ("hybrid_hyde", "hybrid"):
    rep = report(queries, {k.split("/")[1]: v for k, v in variants.items() if k.startswith(m + "/")},
                 "doc_path", f"{m}: BM25 variant inside the fused ranking")
    print_report(rep)
    write_new(OUT / f"{m}_variants_report.json", json.dumps(rep, indent=1))

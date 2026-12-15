"""Suggestion 1, dense side: re-score the top-30 hybrid_hyde candidates by their best structural unit.

Same protocol as the project's reranker experiments (top 30 re-ordered, rest of the ranking kept),
so the numbers compare directly with hybrid_hyde and hybrid_hyde_rerank. Each unit is embedded as
"path / class.symbol / body" (every unit fits the 512-token limit); a chunk's score is the max
cosine over its units. Variants: unit_q (query only), unit_q+hyde (RRF of query and HyDE scores),
base+unit_q (RRF of the original order and unit_q). Writes NEW files only.
"""
import hashlib, json, sys, time
import numpy as np
from common import *
from safeio import write_new, new_path
from units import split_units
sys.path.insert(0, str(ROOT / "src"))
from fsrag import llm  # noqa: E402
from fsrag.retrieve import QUERY_INSTRUCT, rrf, _clip  # noqa: E402

POOL = 30
s = settings()
by_id = {d.doc_id: d for d in load_corpus(s)}
queries = dev_queries(s)
base = load_lists("hybrid_hyde_doc_path")
hyde = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(s.data_dir / "cache" / "hyde.jsonl")}
hkey = lambda q: hashlib.sha1(f"{s.gen_model}\n{q}".encode()).hexdigest()

pool_docs = sorted({d for q in queries for d in base[q.query_id][:POOL]})
unit_text, unit_owner = [], []
for d in pool_docs:
    doc = by_id[d]
    for h, b in split_units(doc.path, doc.text):
        unit_text.append(f"{doc.path}\n{h}\n{b}" if h else f"{doc.path}\n{b}")
        unit_owner.append(d)
print(f"{len(pool_docs):,} pool chunks -> {len(unit_text):,} units", flush=True)

t0, chunks = time.time(), []
for i in range(0, len(unit_text), 256):
    chunks.append(llm.embed(s, unit_text[i:i + 256], batch_size=64))
    print(f"  embedded {min(i + 256, len(unit_text)):,}/{len(unit_text):,} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
U = np.concatenate(chunks)
np.save(new_path(OUT / "unit_emb_pool30.npy"), U.astype(np.float16))
owner_idx: dict[str, list[int]] = {}
for i, d in enumerate(unit_owner):
    owner_idx.setdefault(d, []).append(i)

qv = llm.embed(s, [QUERY_INSTRUCT + _clip(q.question) for q in queries])
hv = llm.embed(s, [hyde[hkey(q.question)] for q in queries])

variants = {"base": base, "unit_q": {}, "unit_q+hyde": {}, "base+unit_q": {}}
for n, q in enumerate(queries):
    pool = base[q.query_id][:POOL]
    sq = {d: float((U[owner_idx[d]] @ qv[n]).max()) for d in pool}
    sh = {d: float((U[owner_idx[d]] @ hv[n]).max()) for d in pool}
    rq = sorted(pool, key=lambda d: -sq[d])
    rh = sorted(pool, key=lambda d: -sh[d])
    rest = base[q.query_id][POOL:]
    variants["unit_q"][q.query_id] = rq + rest
    variants["unit_q+hyde"][q.query_id] = rrf([rq, rh], s.rrf_k) + rest
    variants["base+unit_q"][q.query_id] = rrf([pool, rq], s.rrf_k) + rest
for k, l in variants.items():
    p = new_path(OUT / f"lists_unitdense_{k.replace('+', '_')}.json"); p.write_text(json.dumps(l))

# reference: the stored reranker run on the same pool protocol (top20 only, so not added here)
rep = report(queries, variants, "base", f"Unit-level dense re-scoring of the top {POOL} (hybrid_hyde)")
print_report(rep)
write_new(OUT / "unit_dense_report.json", json.dumps(rep, indent=1))

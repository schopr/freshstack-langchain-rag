"""Suggestion 1 done exactly as in code-rag: their chunker_ast.py (tree-sitter), unmodified, and their
indexing text = the unit's `code` only (parent_class is metadata, NOT prepended; no path prefix).

Applies to .py chunks only (their chunker only handles Python). Non-Python chunks stay whole, as in
the baseline (path + text). A .py chunk the chunker returns nothing for falls back to the whole chunk.
A chunk is scored by its best unit; the ranking stays over the original doc_ids.
Parts: (a) BM25, (b) BM25 fused into hybrid_hyde, (c) dense best-unit over the top-30 pool.
Needs the host model server for (c). Writes NEW files only.
"""
import hashlib, json, sys, time
import bm25s
import numpy as np
from common import *
from safeio import write_new, new_path
from coderag_chunker_ast import chunk_python_file
sys.path.insert(0, str(ROOT / "src"))
from fsrag import llm  # noqa: E402
from fsrag.index import tokenize  # noqa: E402
from fsrag.retrieve import QUERY_INSTRUCT, rrf, _clip  # noqa: E402

s = settings()
docs = load_corpus(s)
by_id = {d.doc_id: d for d in docs}
queries = dev_queries(s)


def ast_units(d):
    """[(text, parent_class)] for one corpus chunk."""
    if not d.path.endswith(".py"):
        return [(f"{d.path}\n{d.text}", None)]
    try:
        cs = chunk_python_file(d.path, d.text)
    except Exception:
        cs = []
    return [(c.code, c.parent_class) for c in cs if c.code.strip()] or [(d.text, None)]


# ---- stats + (a) sparse
t0 = time.time()
owner, texts, n_py, n_fallback, n_parent = [], [], 0, 0, 0
for i, d in enumerate(docs):
    u = ast_units(d)
    if d.path.endswith(".py"):
        n_py += 1
        n_fallback += (len(u) == 1 and u[0][0] == d.text)
    for code, parent in u:
        owner.append(i); texts.append(code); n_parent += parent is not None
print(f"chunker pass {time.time()-t0:.0f}s: {n_py:,} .py chunks, {n_fallback:,} fell back to whole chunk, "
      f"{len(texts):,} units total, {n_parent:,} methods carry a parent_class", flush=True)
r = bm25s.BM25(); r.index([tokenize(t) for t in texts], show_progress=False)
sparse = {}
for q in queries:
    idx, sc = r.retrieve([tokenize(q.question)], k=1000, show_progress=False)
    best = {}
    for i, v in zip(idx[0], sc[0]):
        if v > 0 and owner[int(i)] not in best:
            best[owner[int(i)]] = v
    sparse[q.query_id] = [docs[d].doc_id for d in list(best)[:100]]
p = new_path(OUT / "lists_bm25_ast_exact.json"); p.write_text(json.dumps(sparse))

bm_base = load_lists("bm25_doc_path"); dense = load_lists("dense"); hyd = load_lists("hyde")
hh = {q: rrf([sparse[q], dense[q], hyd[q]], s.rrf_k)[:100] for q in sparse}
hh_base = load_lists("hybrid_hyde_doc_path")
p = new_path(OUT / "lists_hybrid_hyde_ast_exact.json"); p.write_text(json.dumps(hh))
for title, vs, b in (("BM25 only: code-rag AST units (exact)", {"doc_path": bm_base, "ast_exact": sparse}, "doc_path"),
                     ("hybrid_hyde with code-rag AST units in the BM25 list", {"doc_path": hh_base, "ast_exact": hh}, "doc_path")):
    rep = report(queries, vs, b, title); print_report(rep)
    write_new(OUT / ("ast_exact_" + ("bm25" if "BM25 only" in title else "hybrid_hyde") + "_report.json"),
              json.dumps(rep, indent=1))

# ---- (c) dense best-unit over the top-30 pool; non-.py chunks keep their existing embedding
POOL = 30
emb = np.load(s.index_dir / "embeddings.npy").astype(np.float32)
pos = {d.doc_id: i for i, d in enumerate(docs)}
pool_docs = sorted({d for q in queries for d in hh_base[q.query_id][:POOL]})
unit_text, unit_owner = [], []
for d in pool_docs:
    if by_id[d].path.endswith(".py"):
        for code, _ in ast_units(by_id[d]):
            unit_text.append(code); unit_owner.append(d)
print(f"{len(pool_docs):,} pool chunks, {len(unit_text):,} .py units to embed", flush=True)
t0, parts = time.time(), []
for i in range(0, len(unit_text), 256):
    parts.append(llm.embed(s, unit_text[i:i + 256], batch_size=64))
    print(f"  embedded {min(i + 256, len(unit_text)):,}/{len(unit_text):,} ({(time.time()-t0)/60:.1f} min)", flush=True)
U = np.concatenate(parts); np.save(new_path(OUT / "ast_unit_emb_pool30.npy"), U.astype(np.float16))
rows: dict[str, list[int]] = {}
for i, d in enumerate(unit_owner):
    rows.setdefault(d, []).append(i)
hyde = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(s.data_dir / "cache" / "hyde.jsonl")}
hkey = lambda q: hashlib.sha1(f"{s.gen_model}\n{q}".encode()).hexdigest()
qv = llm.embed(s, [QUERY_INSTRUCT + _clip(q.question) for q in queries])
hv = llm.embed(s, [hyde[hkey(q.question)] for q in queries])


def score(d, v):
    return float((U[rows[d]] @ v).max()) if d in rows else float(emb[pos[d]] @ v)


variants = {"base": hh_base, "ast_unit_q": {}, "ast_unit_q+hyde": {}, "base+ast_unit_q": {}}
for n, q in enumerate(queries):
    pool = hh_base[q.query_id][:POOL]; rest = hh_base[q.query_id][POOL:]
    rq = sorted(pool, key=lambda d: -score(d, qv[n])); rh = sorted(pool, key=lambda d: -score(d, hv[n]))
    variants["ast_unit_q"][q.query_id] = rq + rest
    variants["ast_unit_q+hyde"][q.query_id] = rrf([rq, rh], s.rrf_k) + rest
    variants["base+ast_unit_q"][q.query_id] = rrf([pool, rq], s.rrf_k) + rest
for k, l in variants.items():
    p = new_path(OUT / f"lists_astdense_{k.replace('+', '_')}.json"); p.write_text(json.dumps(l))
rep = report(queries, variants, "base", f"code-rag AST units, dense best-unit over top {POOL}")
print_report(rep); write_new(OUT / "ast_exact_dense_report.json", json.dumps(rep, indent=1))

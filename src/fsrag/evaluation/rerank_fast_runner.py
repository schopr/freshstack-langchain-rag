"""Cheaper 4B rerank: only the top POOL_N of the fused pool, each chunk clipped to CLIP chars.

Same variants/outputs as rerank_pool_runner, but scores are cached under their own model key
(<model>_fast<N>_c<CLIP>) so the full-pool scores are untouched. Target: about 1/3 of the full-pool time.

  docker compose run --rm -T -e RERANK_MODEL=hosted_vllm/qwen3-reranker-4b -e LLM_API_BASE=http://host.docker.internal:8081/v1 \
      --entrypoint python app -m fsrag.evaluation.rerank_fast_runner --split dev --pool-n 34 --clip 1200
"""

from __future__ import annotations

import argparse
import json
import time

from .. import llm
from ..config import settings
from ..data import queries_for
from ..retrieve import RERANK_INSTRUCT, _clip, best_window
from .hydeweight_runner import wrrf
from .metrics import paired_diff, query_metrics, summarize
from .runner import _append, _jsonl, _setup, _write

KEYS = ("recall@10", "ndcg@10", "coverage@20", "context_hit@8", "context_coverage@8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rerank_fast_runner")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--pool-k", type=int, default=30)
    p.add_argument("--pool-n", type=int, default=34, help="keep only the first N of the fused pool")
    p.add_argument("--clip", type=int, default=1200, help="chars of chunk window shown to the reranker")
    p.add_argument("--lists", choices=("hydeweight", "units"), default="hydeweight")
    args = p.parse_args(argv)

    s = settings()
    retriever = _setup(s)
    pos = {d.doc_id: i for i, d in enumerate(retriever.idx.docs)}
    queries = queries_for(s, args.split)
    lists = {r["query_id"]: r for r in _jsonl(s.results_dir / "runs" / f"retrieval_{args.split}_{args.lists}_lists.jsonl")}
    cache_path = s.data_dir / "cache" / "rerank_pool.jsonl"
    model = f"{s.rerank_model.split('/', 1)[-1]}_fast{args.pool_n}_c{args.clip}"
    cache = {(r["model"], r["query_id"], r["doc_id"]): r["score"] for r in _jsonl(cache_path)}
    tag = f"{model}" + ("" if args.lists == "hydeweight" else f"_{args.lists}")

    def text(question: str, d: str) -> str:
        doc = retriever.idx.docs[pos[d]]
        return f"{doc.path}\n{best_window(doc.text, question, args.clip)}"

    rows, t0 = [], time.time()
    for i, q in enumerate(queries, 1):
        L = lists[q.query_id]
        fused = wrrf([L["bm25"], L["dense"], L["hyde"]], [1.0, 1.0, 1.0], s.rrf_k)
        full = set(L["bm25"][: args.pool_k]) | set(L["dense"][: args.pool_k]) | set(L["hyde"][: args.pool_k])
        pool = [d for d in fused if d in full][: args.pool_n]
        pool_set = set(pool)
        todo = [d for d in pool if (model, q.query_id, d) not in cache]
        if todo:
            scores = llm.rerank(s, _clip(q.question), [text(q.question, d) for d in todo], instruction=RERANK_INSTRUCT)
            for d, sc in zip(todo, scores):
                cache[(model, q.query_id, d)] = sc
                _append(cache_path, {"model": model, "query_id": q.query_id, "doc_id": d, "score": sc})
        sc = {d: cache[(model, q.query_id, d)] for d in pool}
        reranked = sorted(pool, key=lambda d: -sc[d])
        tail = [d for d in fused if d not in pool_set]
        variants = {"rrf": fused, "rerank": reranked + tail,
                    "rrf+rerank": wrrf([pool, reranked], [1.0, 1.0], s.rrf_k) + tail}
        nuggets = [n["relevant"] for n in q.nuggets]
        for name, ranked in variants.items():
            rows.append({"query_id": q.query_id, "variant": name, "pool": len(pool), "top20": ranked[:20],
                         **query_metrics(ranked[:100], q.relevant, nuggets, s.context_k)})
        eta = (time.time() - t0) / i * (len(queries) - i) / 60
        print(f"  [{i}/{len(queries)}] {q.query_id} pool {len(pool)} scored {len(todo)} (~{eta:.0f} min left)", flush=True)

    with open(s.results_dir / "runs" / f"retrieval_{args.split}_rerankpool_{tag}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    names = ["rrf", "rerank", "rrf+rerank"]
    by = {v: {x["query_id"]: x for x in rows if x["variant"] == v} for v in names}
    ids = sorted(by["rrf"])
    report = {"split": args.split, "rerank_model": s.rerank_model, "pool_n": args.pool_n, "clip": args.clip,
              "lists": args.lists, "n_queries": len(ids),
              "variants": {v: summarize([by[v][q] for q in ids], list(KEYS)) for v in names},
              "paired_vs_rrf": {v: {k: paired_diff([by[v][q][k] for q in ids], [by["rrf"][q][k] for q in ids])
                                    for k in KEYS} for v in names[1:]}}
    _write(s.results_dir / f"retrieval_{args.split}_rerankpool_{tag}.json", report)
    print(json.dumps({v: {k: x["mean"] for k, x in report["variants"][v].items()} for v in names}, indent=1))


if __name__ == "__main__":
    main()

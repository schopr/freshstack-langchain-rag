from __future__ import annotations

import argparse
import json

from ..config import settings
from ..data import queries_for
from .metrics import paired_diff, query_metrics, summarize
from .runner import HydeCache, _append, _jsonl, _setup, _write

KEYS = ("recall@10", "ndcg@10", "coverage@20", "context_hit@8", "context_coverage@8")


def wrrf(lists: list[list[str]], weights: list[float], k: int = 60) -> list[str]:
    score: dict[str, float] = {}
    for ranking, w in zip(lists, weights):
        for rank, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0.0) + w / (k + rank + 1)
    return sorted(score, key=lambda d: -score[d])  # stable: ties keep first-seen order


def semavg(bm25: list[str], dense: list[str], hyde: list[str], k: int = 60) -> list[str]:
    miss_d, miss_h = len(dense), len(hyde)
    rd, rh = {d: i for i, d in enumerate(dense)}, {d: i for i, d in enumerate(hyde)}
    keys = list(dict.fromkeys(dense + hyde))
    sem = sorted(keys, key=lambda d: (rd.get(d, miss_d) + rh.get(d, miss_h)) / 2)
    return wrrf([bm25, sem], [1.0, 1.0], k)


def fill(bm25: list[str], dense: list[str], hyde: list[str], keep: int = 6, add: int = 2, k: int = 60) -> list[str]:
    base = wrrf([bm25, dense], [1.0, 1.0], k)
    top = base[:keep]
    top += [d for d in hyde if d not in top][:add]
    rest = [d for d in wrrf([bm25, dense, hyde], [1.0, 1.0, 1.0], k) if d not in top]
    return top + rest


def variants(L: dict[str, list[str]], k: int) -> dict[str, list[str]]:
    b, d, h = L["bm25"], L["dense"], L["hyde"]
    out = {f"w={w}": wrrf([b, d, h], [1.0, 1.0, w], k) for w in (1.0, 0.75, 0.5, 0.25, 0.0)}
    out["semavg"] = semavg(b, d, h, k)
    out["fill2"] = fill(b, d, h, k=k)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="hydeweight_runner")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    args = p.parse_args(argv)

    s = settings()
    retriever = _setup(s)
    cache = HydeCache(s)
    docs = retriever.idx.docs
    queries = queries_for(s, args.split)
    lists_path = s.results_dir / "runs" / f"retrieval_{args.split}_hydeweight_lists.jsonl"
    have = {r["query_id"]: r for r in _jsonl(lists_path)}

    rows, parity = [], 0
    for i, q in enumerate(queries, 1):
        if q.query_id not in have:
            r = retriever.search(q.question, mode="hybrid_hyde", hyde_text=cache.get(retriever, q.question))
            rec = {"query_id": q.query_id, "ranked": [docs[j].doc_id for j in r.ranked[:100]],
                   **{name: [docs[j].doc_id for j in lst] for name, lst in r.lists.items()}}
            _append(lists_path, rec)
            have[q.query_id] = rec
            print(f"  [{i}/{len(queries)}] {q.query_id}", flush=True)
        L = have[q.query_id]
        nuggets = [n["relevant"] for n in q.nuggets]
        vs = variants(L, s.rrf_k)
        parity += vs["w=1.0"][:100] == L["ranked"][:100]
        for name, ranked in vs.items():
            rows.append({"query_id": q.query_id, "variant": name, "top20": ranked[:20],
                         **query_metrics(ranked[:100], q.relevant, nuggets, s.context_k)})

    run_path = s.results_dir / "runs" / f"retrieval_{args.split}_hydeweight.jsonl"
    with open(run_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    names = list(dict.fromkeys(x["variant"] for x in rows))
    by = {v: {x["query_id"]: x for x in rows if x["variant"] == v} for v in names}
    ids = sorted(by["w=1.0"])
    report = {"split": args.split, "n_queries": len(ids), "parity_equal_weight": f"{parity}/{len(ids)}",
              "variants": {}, "paired_vs_base": {}}
    for v in names:
        report["variants"][v] = summarize([by[v][q] for q in ids], list(KEYS))
        if v != "w=1.0":
            report["paired_vs_base"][v] = {k: paired_diff([by[v][q][k] for q in ids],
                                                          [by["w=1.0"][q][k] for q in ids]) for k in KEYS}
    _write(s.results_dir / f"retrieval_{args.split}_hydeweight.json", report)
    print("parity", report["parity_equal_weight"])
    print(json.dumps({v: {k: x["mean"] for k, x in report["variants"][v].items()} for v in names}, indent=1))


if __name__ == "__main__":
    main()

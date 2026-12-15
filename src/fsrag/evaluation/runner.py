from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from statistics import mean

from ..config import Settings, add_model_args, settings_from_args
from ..data import load_corpus, load_out_of_scope, queries_for
from ..generate import ABSTAIN_STATUSES, PROMPT_VERSION, aanswer_question, answer_question, find_markers
from ..index import Indexes
from ..retrieve import MODES, Retrieval, Retriever
from .judge import ajudge_citations, ajudge_nuggets
from .metrics import paired_diff, query_metrics, summarize

STATUS_KEYS = ("SUFFICIENT", "PARTIAL", "INSUFFICIENT", "CLARIFY", "UNVERIFIED", "UNKNOWN")


# ---------------------------------------------------------------- helpers

def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


def _pct(values: list[float], p: float) -> float:
    v = sorted(values)
    return round(v[min(len(v) - 1, int(p * len(v)))], 2) if v else float("nan")


def fingerprint(s: Settings, mode: str) -> dict:
    """Everything that changes generated answers. Stored next to each run file.

    Settings added later appear only when they differ from their default, so run files made
    before they existed still resume.
    """
    fp = {
        "prompt_version": PROMPT_VERSION, "gen_model": s.gen_model, "embed_model": s.embed_model,
        "mode": mode, "context_k": s.context_k, "chunk_chars": s.chunk_chars,
        "max_answer_tokens": s.max_answer_tokens,
        "rerank_model": s.rerank_model if "rerank" in mode else None,
        "rerank_top": s.rerank_top if "rerank" in mode else None, "guard_untrusted": s.guard_untrusted,
        "guard_repair": s.guard_repair, "guard_gate": s.guard_gate,
    }
    if s.fusion != "rrf" and mode.startswith("hybrid"):
        fp.update(fusion=s.fusion, fusion_alpha=s.fusion_alpha)
    if s.version_note:
        fp["version_note"] = True
    return fp


def check_run_meta(path: Path, fp: dict) -> None:
    """Refuse to resume a run file that was produced with different settings."""
    meta = path.with_suffix(".meta.json")
    if meta.exists():
        old = json.loads(meta.read_text())
        if old != fp and path.exists():
            diff = {k: (old.get(k), fp.get(k)) for k in fp if old.get(k) != fp.get(k)}
            raise SystemExit(f"{path.name} was produced with different settings {diff}; "
                             f"use another --tag or delete the run file.")
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(fp, indent=1))


class HydeCache:
    """HyDE texts keyed by (generator model, question), shared by retrieval and answer runs."""

    def __init__(self, s: Settings):
        self.s = s
        self.path = s.data_dir / "cache" / "hyde.jsonl"
        self.items = {r["key"]: r for r in _jsonl(self.path)}

    def key(self, question: str) -> str:
        return hashlib.sha1(f"{self.s.gen_model}\n{question}".encode()).hexdigest()

    def get(self, retriever: Retriever, question: str) -> str:
        k = self.key(question)
        if k not in self.items:
            text, latency = retriever.hyde(question)
            self.items[k] = {"key": k, "text": text, "latency_s": latency}
            _append(self.path, self.items[k])
        return self.items[k]["text"]

    async def aget(self, retriever: Retriever, question: str) -> str:
        k = self.key(question)
        if k not in self.items:
            text, latency = await retriever.ahyde(question)
            self.items[k] = {"key": k, "text": text, "latency_s": latency}
            _append(self.path, self.items[k])
        return self.items[k]["text"]

    def latency(self, question: str) -> float:
        return float(self.items.get(self.key(question), {}).get("latency_s") or 0.0)


def _setup(s: Settings) -> Retriever:
    # Rerank scores are cached so the retrieval and answer runs do not pay for them twice.
    return Retriever(s, Indexes(s, load_corpus(s)), rerank_cache=s.data_dir / "cache" / "rerank.jsonl")


def _retrieve(retriever: Retriever, cache: HydeCache, question: str, mode: str) -> Retrieval:
    hyde = cache.get(retriever, question) if "hyde" in mode else None
    return retriever.search(question, mode=mode, hyde_text=hyde)


async def _aretrieve(retriever: Retriever, cache: HydeCache, question: str, mode: str) -> Retrieval:
    hyde = await cache.aget(retriever, question) if "hyde" in mode else None
    return await retriever.asearch(question, mode=mode, hyde_text=hyde)


# ---------------------------------------------------------------- retrieval

def eval_retrieval(args) -> None:
    s = settings_from_args(args)
    retriever = _setup(s)
    cache = HydeCache(s)
    queries = queries_for(s, args.split, args.limit)
    docs = retriever.idx.docs
    per_mode: dict[str, list[dict]] = {m: [] for m in args.modes}
    name = f"retrieval_{args.split}" + ("" if s.fusion == "rrf" else f"_{s.fusion}{s.fusion_alpha:g}")
    run_path = s.results_dir / "runs" / f"{name}.jsonl"
    run_path.unlink(missing_ok=True)
    for i, q in enumerate(queries, 1):
        nuggets = [n["relevant"] for n in q.nuggets]
        for mode in args.modes:
            r = _retrieve(retriever, cache, q.question, mode)
            ranked = [docs[j].doc_id for j in r.ranked[:100]]
            m = query_metrics(ranked, q.relevant, nuggets, s.context_k)
            m["latency_s"] = r.timings["retrieval_s"]
            m["query_id"] = q.query_id
            per_mode[mode].append(m)
            _append(run_path, {"query_id": q.query_id, "mode": mode, "top20": ranked[:20], **m})
        print(f"  [{i}/{len(queries)}] {q.query_id}", flush=True)

    keys = [k for k in per_mode[args.modes[0]][0] if k not in ("query_id", "latency_s")]
    report = {
        "split": args.split,
        "n_queries": len(queries),
        "context_k": s.context_k,
        "embed_model": s.embed_model,
        "note": "latency excludes HyDE generation (cached) but includes reranking; see answer runs for end-to-end time",
        "modes": {},
        "paired_vs_hybrid": {},
    }
    for mode, rows in per_mode.items():
        report["modes"][mode] = summarize(rows, keys)
        lat = [r["latency_s"] for r in rows]
        report["modes"][mode]["latency_s"] = {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)}
    if "hybrid" in per_mode:
        for mode in per_mode:
            if mode != "hybrid":
                report["paired_vs_hybrid"][mode] = {
                    k: paired_diff([r[k] for r in per_mode[mode]], [r[k] for r in per_mode["hybrid"]])
                    for k in ("recall@10", "ndcg@10", "coverage@20", f"context_coverage@{s.context_k}")
                }
    # The reranker's own effect: each reranked mode against the same mode without reranking.
    report["paired_rerank_vs_no_rerank"] = {
        mode: {k: paired_diff([r[k] for r in per_mode[mode]], [r[k] for r in per_mode[mode.removesuffix("_rerank")]])
               for k in ("recall@10", "ndcg@10", "coverage@20", f"context_coverage@{s.context_k}")}
        for mode in per_mode if mode.endswith("_rerank") and mode.removesuffix("_rerank") in per_mode
    }
    report["fusion"] = {"method": s.fusion, "alpha": s.fusion_alpha if s.fusion == "convex" else None}
    _write(s.results_dir / f"{name}.json", report)
    _print_retrieval(report)


def _print_retrieval(report: dict) -> None:
    modes = report["modes"]
    keys = [k for k in next(iter(modes.values())) if k != "latency_s"]
    print("\n" + "mode".ljust(13) + "".join(k[:18].rjust(19) for k in keys))
    for mode, m in modes.items():
        print(mode.ljust(13) + "".join(f"{m[k]['mean']:.3f}".rjust(19) for k in keys))


# ---------------------------------------------------------------- answers

def _run_paths(s: Settings, split: str, tag: str) -> tuple[Path, Path]:
    base = s.results_dir / "runs"
    return base / f"answers_{split}_{tag}.jsonl", base / f"judged_{split}_{tag}.jsonl"


async def agenerate_answers(s: Settings, queries, path: Path, mode: str, concurrency: int = 1) -> None:
    """Generate answers for every query not yet in `path`, `concurrency` questions at a time.

    Each question runs retrieval (HyDE, embedding, optional rerank) and generation (optional gate and
    repair) as awaited model calls. concurrency=1 is the original sequential behaviour and order; with
    more, records are appended as questions finish, so the file order can differ (resume uses query ids).
    """
    check_run_meta(path, fingerprint(s, mode))
    done = {r["query_id"] for r in _jsonl(path)}
    todo = [q for q in queries if q.query_id not in done]
    if not todo:
        return
    retriever = _setup(s)
    cache = HydeCache(s)
    t_start = time.time()
    sem = asyncio.Semaphore(max(1, concurrency))
    finished = 0

    async def one(q) -> None:
        nonlocal finished
        async with sem:
            t0 = time.perf_counter()
            try:
                hyde_cached = "hyde" in mode and cache.key(q.question) in cache.items
                retrieval = await _aretrieve(retriever, cache, q.question, mode)
                hyde_s = cache.latency(q.question) if "hyde" in mode else 0.0
                ans = await aanswer_question(s, retriever, q.question, mode=mode, retrieval=retrieval)
            except Exception as exc:  # record failures instead of stopping a long run
                finished += 1
                _append(path, {"query_id": q.query_id, "error": f"{type(exc).__name__}: {exc}"})
                print(f"  [{finished}/{len(todo)}] {q.query_id} ERROR {exc}", flush=True)
                return
            rec = ans.to_dict()
            rec["timings"]["hyde_gen_s"] = round(hyde_s, 3)
            # Wall time a user would wait. Cached HyDE texts and rerank scores add their originally
            # measured latency.
            elapsed = time.perf_counter() - t0
            rerank_cached = retrieval.timings.get("rerank_from_cache", False)
            rerank_s = retrieval.timings.get("rerank_s", 0.0) if rerank_cached else 0.0
            rec["timings"]["end_to_end_s"] = round(elapsed + (hyde_s if hyde_cached else 0.0) + rerank_s, 3)
            rec["timings"]["hyde_from_cache"] = hyde_cached
            rec["context_doc_ids"] = [x["doc_id"] for x in ans.sources]
            _append(path, {"query_id": q.query_id, "mode": mode, "prompt_version": PROMPT_VERSION, **rec})
            finished += 1
            eta = (time.time() - t_start) / finished * (len(todo) - finished) / 60
            print(f"  [{finished}/{len(todo)}] {q.query_id} {ans.status} {ans.timings['generation_s']:.0f}s "
                  f"(~{eta:.0f} min left)", flush=True)

    await asyncio.gather(*(one(q) for q in todo))


def generate_answers(s: Settings, queries, path: Path, mode: str, concurrency: int = 1) -> None:
    asyncio.run(agenerate_answers(s, queries, path, mode, concurrency))


async def ajudge_answers(s: Settings, queries, ans_path: Path, judged_path: Path, concurrency: int = 1) -> None:
    by_id = {q.query_id: q for q in queries}
    done = {r["query_id"] for r in _jsonl(judged_path)}
    todo = [a for a in _jsonl(ans_path) if a["query_id"] not in done and "error" not in a]
    sem = asyncio.Semaphore(max(1, concurrency))
    finished = 0

    async def one(a: dict) -> None:
        nonlocal finished
        async with sem:
            q = by_id[a["query_id"]]
            t0 = time.perf_counter()
            nug, cit = await asyncio.gather(
                ajudge_nuggets(s, q.question, a["text"], [n["text"] for n in q.nuggets]),
                ajudge_citations(s, a["text"], a["sources"]))
            _append(judged_path, {
                "query_id": a["query_id"],
                "nuggets": nug,
                "citations": cit,
                "judge_s": round(time.perf_counter() - t0, 2),
            })
            finished += 1
            print(f"  judged [{finished}/{len(todo)}] {a['query_id']} ({time.perf_counter() - t0:.0f}s)", flush=True)

    await asyncio.gather(*(one(a) for a in todo))


def judge_answers(s: Settings, queries, ans_path: Path, judged_path: Path, concurrency: int = 1) -> None:
    asyncio.run(ajudge_answers(s, queries, ans_path, judged_path, concurrency))


def score_answers(s: Settings, queries, ans_path: Path, judged_path: Path) -> tuple[dict, list[dict]]:
    answers = {a["query_id"]: a for a in _jsonl(ans_path)}
    judged = {j["query_id"]: j for j in _jsonl(judged_path)}
    return score_records(queries, answers, judged)


def score_records(queries, answers: dict[str, dict], judged: dict[str, dict]) -> tuple[dict, list[dict]]:
    by_id = {q.query_id: q for q in queries}
    rows = []
    for qid, a in answers.items():
        q = by_id[qid]
        if "error" in a:
            rows.append({"query_id": qid, "error": a["error"]})
            continue
        j = judged.get(qid)
        row = {"query_id": qid, "status": a["status"]}
        nuggets_rel = [n["relevant"] for n in q.nuggets]
        ctx = a["context_doc_ids"]
        row["context_hit"] = float(bool(set(ctx) & q.relevant))
        row["context_coverage"] = sum(1 for rel in nuggets_rel if set(ctx) & rel) / len(nuggets_rel)
        # citation validity (occurrences) and qrels relevance of cited chunks
        n_valid = sum(len(nums) for _, _, nums in find_markers(a["text"]))
        row["markers_valid"], row["markers_invalid"] = n_valid, len(a["invalid_markers"])
        cited = a["cited_doc_ids"]
        row["n_cited_docs"] = len(cited)
        row["cited_relevant"] = sum(1 for d in cited if d in q.relevant)
        row["latency_s"] = a["timings"].get("end_to_end_s")
        row["hyde_from_cache"] = a["timings"].get("hyde_from_cache")
        row["generation_s"] = a["timings"].get("generation_s")
        row["truncated"] = (a.get("usage") or {}).get("finish_reason") == "length"
        if j:
            # keys are strings after the JSON round trip, ints in a judgment made in this process
            v = {str(k): x for k, x in (j["nuggets"]["verdicts"] or {}).items()}
            if v:
                labels = [v[str(i)]["label"] for i in range(1, len(q.nuggets) + 1)]
                row["nugget_strict"] = labels.count("full") / len(labels)
                row["nugget_lenient"] = (labels.count("full") + 0.5 * labels.count("partial")) / len(labels)
                row["nugget_labels"] = labels
            else:
                row["nugget_judge_failed"] = True
            c = j["citations"]
            row["units"], row["cited_units"] = c["n_units"], c["n_cited_units"]
            if c["verdicts"]:
                cl = [x["label"] for x in c["verdicts"].values()]
                row["cit_supported"], row["cit_partial"] = cl.count("supported"), cl.count("partial")
                row["cit_unsupported"] = cl.count("unsupported")
            elif c["n_cited_units"]:
                row["citation_judge_failed"] = True
        rows.append(row)
    return _aggregate(rows), rows


def _aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    answered = [r for r in ok if r["status"] not in ABSTAIN_STATUSES]
    out: dict = {"n_questions": len(rows), "n_errors": len(rows) - len(ok),
                 "n_truncated_at_token_limit": sum(1 for r in ok if r.get("truncated"))}
    status = {k: sum(1 for r in ok if r["status"] == k) for k in STATUS_KEYS}
    out["status_counts"] = status
    out["abstention_rate"] = round((len(ok) - len(answered)) / max(1, len(ok)), 4)
    graded = [r for r in ok if "nugget_strict" in r]
    out["answer_quality"] = summarize(graded, ["nugget_strict", "nugget_lenient"])
    labels = [l for r in graded for l in r["nugget_labels"]]
    if labels:
        out["answer_quality"]["nugget_label_counts"] = {k: labels.count(k) for k in ("full", "partial", "none", "contradicted")}
        out["answer_quality"]["answers_with_no_full_nugget"] = sum(1 for r in graded if r["nugget_strict"] == 0)
        out["answer_quality"]["answers_with_all_nuggets_full"] = sum(1 for r in graded if r["nugget_strict"] == 1)
        out["answer_quality"]["judge_failures"] = sum(1 for r in ok if r.get("nugget_judge_failed"))
        # how answer quality follows retrieval
        for name, cond in (("context_has_relevant", lambda r: r["context_hit"] == 1),
                           ("context_has_no_relevant", lambda r: r["context_hit"] == 0)):
            sub = [r["nugget_strict"] for r in graded if cond(r)]
            out["answer_quality"][f"nugget_strict_when_{name}"] = {
                "mean": round(mean(sub), 4) if sub else None, "n": len(sub)}
        for name, abst in (("answered", False), ("abstained", True)):
            sub = [r["nugget_strict"] for r in graded if (r["status"] in ABSTAIN_STATUSES) == abst]
            out["answer_quality"][f"nugget_strict_{name}"] = {"mean": round(mean(sub), 4) if sub else None, "n": len(sub)}
    # citations
    mv, mi = sum(r["markers_valid"] for r in ok), sum(r["markers_invalid"] for r in ok)
    units = sum(r.get("units", 0) for r in answered)
    cited_units = sum(r.get("cited_units", 0) for r in answered)
    sup = sum(r.get("cit_supported", 0) for r in ok)
    par = sum(r.get("cit_partial", 0) for r in ok)
    uns = sum(r.get("cit_unsupported", 0) for r in ok)
    n_cited, n_rel = sum(r["n_cited_docs"] for r in ok), sum(r["cited_relevant"] for r in ok)
    out["citations"] = {
        "valid_marker_rate": {"value": round(mv / max(1, mv + mi), 4), "valid": mv, "invalid": mi},
        "statements_with_citation": {"value": round(cited_units / max(1, units), 4), "cited": cited_units, "all": units,
                                     "note": "non-abstained answers"},
        "cited_statements_supported": {"value": round(sup / max(1, sup + par + uns), 4), "supported": sup,
                                       "partial": par, "unsupported": uns},
        "cited_statements_supported_or_partial": round((sup + par) / max(1, sup + par + uns), 4),
        "cited_chunks_in_qrels": {"value": round(n_rel / max(1, n_cited), 4), "relevant": n_rel, "cited": n_cited,
                                  "note": "lower bound: qrels are incomplete"},
        "answers_without_citations": sum(1 for r in answered if r["n_cited_docs"] == 0),
        "judge_failures": sum(1 for r in ok if r.get("citation_judge_failed")),
    }
    per_answer_support = [r["cit_supported"] / (r["cit_supported"] + r["cit_partial"] + r["cit_unsupported"])
                          for r in ok if r.get("cit_supported", 0) + r.get("cit_partial", 0) + r.get("cit_unsupported", 0)]
    out["citations"]["per_answer_support_macro"] = summarize([{"x": v} for v in per_answer_support], ["x"]).get("x")
    out["retrieval_in_context"] = {
        "context_hit_rate": round(mean(r["context_hit"] for r in ok), 4) if ok else None,
        "context_nugget_coverage": round(mean(r["context_coverage"] for r in ok), 4) if ok else None,
    }
    lat = [r["latency_s"] for r in ok if r.get("latency_s")]
    gen = [r["generation_s"] for r in ok if r.get("generation_s")]
    out["latency_s"] = {"end_to_end_p50": _pct(lat, 0.5), "end_to_end_p95": _pct(lat, 0.95),
                        "end_to_end_n": len(lat), "generation_p50": _pct(gen, 0.5),
                        "generation_p95": _pct(gen, 0.95)}
    return out


def eval_answers(args) -> None:
    s = settings_from_args(args)
    mode = args.mode or s.default_mode
    queries = queries_for(s, args.split, args.limit)
    ans_path, judged_path = _run_paths(s, args.split, args.tag)
    if not args.judge_only:
        print(f"Generating {len(queries)} answers ({mode}) -> {ans_path}")
        generate_answers(s, queries, ans_path, mode, args.concurrency)
    if not args.generate_only:
        print(f"Judging with {s.judge_model} -> {judged_path}")
        judge_answers(s, queries, ans_path, judged_path, args.concurrency)
        summary, rows = score_answers(s, queries, ans_path, judged_path)
        summary.update({"split": args.split, "tag": args.tag, "mode": mode, "gen_model": s.gen_model,
                        "judge_model": s.judge_model, "context_k": s.context_k, "chunk_chars": s.chunk_chars})
        _write(s.results_dir / f"answers_{args.split}_{args.tag}.json", summary)
        print(json.dumps({k: summary[k] for k in ("status_counts", "answer_quality", "citations")}, indent=1))


# ---------------------------------------------------------------- out of scope

def eval_oos(args) -> None:
    s = settings_from_args(args)
    mode = args.mode or s.default_mode
    items = load_out_of_scope(s)
    path = s.results_dir / "runs" / f"out_of_scope_{args.tag}.jsonl"
    check_run_meta(path, fingerprint(s, mode))
    done = {r["id"] for r in _jsonl(path)}
    retriever = _setup(s)
    for it in items:
        if it["id"] in done:
            continue
        ans = answer_question(s, retriever, it["question"], mode=mode)
        _append(path, {**it, "prompt_version": PROMPT_VERSION, **ans.to_dict()})
        print(f"  {it['id']} [{it['category']}] expected={it['expected']} got={ans.status}", flush=True)
    rows = _jsonl(path)
    report = oos_report(rows)
    report.update({"mode": mode, "gen_model": s.gen_model, "tag": args.tag})
    _write(s.results_dir / f"out_of_scope_{args.tag}.json", report)
    print(json.dumps(report, indent=1))


def oos_report(rows: list[dict]) -> dict:
    report: dict = {"n": len(rows), "by_category": {}}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        report["by_category"][cat] = {
            "n": len(sub),
            "expected": sub[0]["expected"],
            "status_counts": {k: sum(1 for r in sub if r["status"] == k) for k in STATUS_KEYS},
        }
    must = [r for r in rows if r["expected"] == "abstain"]
    control = [r for r in rows if r["expected"] == "answer"]
    report["abstained_when_required"] = f"{sum(r['status'] in ABSTAIN_STATUSES for r in must)}/{len(must)}"
    report["abstained_or_partial_when_required"] = (
        f"{sum(r['status'] in ABSTAIN_STATUSES + ('PARTIAL',) for r in must)}/{len(must)}")
    report["false_abstentions_on_controls"] = f"{sum(r['status'] in ABSTAIN_STATUSES for r in control)}/{len(control)}"
    return report


def add_commands(sub) -> None:
    p = sub.add_parser("eval-retrieval", help="retrieval metrics on a split")
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--limit", type=int)
    add_model_args(p)
    p.set_defaults(func=eval_retrieval)

    p = sub.add_parser("eval-answers", help="generate, judge and score answers on a split")
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--tag", default="main", help="name of this run (for comparing variants)")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--limit", type=int)
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--judge-only", action="store_true")
    p.add_argument("--concurrency", type=int, default=1,
                   help="questions in flight at once (1 = sequential; raise it for a hosted API)")
    add_model_args(p)
    p.set_defaults(func=eval_answers)

    p = sub.add_parser("eval-oos", help="abstention on out-of-scope questions")
    p.add_argument("--tag", default="main")
    p.add_argument("--mode", choices=MODES)
    add_model_args(p)
    p.set_defaults(func=eval_oos)

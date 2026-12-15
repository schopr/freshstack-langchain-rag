"""Shared helpers for the code-chunking experiments (all new files; nothing in src/ is modified)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("LLM_API_BASE", "http://localhost:8080/v1")  # host run, not docker

from fsrag.config import settings  # noqa: E402
from fsrag.data import load_corpus, load_queries  # noqa: E402
import importlib.util  # noqa: E402

# fsrag.evaluation/__init__ imports a module that is not in this checkout, so load metrics.py directly.
_spec = importlib.util.spec_from_file_location("fs_metrics", ROOT / "src/fsrag/evaluation/metrics.py")
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
paired_diff, query_metrics, summarize = _m.paired_diff, _m.query_metrics, _m.summarize

OUT = ROOT / "results" / "coderag"
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["recall@10", "recall@50", "ndcg@10", "alpha_ndcg@10", "coverage@20",
        "context_hit@8", "context_coverage@8"]


def dev_queries(s):
    ids = set(json.loads((s.data_dir / "splits_5050.json").read_text())["dev"])
    return sorted((q for q in load_queries(s) if q.query_id in ids), key=lambda q: q.query_id)


def per_query_metrics(queries, lists: dict[str, list[str]]) -> list[dict]:
    rows = []
    for q in queries:
        m = query_metrics(lists[q.query_id], q.relevant, [n["relevant"] for n in q.nuggets], 8)
        m["query_id"] = q.query_id
        rows.append(m)
    return rows


def save_lists(name: str, lists: dict[str, list[str]]) -> None:
    (OUT / f"lists_{name}.json").write_text(json.dumps(lists))


def load_lists(name: str) -> dict[str, list[str]]:
    return json.loads((OUT / f"lists_{name}.json").read_text())


def report(queries, variants: dict[str, dict[str, list[str]]], baseline: str, title: str) -> dict:
    """Summary per variant + paired difference against `baseline` (same queries)."""
    rows = {v: per_query_metrics(queries, l) for v, l in variants.items()}
    out = {"title": title, "n_queries": len(queries), "baseline": baseline, "variants": {}}
    for v, r in rows.items():
        out["variants"][v] = {"summary": summarize(r, KEYS)}
        if v != baseline:
            out["variants"][v]["paired_vs_baseline"] = {
                k: paired_diff([x[k] for x in r], [x[k] for x in rows[baseline]])
                for k in ("recall@10", "recall@50", "ndcg@10", "coverage@20", "context_coverage@8")}
    return out


def print_report(rep: dict) -> None:
    keys = ["recall@10", "recall@50", "ndcg@10", "coverage@20", "context_coverage@8"]
    print(f"\n{rep['title']}  (n={rep['n_queries']}, baseline={rep['baseline']})")
    print("variant".ljust(22) + "".join(k.rjust(20) for k in keys))
    for v, d in rep["variants"].items():
        print(v.ljust(22) + "".join(f"{d['summary'][k]['mean']:.3f}".rjust(20) for k in keys))
        if "paired_vs_baseline" in d:
            print(" ".ljust(22) + "".join(
                f"{d['paired_vs_baseline'][k]['mean']:+.3f} [{d['paired_vs_baseline'][k]['ci95'][0]:+.3f},{d['paired_vs_baseline'][k]['ci95'][1]:+.3f}]".rjust(20)
                for k in keys))

"""Build results/results_table_5050.md: dev and test results for the 50/50 split (answers labelled by Claude, an LLM, in session).

Inputs (missing ones show as "pending"):
  retrieval  results/retrieval_dev.json                  dev, original 61 questions
             results/split5050/retrieval_dev.json        dev, 102 questions (50/50 split)
             results/split5050/retrieval_test.json       test, 101 questions
  answers    results/qualitative_labels_dev.json         hand labels for `main` on the original 61 dev questions
             results/hand_labels_5050.json               hand labels for the other runs:
                                                         {"<tag>": {"<split>": {"<query_id>": "good|partly|wrong"}}}
  python3 scripts/build_results_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODES = ("bm25", "dense", "hybrid", "hybrid_hyde")
METRICS = ("recall@10", "ndcg@10", "alpha_ndcg@10", "coverage@20", "context_hit@8", "context_coverage@8")
SPLIT = json.loads((ROOT / "data" / "splits_5050.json").read_text())
OLD = json.loads((ROOT / "data" / "splits.json").read_text())


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def retrieval_table() -> list[str]:
    runs = [("dev (original 61)", RES / "retrieval_dev.json"), ("dev (102)", RES / "split5050" / "retrieval_dev.json"),
            ("test (101)", RES / "split5050" / "retrieval_test.json")]
    out = ["| Split | Mode | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for name, path in runs:
        r = load(path)
        if r is None:
            out.append(f"| {name} | all | " + " | ".join(["pending"] * len(METRICS)) + " |")
            continue
        for mode in MODES:
            m = r["modes"].get(mode)
            if m:
                cells = [f"{m[k]['mean']:.3f}" if k in m else "n/a" for k in METRICS]
                out.append(f"| {name} | {mode} | " + " | ".join(cells) + " |")
    return out


def labels() -> dict:
    lab = {"main": {"dev": {q: v["hand_label"] for q, v in
                            load(RES / "qualitative_labels_dev.json")["labels"].items()}}}
    extra = load(RES / "hand_labels_5050.json") or {}
    for tag, splits in ((t, v) for t, v in extra.items() if not t.startswith("_")):
        for split, d in splits.items():
            lab.setdefault(tag, {}).setdefault(split, {}).update(d)
    lab.setdefault("runA", {}).setdefault("dev", {})
    for alias in ("runA61", "runA5050"):  # Run A on dev was generated in two parts
        lab["runA"]["dev"].update(lab.pop(alias, {}).get("dev", {}))
    for alias in ("main5050",):
        lab["main"]["dev"].update(lab.pop(alias, {}).get("dev", {}))
    return lab


def rate(d: dict, ids: list[str]) -> str:
    got = [d[q] for q in ids if q in d]
    if len(got) < len(ids):
        return f"pending ({len(got)}/{len(ids)} judged)"
    n, g, p = len(got), got.count("good"), got.count("partly")
    return f"{g/n:.0%} good ({g}/{n}), {(g+p)/n:.0%} usable"


def paired(a: dict, b: dict, ids: list[str]) -> str:
    order = {"wrong": 0, "partly": 1, "good": 2}
    both = [q for q in ids if q in a and q in b]
    if len(both) < len(ids):
        return "pending"
    up = sum(order[a[q]] > order[b[q]] for q in both)
    down = sum(order[a[q]] < order[b[q]] for q in both)
    return f"{up} better / {down} worse / {len(both) - up - down} same"


def answer_table() -> list[str]:
    lab = labels()
    sets = [("dev (original 61)", "dev", OLD["dev"]), ("dev (new 41)", "dev", sorted(set(SPLIT["dev"]) - set(OLD["dev"]))),
            ("dev (102)", "dev", SPLIT["dev"]), ("test (101)", "test", SPLIT["test"])]
    out = ["| Split | main (baseline prompt) | runA (neutral demo + repetition penalty 1.1) | runA vs main, per question |",
           "|---|---|---|---|"]
    for name, split, ids in sets:
        a, m = lab.get("runA", {}).get(split, {}), lab.get("main", {}).get(split, {})
        out.append(f"| {name} | {rate(m, ids)} | {rate(a, ids)} | {paired(a, m, ids)} |")
    return out


def main() -> None:
    lines = ["# Results: dev and test (50/50 split)", "",
             f"Split: dev {len(SPLIT['dev'])} / test {len(SPLIT['test'])} questions (`data/splits_5050.json`; the original "
             f"{len(OLD['dev'])} dev questions stay dev). Pipeline frozen before the test run: BM25 + dense + HyDE, RRF, "
             "8 chunks of 2,000 characters, Qwen3-8B (MLX 4-bit), no reranker. Answers are labelled by Claude (Opus 5.5, an LLM judge, no human check) "
             "against the reference answer (good / partly / wrong; usable = good + partly).", "",
             "## Retrieval (no judge)", "", *retrieval_table(), "",
             "## Answers (LLM-judged by Claude)", "", *answer_table(), ""]
    (RES / "results_table_5050.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

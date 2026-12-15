"""Control for the answer_windows test: same 40 questions, same chunks, a neutral perturbation.

The excerpt is the project's own `best_window`, but with a 1,900-character budget instead of 2,000.
No new selection logic: it only shifts window boundaries, so it measures how much answers move (and
in which direction) when the context text changes slightly. Compare answer_windows with it.

    python experiments/windows/run_control.py --dry     # no server
    python experiments/windows/run_control.py           # needs the model server on :8080
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coderag"))
from common import ROOT, dev_queries, settings  # noqa: E402
from safeio import new_path  # noqa: E402
from fsrag.generate import generate_answer  # noqa: E402
from fsrag.retrieve import best_window  # noqa: E402

OUT = ROOT / "results" / "windows"
CHARS = 1900


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    s = settings()
    qs = {q.query_id: q for q in dev_queries(s)}
    main_rows = {r["query_id"]: r for r in map(json.loads, open(ROOT / "results/runs/answers_dev_main.jsonl"))}
    sample = json.loads((OUT / "sample_ids.json").read_text())["sample"]  # the same 40 as answer_windows
    from fsrag.data import load_corpus
    by_id = {d.doc_id: d for d in load_corpus(s)}

    plan = []
    for qid in sample:
        srcs, nchg = [], 0
        for src in main_rows[qid]["sources"]:
            w = best_window(by_id[src["doc_id"]].text, qs[qid].question, CHARS)
            nchg += w != src["text"]
            srcs.append({**src, "text": w})
        plan.append((qid, srcs, nchg))
    todo = [p for p in plan if p[2] > 0]
    print(f"sample {len(sample)}; questions whose context changes: {len(todo)}; "
          f"chunks changed: {sum(p[2] for p in plan)} of {8 * len(plan)}")
    if args.dry:
        return
    path = new_path(OUT / "answers_dev_ctrl1900.jsonl")
    with open(path, "x") as f:
        for i, (qid, srcs, nchg) in enumerate(todo, 1):
            ans = generate_answer(s, qs[qid].question, srcs)
            f.write(json.dumps({"query_id": qid, "chunks_changed": nchg, **ans.to_dict()}) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {qid} {ans.status} {ans.timings.get('generation_s')}s", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()

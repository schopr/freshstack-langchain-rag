"""answer_windows on the rest of dev (62 questions not in the 40-sample) and on test (101).

Same design as run_windows.py: chunk IDs, order, prompt (v3-oneshot), model and settings are those of
the baseline `main` answers (dev: answers_dev_main.jsonl + answers_dev_main5050.jsonl, which together
cover the 102 dev questions; test: answers_test_main.jsonl). Only the excerpt text changes: the
answer_windows selection at a 2,000-character budget (see run_windows.py).

Resumable: answers already in the output file are skipped. Needs the model server on :8080.

    python experiments/windows/run_windows_all.py --split dev_rest
    python experiments/windows/run_windows_all.py --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "coderag"))
from common import ROOT, settings  # noqa: E402
from run_windows import CHARS, select_window  # noqa: E402
from fsrag.data import load_corpus, load_queries  # noqa: E402
from fsrag.generate import generate_answer  # noqa: E402
from fsrag.retrieve import best_window  # noqa: E402

OUT = ROOT / "results" / "windows"
RUNS = ROOT / "results" / "runs"


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev_rest", "test"), required=True)
    ap.add_argument("--slice", default="", help="START:END over the sorted question ids, to split work across machines")
    args = ap.parse_args()
    s = settings()
    splits = json.loads((ROOT / "data/splits_5050.json").read_text())
    sample40 = set(json.loads((OUT / "sample_ids.json").read_text())["sample"])
    if args.split == "dev_rest":
        base = {r["query_id"]: r for r in read(RUNS / "answers_dev_main.jsonl") + read(RUNS / "answers_dev_main5050.jsonl")}
        ids = sorted(q for q in splits["dev"] if q not in sample40)
    else:
        base = {r["query_id"]: r for r in read(RUNS / "answers_test_main.jsonl")}
        ids = sorted(splits["test"])
    if args.slice:
        a, b = (int(x) for x in args.slice.split(":"))
        ids = ids[a:b]
    assert all(i in base for i in ids), "a baseline answer is missing"
    qs = {q.query_id: q for q in load_queries(s)}
    by_id = {d.doc_id: d for d in load_corpus(s)}

    suffix = "_" + args.slice.replace(":", "-") if args.slice else ""
    path = OUT / f"answers_{args.split}_aw{suffix}.jsonl"
    done = {r["query_id"] for r in read(path)}
    print(f"{args.split}: {len(ids)} questions, {len(done)} already done")
    mism = 0
    with open(path, "a") as f:
        for i, qid in enumerate(ids, 1):
            q, row = qs[qid], base[qid]
            srcs, nchg = [], 0
            for src in row["sources"]:
                d = by_id[src["doc_id"]]
                mism += best_window(d.text, q.question, CHARS) != src["text"]
                w = select_window(q.title, q.body, d.text)
                nchg += w != src["text"]
                srcs.append({**src, "text": w})
            if qid in done:
                continue
            ans = generate_answer(s, q.question, srcs)
            f.write(json.dumps({"query_id": qid, "chunks_changed": nchg, **ans.to_dict()}) + "\n")
            f.flush()
            print(f"[{i}/{len(ids)}] {qid} {ans.status} {ans.timings.get('generation_s')}s changed={nchg}", flush=True)
    print(f"finished {args.split}; baseline excerpts not reproduced by best_window: {mism} (0 expected)")


if __name__ == "__main__":
    main()

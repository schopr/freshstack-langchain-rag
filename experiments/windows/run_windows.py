"""answer_windows test: does a different excerpt window improve answers? (40 dev questions)

Idea from freshstack-langchain/answer_windows.py in zzp13553046106/rag-retrieval-lab (no licence;
re-implemented here, not copied). Instead of the 2,000-character window with the most question-term
hits (fsrag.retrieve.best_window), pick the contiguous run of lines that covers the most *distinct*
question terms, each term weighted by how rare it is inside the chunk (1 / number of lines that
contain it) and doubled when it comes from the question title.

Only the excerpt text changes. Chunk IDs, order, prompt (v3-oneshot), model and settings are those of
run `main` (results/runs/answers_dev_main.jsonl). Window budget stays 2,000 characters (the repo used
1,100), so selection is tested, not length.

Sample: 40 of the 61 dev questions that have hand labels for `main`, random.Random(0), fixed before
running. Generation is deterministic (reruns reproduced main on 18/18), so questions whose windows
come out identical need no new generation: their answer is main's answer.

    python experiments/windows/run_windows.py --dry          # no server: how many windows change
    python experiments/windows/run_windows.py                # needs the model server on :8080
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coderag"))
from common import ROOT, dev_queries, settings  # noqa: E402
from safeio import new_path  # noqa: E402
from fsrag.generate import generate_answer  # noqa: E402
from fsrag.index import tokenize  # noqa: E402
from fsrag.retrieve import best_window  # noqa: E402

OUT = ROOT / "results" / "windows"
OUT.mkdir(parents=True, exist_ok=True)
CHARS = 2000
PIECE = 180
COMMON = set("which when how can does do with using use from this that have want the needs part into "
             "only why because for any not find like what error issue problem code want trying".split())


def pieces_of(text: str) -> list[str]:
    out = []
    for line in text.splitlines(keepends=True):
        while len(line) > PIECE:
            out.append(line[:PIECE])
            line = line[PIECE:]
        if line:
            out.append(line)
    return out


def select_window(title: str, body: str, text: str, chars: int = CHARS) -> str:
    if len(text) <= chars:
        return text
    t_terms = set(tokenize(title)) - COMMON
    wanted = t_terms | (set(tokenize(body)) - COMMON)
    if not wanted:
        return best_window(text, title + "\n" + body, chars)
    ps = pieces_of(text)
    hits = [set(tokenize(p)) & wanted for p in ps]
    freq: dict[str, int] = {}
    for h in hits:
        for t in h:
            freq[t] = freq.get(t, 0) + 1
    best = (-1.0, 0, 1)
    for start in range(len(ps)):
        terms, size, end = set(), 0, start
        while end < len(ps) and (end == start or size + len(ps[end]) <= chars):
            size += len(ps[end])
            terms |= hits[end]
            end += 1
        score = sum((2 if t in t_terms else 1) / freq[t] for t in terms)
        if score > best[0]:
            best = (score, start, end)
    _, a, b = best
    start_char = sum(len(p) for p in ps[:a])
    end_char = sum(len(p) for p in ps[:b])
    prefix = "[...]\n" if start_char > 0 else ""
    suffix = "\n[...]" if end_char < len(text) else ""
    return prefix + "".join(ps[a:b]) + suffix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    s = settings()
    qs = {q.query_id: q for q in dev_queries(s)}
    main_rows = {r["query_id"]: r for r in map(json.loads, open(ROOT / "results/runs/answers_dev_main.jsonl"))}
    labelled = sorted(json.loads((ROOT / "results/qualitative_labels_dev.json").read_text())["labels"])
    labelled = [q for q in labelled if q in main_rows]
    sample = sorted(random.Random(0).sample(labelled, args.n))
    print(f"labelled dev questions with main answers: {len(labelled)}; sample {len(sample)}")

    from fsrag.data import load_corpus
    by_id = {d.doc_id: d for d in load_corpus(s)}

    plan, mismatches = [], 0
    for qid in sample:
        q, row = qs[qid], main_rows[qid]
        new_sources, changed_chunks = [], 0
        for src in row["sources"]:
            d = by_id[src["doc_id"]]
            if best_window(d.text, q.question, CHARS) != src["text"]:
                mismatches += 1  # recorded main excerpt not reproducible -> would confound
            w = select_window(q.title, q.body, d.text)
            changed_chunks += w != src["text"]
            new_sources.append({**src, "text": w})
        plan.append((qid, new_sources, changed_chunks))
    print(f"recorded main excerpts not reproduced by best_window: {mismatches} (must be 0)")
    assert mismatches == 0
    todo = [p for p in plan if p[2] > 0]
    print(f"questions whose context changes: {len(todo)}/{len(plan)}; "
          f"chunks changed: {sum(p[2] for p in plan)} of {8 * len(plan)}")
    (OUT / "sample_ids.json").write_text(json.dumps({"sample": sample, "changed": [p[0] for p in todo]})) \
        if not (OUT / "sample_ids.json").exists() else None
    if args.dry:
        return

    path = new_path(OUT / "answers_dev_aw40.jsonl")
    with open(path, "x") as f:
        for i, (qid, srcs, nchg) in enumerate(todo, 1):
            if qid not in (p[0] for p in todo):
                continue
            ans = generate_answer(s, qs[qid].question, srcs)
            f.write(json.dumps({"query_id": qid, "chunks_changed": nchg, **ans.to_dict()}) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {qid} {ans.status} {ans.timings.get('generation_s')}s", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()

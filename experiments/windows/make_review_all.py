"""Compact review file for hand labelling answer_windows answers (dev rest / test). No model calls.

    python make_review_all.py dev_rest results/windows/answers_dev_rest_aw.jsonl
    python make_review_all.py test results/windows/answers_test_aw_0-70.jsonl results/windows/answers_test_aw_70-101.jsonl

Main's hand label is shown where one exists (original 61 dev, all test). For the 41 newer dev
questions there is no label, so main's answer text is shown too and both get labelled.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coderag"))
from common import ROOT  # noqa: E402
from safeio import write_new  # noqa: E402
from fsrag.data import load_queries  # noqa: E402
from common import settings  # noqa: E402

split, files = sys.argv[1], sys.argv[2:]
s = settings()
qs = {q.query_id: q for q in load_queries(s)}
runs = ROOT / "results/runs"
rd = lambda p: [json.loads(l) for l in open(p)]  # noqa: E731
if split == "dev_rest":
    base = {r["query_id"]: r for r in rd(runs / "answers_dev_main.jsonl") + rd(runs / "answers_dev_main5050.jsonl")}
    old = json.loads((ROOT / "results/qualitative_labels_dev.json").read_text())["labels"]
    labels = {k: v["hand_label"] for k, v in old.items()}
else:
    base = {r["query_id"]: r for r in rd(runs / "answers_test_main.jsonl")}
    labels = json.loads((ROOT / "results/hand_labels_5050.json").read_text())["main"]["test"]
new = sorted((r for f in files for r in rd(f)), key=lambda r: r["query_id"])
cut = lambda t, n: t if len(t) <= n else t[:n] + " [...]"  # noqa: E731
out = [f"# answer_windows vs main, {split}: {len(new)} answers\n"]
for i, r in enumerate(new, 1):
    q, m = qs[r["query_id"]], base[r["query_id"]]
    lab = labels.get(r["query_id"])
    head = f"main label: **{lab}**" if lab else "main label: (none, label both)"
    out += [f"\n---\n## {i}. {r['query_id']} | {head} | status {m['status']} -> {r['status']}",
            f"**Q:** {cut(q.title, 140)}",
            f"**Ref:** {cut(q.answer, 650)}",
            "**Nuggets:** " + " || ".join(cut(n["text"], 150) for n in q.nuggets)]
    if not lab:
        out.append(f"\n**MAIN:**\n{cut(m['text'], 800)}")
    out.append(f"\n**NEW:**\n{cut(r['text'], 900)}")
write_new(ROOT / f"results/windows/review_{split}_aw.md", "\n".join(out) + "\n")

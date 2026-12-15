"""Build a side-by-side review file for hand labelling (main vs answer_windows). No model calls."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coderag"))
from common import ROOT, dev_queries, settings  # noqa: E402
from safeio import write_new  # noqa: E402

s = settings()
qs = {q.query_id: q for q in dev_queries(s)}
main = {r["query_id"]: r for r in map(json.loads, open(ROOT / "results/runs/answers_dev_main.jsonl"))}
labels = json.loads((ROOT / "results/qualitative_labels_dev.json").read_text())["labels"]
src = sys.argv[1]
new = [json.loads(l) for l in open(src)]
lines = [f"# answer_windows vs main: side by side ({len(new)} dev questions)\n"]
for r in new:
    q, m = qs[r["query_id"]], main[r["query_id"]]
    lab = labels[r["query_id"]]
    lines += [f"\n---\n## #{lab['n']} {r['query_id']}  | main hand label: **{lab['hand_label']}** | status main {m['status']} -> new {r['status']}",
              f"**Question (title):** {q.title}",
              f"**Reference answer:** {q.answer[:1200]}",
              "**Nuggets:** " + " || ".join(n["text"][:220] for n in q.nuggets),
              f"\n**MAIN answer:**\n{m['text'][:1800]}",
              f"\n**NEW answer (answer_windows):**\n{r['text'][:1800]}"]
write_new(ROOT / "results/windows/review_aw40.md", "\n".join(lines) + "\n")

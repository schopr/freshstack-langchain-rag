"""Suggestion 3: per-question hit/miss table across retrieval modes, to read failures one by one.

Uses the stored dev runs (results/split5050/runs/retrieval_dev.jsonl, 102 questions) and, when
present, the new lists from this experiment. A mode "hits" a question if any relevant chunk is in
its top 10; "ctx" = any in the top 8 (what the generator sees). Writes a NEW markdown file.
"""
import json
from collections import Counter
from common import *
from safeio import write_new

s = settings()
queries = dev_queries(s)
by_id = {q.query_id: q for q in queries}
lists: dict[str, dict[str, list[str]]] = {}
for line in open(ROOT / "results/split5050/runs/retrieval_dev.jsonl"):
    j = json.loads(line)
    lists.setdefault(j["mode"], {})[j["query_id"]] = j["top20"]       # top 20 only
for name in ("bm25_doc_nopath", "bm25_unit_hdr", "hybrid_hyde_unit_hdr", "hybrid_hyde_doc_nopath"):
    f = OUT / f"lists_{name}.json"
    if f.exists():
        lists["new:" + name] = json.loads(f.read_text())
modes = list(lists)


def hit(q, mode, k):
    return bool(set(lists[mode][q.query_id][:k]) & q.relevant)


def rank_of_first(q, mode):
    for r, d in enumerate(lists[mode][q.query_id], 1):
        if d in q.relevant:
            return r
    return None


L = ["# Per-question retrieval table (dev, 102 questions)", "",
     "`H` = a relevant chunk is in the top 10, `.` = miss. First-hit rank in brackets (top 20 only for stored modes).", ""]
L.append("| query | #rel | " + " | ".join(modes) + " |")
L.append("|---|---|" + "---|" * len(modes))
for q in queries:
    cells = []
    for m in modes:
        r = rank_of_first(q, m)
        cells.append(("H" if hit(q, m, 10) else ".") + (f"[{r}]" if r else ""))
    L.append(f"| {q.query_id} | {len(q.relevant)} | " + " | ".join(cells) + " |")

L += ["", "## Summary", "", "| mode | hit@10 | ctx hit@8 | misses |", "|---|---|---|---|"]
for m in modes:
    h10 = sum(hit(q, m, 10) for q in queries); h8 = sum(hit(q, m, 8) for q in queries)
    L.append(f"| {m} | {h10}/{len(queries)} | {h8}/{len(queries)} | {len(queries) - h10} |")

base = "hybrid_hyde"
L += ["", f"## Where modes disagree with `{base}` (hit@10)", ""]
for m in modes:
    if m == base:
        continue
    gain = [q.query_id for q in queries if hit(q, m, 10) and not hit(q, base, 10)]
    loss = [q.query_id for q in queries if not hit(q, m, 10) and hit(q, base, 10)]
    L.append(f"- **{m}**: gains {len(gain)} {gain}; loses {len(loss)} {loss}")

none = [q.query_id for q in queries if not any(hit(q, m, 10) for m in modes)]
L += ["", f"## Missed by every mode ({len(none)})", ""]
for qid in none:
    q = by_id[qid]
    L.append(f"- {qid}: {q.title.strip()[:110]!r}; relevant e.g. `{sorted(q.relevant)[0] if q.relevant else '-'}`")

only = Counter()
for q in queries:
    hs = [m for m in modes if hit(q, m, 10)]
    if len(hs) == 1:
        only[hs[0]] += 1
L += ["", "## Questions only one mode retrieves", "", ", ".join(f"{m}: {n}" for m, n in only.most_common()) or "none"]
write_new(OUT / "per_question_table.md", "\n".join(L) + "\n")

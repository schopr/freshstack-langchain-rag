"""Context-stage experiments: which 8 chunks does the generator see?

Ideas adapted from freshstack-langchain/ in zzp13553046106/rag-retrieval-lab (no licence, so the
ideas are re-implemented here from scratch, not copied): adjacent passages, rescue slots,
evidence diversification, one-hop documentation links.

Their scripts insert or reorder at ranks 10-50 and score Coverage@20 / Recall@50. Here every arm is
re-targeted at the generator's context: the top P chunks of the baseline are protected and the
remaining 8-P slots are given to each method's candidates. Baseline = hybrid_hyde (BM25 + dense +
HyDE, RRF k=60), read from results/coderag/lists_*.json (it reproduces the stored top-20 on 102/102).

Retrieval only, offline: no model server, no generation, no judge. Dev split only. All settings are
fixed before looking at results; every arm is reported. New files only (safeio no-clobber).

    .venv_coderag/bin/python experiments/ctxstage/run_ctxstage.py
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from statistics import mean
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coderag"))
from common import (ROOT, dev_queries, load_corpus, paired_diff, query_metrics,  # noqa: E402
                    settings, summarize)
from safeio import new_path, write_new  # noqa: E402
from fsrag.index import tokenize  # noqa: E402

OUT = ROOT / "results" / "ctxstage"
OUT.mkdir(parents=True, exist_ok=True)
CTX = 8
KEYS = ["recall@5", "recall@10", "recall@50", "ndcg@10", "coverage@20",
        "context_hit@8", "context_coverage@8"]
PAIRED = ["context_coverage@8", "context_hit@8", "recall@5", "recall@10", "ndcg@10", "coverage@20"]

# ---------------------------------------------------------------------------------------------
# data
s = settings()
docs = load_corpus(s)
by_id = {d.doc_id: d for d in docs}
queries = dev_queries(s)
C = ROOT / "results" / "coderag"
base_lists = json.loads((C / "lists_hybrid_hyde_doc_path.json").read_text())
bm25 = json.loads((C / "lists_bm25_doc_path.json").read_text())
dense = json.loads((C / "lists_dense.json").read_text())
hyde = json.loads((C / "lists_hyde.json").read_text())
assert all(q.query_id in base_lists for q in queries)

# document frequency of every token, for term importance (new cache file, never overwritten)
df_path = OUT / "df_tokens.json"
if df_path.exists():
    df = json.loads(df_path.read_text())
else:
    cnt: Counter = Counter()
    for d in docs:
        cnt.update(set(tokenize(d.text)))
    df = dict(cnt)
    df_path.write_text(json.dumps(df))
N = len(docs)

# file order for adjacency: "<path>_<start>_<end>"
files: dict[str, list[tuple[int, str]]] = defaultdict(list)
for d in docs:
    f = d.doc_id.rsplit("_", 2)
    if len(f) == 3 and f[1].isdigit():
        files[f[0]].append((int(f[1]), d.doc_id))
neighbors: dict[str, list[str]] = {}
for lst in files.values():
    order = [i for _, i in sorted(lst)]
    for k, i in enumerate(order):
        neighbors[i] = [o for o in order[max(0, k - 1):k + 2] if o != i]

# one-hop documentation links between files (markdown links and href=, resolved inside a GitHub repo)
LINK = re.compile(r"\]\(([^)\s]+)\)|href=[\"']([^\"']+)[\"']")
EXT = (".md", ".mdx", ".rst", ".ipynb", ".html", ".py", ".ts")


def gh_key(url: str):
    u = urlsplit(url)
    if u.netloc != "github.com":
        return None
    p = unquote(u.path).strip("/").split("/")
    if len(p) < 5 or p[2] not in ("blob", "tree"):
        return None
    return "/".join((p[0].lower(), p[1].lower(), *p[4:]))


file_chunks: dict[str, list[str]] = defaultdict(list)
key_to_file: dict[str, str] = {}
raw_links: dict[str, set[str]] = defaultdict(set)
for d in docs:
    fid = d.path
    file_chunks[fid].append(d.doc_id)
    key = gh_key(d.url or "")
    if not key:
        continue
    key_to_file[key] = fid
    if "](" not in d.text and "href=" not in d.text:
        continue
    for a, b in LINK.findall(d.text):
        t = urlsplit(a or b)
        if not t.path.endswith(EXT):
            continue
        if t.netloc:
            k = gh_key(t.geturl())
            if k:
                raw_links[fid].add(k)
        elif t.path and not t.path.startswith("/"):
            parts: list[str] = []
            for part in (PurePosixPath(key).parent / unquote(t.path)).parts:
                if part == ".." and len(parts) > 2:
                    parts.pop()
                elif part not in ("..", "."):
                    parts.append(part)
            raw_links[fid].add("/".join(parts))
links = {f: {key_to_file[r] for r in refs if r in key_to_file} for f, refs in raw_links.items()}
print(f"docs {N}, files {len(files)}, link edges {sum(len(v) for v in links.values())}")

COMMON = set("which when how can does do with using use from this that have want the needs part into "
             "only why because for any not find like what error issue problem code want trying".split())
SYM = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Za-z]+_[A-Za-z0-9_]+\b")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ---------------------------------------------------------------------------------------------
# helpers shared by the arms
def splice(base: list[str], prefix_n: int, picks: list[str], keep: int = 100) -> list[str]:
    """base[:prefix_n] + picks + rest of base, with distinct ids. Slots after the prefix are picks."""
    head = base[:prefix_n]
    blocked = set(head)
    chosen = []
    for p in picks:
        if p not in blocked and len(chosen) < CTX - prefix_n:
            chosen.append(p)
            blocked.add(p)
    out = head + chosen + [d for d in base[prefix_n:] if d not in blocked]
    assert len(out) == len(set(out)) and out[:prefix_n] == head
    return out[:keep]


def importance(q) -> dict[str, float]:
    title = set(tokenize(q.title))
    body = set(tokenize(q.body))
    imp = {}
    for t in title | body:
        if t in df and t not in COMMON:
            imp[t] = (1.0 if t in title else 0.25) * math.log1p(N / df[t])
    return imp


# ---------------------------------------------------------------------------------------------
# arms. each returns a full ranking; the first 8 entries are the generator's context.
def arm_adjacent(q, base, prefix_n):
    anchors = base[:CTX]
    anchor_set = set(anchors)
    prior: dict[str, float] = {}
    for pos, a in enumerate(anchors, 1):
        for c in neighbors.get(a, ()):
            if c not in anchor_set:
                prior[c] = max(prior.get(c, 0), 1 / (10 + pos))
    imp = importance(q)
    score = {}
    for c, p in prior.items():
        ov = sum(imp[t] for t in set(tokenize(by_id[c].text)) & imp.keys())
        if ov:
            score[c] = ov * p
    return splice(base, prefix_n, sorted(score, key=lambda x: (-score[x], x)))


def arm_rescue(q, base, prefix_n, max_votes):
    chans = [bm25[q.query_id], dense[q.query_id], hyde[q.query_id]]
    votes = Counter(d for ch in chans for d in ch[:100])
    reserved = set(base[:CTX])
    best = {}
    for ch in chans:
        for pos, d in enumerate(ch[:50], 1):
            if d not in reserved and votes[d] <= max_votes:
                best[d] = min(pos, best.get(d, pos))
    picks = sorted(best, key=lambda d: (best[d], -votes[d], d))
    return splice(base, prefix_n, picks)


def arm_diverse(q, base, prefix_n, weight=0.6, limit=30):
    names = {m.lower() for m in SYM.findall(q.title + "\n" + q.body)}
    title_terms = {w for w in tokenize(q.title) if len(w) >= 4 and w not in COMMON}
    chans = [bm25[q.query_id], dense[q.query_id], hyde[q.query_id]]
    signal = Counter(d for ch in chans for d in ch[:20])
    evidence = {}
    for d in base[:limit]:
        text = by_id[d].text
        words = {w.lower() for w in WORD.findall(text)}
        ev = {f"api:{n}" for n in names & words}
        ev.update(title_terms & set(tokenize(text)))
        evidence[d] = ev
    head = base[:prefix_n]
    upcoming = base[prefix_n:limit]
    covered = set().union(*(evidence[d] for d in head)) if head else set()
    paths = Counter(by_id[d].path for d in head)
    rank = {d: i for i, d in enumerate(base, 1)}
    picks = []
    while len(head) + len(picks) < CTX and upcoming:
        def sc(d):
            nov = sum(2 if v.startswith("api:") else 1 for v in evidence[d] - covered)
            prox = 1 - (rank[d] - prefix_n - 1) / (limit - prefix_n)
            return prox + weight * (min(nov, 5) / 5 + 0.2 * signal[d] - 0.15 * paths[by_id[d].path])
        b = max(upcoming, key=sc)
        upcoming.remove(b)
        picks.append(b)
        covered |= evidence[b]
        paths[by_id[b].path] += 1
    return splice(base, prefix_n, picks)


def arm_linked(q, base, prefix_n, min_count):
    anchor_files = {by_id[d].path for d in base[:CTX]}
    counts: Counter = Counter()
    for f in anchor_files:
        for t in links.get(f, ()):
            if t not in anchor_files:
                counts[t] += 1
    lex = {d: i for i, d in enumerate(bm25[q.query_id])}
    reserved = set(base[:CTX])
    picks = []
    for f in sorted(counts, key=lambda p: (-counts[p], p)):
        if counts[f] < min_count:
            continue
        cands = [d for d in file_chunks[f] if d in lex and d not in reserved]
        if cands:
            picks.append(min(cands, key=lex.__getitem__))
    return splice(base, prefix_n, picks)


def arm_random(q, base, prefix_n, seed):
    rng = random.Random(f"{seed}-{q.query_id}")
    pool = base[CTX:30]
    return splice(base, prefix_n, rng.sample(pool, CTX - prefix_n))


def oracle(q, base, pool):
    """Upper bound only (reads qrels): best 8 chunks of base[:pool] by greedy nugget coverage."""
    nuggets = [n["relevant"] for n in q.nuggets]
    chosen, covered = [], set()
    cand = base[:pool]
    for _ in range(CTX):
        gain = lambda d: sum(1 for j, r in enumerate(nuggets) if j not in covered and d in r)  # noqa: E731
        best = max((d for d in cand if d not in chosen), key=lambda d: (gain(d), d in q.relevant), default=None)
        if best is None:
            break
        chosen.append(best)
        covered |= {j for j, r in enumerate(nuggets) if best in r}
    return chosen + [d for d in base if d not in chosen]


# ---------------------------------------------------------------------------------------------
ARMS = {
    "baseline": lambda q, b: b,
    "adjacent_6_2": lambda q, b: arm_adjacent(q, b, 6),
    "adjacent_4_4": lambda q, b: arm_adjacent(q, b, 4),
    "rescue1_6_2": lambda q, b: arm_rescue(q, b, 6, 1),
    "rescue2_6_2": lambda q, b: arm_rescue(q, b, 6, 2),
    "diverse_6_2": lambda q, b: arm_diverse(q, b, 6),
    "diverse_4_4": lambda q, b: arm_diverse(q, b, 4),
    "linked2_6_2": lambda q, b: arm_linked(q, b, 6, 2),
    "linked1_6_2": lambda q, b: arm_linked(q, b, 6, 1),
}
rankings = {a: {} for a in ARMS}
for q in queries:
    b = base_lists[q.query_id]
    for a, f in ARMS.items():
        rankings[a][q.query_id] = f(q, b)
# random control: mean over 20 seeds, kept as 20 pseudo-arms collapsed per query below
rand_seeds = range(20)
rand_rankings = {sd: {q.query_id: arm_random(q, base_lists[q.query_id], 6, sd) for q in queries} for sd in rand_seeds}
oracles = {f"oracle_pool{p}": {q.query_id: oracle(q, base_lists[q.query_id], p) for q in queries} for p in (30, 100)}


def pq(lists):
    rows = []
    for q in queries:
        m = query_metrics(lists[q.query_id], q.relevant, [n["relevant"] for n in q.nuggets], CTX)
        m["query_id"] = q.query_id
        rows.append(m)
    return rows


rows = {a: pq(l) for a, l in rankings.items()}
rand_rows = [pq(rand_rankings[sd]) for sd in rand_seeds]
rows["random_6_2(mean of 20)"] = [{**{k: mean(r[i][k] for r in rand_rows) for k in KEYS}, "query_id": queries[i].query_id}
                                  for i in range(len(queries))]
for a, l in oracles.items():
    rows[a] = pq(l)

# sanity: the baseline must match the stored dev run for the top 20
stored = {}
for line in open(ROOT / "results/split5050/runs/retrieval_dev.jsonl"):
    j = json.loads(line)
    if j["mode"] == "hybrid_hyde":
        stored[j["query_id"]] = j["top20"]
same = sum(base_lists[q.query_id][:20] == stored[q.query_id] for q in queries)
print(f"baseline reproduces stored top-20: {same}/{len(queries)}")
assert same == len(queries)

# mechanism diagnostics: what went in, what came out of slots 7-8
rel = {q.query_id: q.relevant for q in queries}
diag = {}
for a in ARMS:
    if a == "baseline":
        continue
    changed = ins = ins_rel = out = out_rel = wins = losses = 0
    cc = {r["query_id"]: r["context_coverage@8"] for r in rows[a]}
    cb = {r["query_id"]: r["context_coverage@8"] for r in rows["baseline"]}
    for q in queries:
        new, old = rankings[a][q.query_id][:CTX], base_lists[q.query_id][:CTX]
        if new != old:
            changed += 1
        added, removed = [d for d in new if d not in old], [d for d in old if d not in new]
        ins += len(added)
        ins_rel += sum(d in rel[q.query_id] for d in added)
        out += len(removed)
        out_rel += sum(d in rel[q.query_id] for d in removed)
        wins += cc[q.query_id] > cb[q.query_id] + 1e-9
        losses += cc[q.query_id] < cb[q.query_id] - 1e-9
    diag[a] = {"queries_changed": changed, "chunks_inserted": ins, "inserted_relevant": ins_rel,
               "chunks_removed": out, "removed_relevant": out_rel,
               "coverage_wins": wins, "coverage_losses": losses}

report = {"split": "dev", "n_queries": len(queries), "baseline": "hybrid_hyde", "context_k": CTX,
          "variants": {}, "diagnostics": diag,
          "note": "oracle_* read qrels: ceilings, not methods. random_6_2 = mean of 20 random insertions from ranks 9-30."}
for a, r in rows.items():
    entry = {"summary": summarize(r, KEYS)}
    if a != "baseline":
        entry["paired_vs_baseline"] = {k: paired_diff([x[k] for x in r], [x[k] for x in rows["baseline"]]) for k in PAIRED}
    report["variants"][a] = entry
write_new(OUT / "ctxstage_dev_report.json", json.dumps(report, indent=1))

# console + markdown table
lines = [f"| arm | ctx coverage@8 | Δ vs base [95% CI] | ctx hit@8 Δ | recall@10 Δ | nDCG@10 Δ | wins/losses | inserted rel / removed rel |",
         "|---|---|---|---|---|---|---|---|"]
for a, e in report["variants"].items():
    cov = e["summary"]["context_coverage@8"]["mean"]
    if a == "baseline":
        lines.append(f"| baseline | {cov:.3f} | | | | | | |")
        continue
    p = e["paired_vs_baseline"]
    f = lambda k: f"{p[k]['mean']:+.3f} [{p[k]['ci95'][0]:+.3f}, {p[k]['ci95'][1]:+.3f}]"  # noqa: E731
    d = diag.get(a)
    extra = f"{d['coverage_wins']}/{d['coverage_losses']} | {d['inserted_relevant']}/{d['chunks_inserted']} vs {d['removed_relevant']}/{d['chunks_removed']}" if d else "- | -"
    lines.append(f"| {a} | {cov:.3f} | {f('context_coverage@8')} | {p['context_hit@8']['mean']:+.3f} | "
                 f"{p['recall@10']['mean']:+.3f} | {p['ndcg@10']['mean']:+.3f} | {extra} |")
md = "\n".join(lines)
print(md)
write_new(OUT / "ctxstage_dev_table.md", md + "\n")

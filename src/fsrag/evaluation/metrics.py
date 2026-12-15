"""Retrieval metrics over FreshStack qrels, and bootstrap confidence intervals.

Relevance is binary: a chunk is relevant to a query if any of its nuggets lists it as relevant.
Nugget-aware metrics (alpha-nDCG, coverage) use the per-nugget relevance sets.
"""

from __future__ import annotations

import math
import random
from statistics import mean


def recall_at(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def ndcg_at(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(r + 2) for r, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def coverage_at(ranked: list[str], nuggets: list[set[str]], k: int) -> float:
    """Share of nuggets supported by at least one of the top-k chunks."""
    if not nuggets:
        return 0.0
    top = set(ranked[:k])
    return sum(1 for rel in nuggets if top & rel) / len(nuggets)


def _alpha_dcg(ranked: list[str], nuggets: list[set[str]], k: int, alpha: float) -> float:
    seen = [0] * len(nuggets)
    total = 0.0
    for r, d in enumerate(ranked[:k]):
        gain = 0.0
        for j, rel in enumerate(nuggets):
            if d in rel:
                gain += (1 - alpha) ** seen[j]
                seen[j] += 1
        total += gain / math.log2(r + 2)
    return total


def alpha_ndcg_at(ranked: list[str], nuggets: list[set[str]], k: int, alpha: float = 0.5) -> float:
    """alpha-nDCG with a greedy ideal ranking over all nugget-relevant chunks."""
    pool = set().union(*nuggets) if nuggets else set()
    if not pool:
        return 0.0
    ideal: list[str] = []
    seen = [0] * len(nuggets)
    for _ in range(min(k, len(pool))):
        best, best_gain = None, -1.0
        for d in pool - set(ideal):
            gain = sum((1 - alpha) ** seen[j] for j, rel in enumerate(nuggets) if d in rel)
            if gain > best_gain or (gain == best_gain and best is not None and d < best):
                best, best_gain = d, gain
        ideal.append(best)
        for j, rel in enumerate(nuggets):
            if best in rel:
                seen[j] += 1
    denom = _alpha_dcg(ideal, nuggets, k, alpha)
    return _alpha_dcg(ranked, nuggets, k, alpha) / denom if denom else 0.0


def query_metrics(ranked: list[str], relevant: set[str], nuggets: list[set[str]], context_k: int) -> dict:
    return {
        "recall@5": recall_at(ranked, relevant, 5),
        "recall@10": recall_at(ranked, relevant, 10),
        "recall@50": recall_at(ranked, relevant, 50),
        "ndcg@10": ndcg_at(ranked, relevant, 10),
        "alpha_ndcg@10": alpha_ndcg_at(ranked, nuggets, 10),
        "coverage@20": coverage_at(ranked, nuggets, 20),
        f"context_hit@{context_k}": float(bool(set(ranked[:context_k]) & relevant)),
        f"context_coverage@{context_k}": coverage_at(ranked, nuggets, context_k),
    }


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean over queries."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def summarize(per_query: list[dict], keys: list[str]) -> dict:
    out = {}
    for key in keys:
        vals = [q[key] for q in per_query if q.get(key) is not None]
        if not vals:
            continue
        lo, hi = bootstrap_ci(vals)
        out[key] = {"mean": round(mean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(vals)}
    return out


def paired_diff(a: list[float], b: list[float]) -> dict:
    """Mean of a-b with a bootstrap 95% interval (same queries in both lists)."""
    diffs = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(diffs)
    return {"mean": round(mean(diffs), 4), "ci95": [round(lo, 4), round(hi, 4)]}

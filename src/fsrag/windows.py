"""Overlapping token windows for embedding long documents.

The index embeds only the first 511 tokens of each chunk. This module cuts a document into overlapping
token windows instead, so a document is scored by its best window rather than by its start.

Every window is  path tokens + body tokens[start:start+size] + EOS , the same last-token recipe as the
index, so a window embedding is comparable to an index embedding. Nothing here calls a model: embed the
returned token sequences with whatever embedder you use, then score with `doc_scores` / `rerank`.
"""
from __future__ import annotations

import numpy as np

from .retrieve import rrf


def make_windows(path_ids: list[int], body_ids: list[int], size: int = 512, overlap: int = 64,
                 eos: int | None = None) -> list[list[int]]:
    """Token sequences for one document: `size` body tokens per window, `overlap` shared between neighbours.

    A short body gives a single window. The last window ends at the end of the body.
    """
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    tail = [] if eos is None else [eos]
    out, step = [], size - overlap
    for start in range(0, max(1, len(body_ids)), step):
        out.append(path_ids + body_ids[start:start + size] + tail)
        if start + size >= len(body_ids):
            break
    return out


def doc_scores(window_vecs: np.ndarray, owner: np.ndarray, query_vec: np.ndarray, top: int = 1) -> dict[int, float]:
    """Score each document from its windows: mean of its `top` best cosines (top=1 is the max).

    `window_vecs` is (n_windows, dim), L2-normalised; `owner[i]` is the document id of window i.
    `top=2` was weaker than `top=1` in the experiment.
    """
    sims = window_vecs @ query_vec
    out: dict[int, list[float]] = {}
    for doc, s in zip(owner.tolist(), sims.tolist()):
        out.setdefault(doc, []).append(s)
    return {d: float(np.mean(sorted(v, reverse=True)[:top])) for d, v in out.items()}


def rerank(pool: list[int], bm25: list[int], window_vecs: np.ndarray, owner: np.ndarray,
           query_vec: np.ndarray, hyde_vec: np.ndarray, k: int = 60, top: int = 1) -> list[int]:
    """Re-rank a candidate pool by RRF of BM25 (restricted to the pool), window-max query cosine and window-max HyDE cosine."""
    inpool = set(pool)
    by_query, by_hyde = (doc_scores(window_vecs, owner, v, top) for v in (query_vec, hyde_vec))
    order = lambda sc: sorted(pool, key=lambda d: -sc.get(d, float("-inf")))  # ties keep pool order (stable sort)
    return rrf([[d for d in bm25 if d in inpool], order(by_query), order(by_hyde)], k)

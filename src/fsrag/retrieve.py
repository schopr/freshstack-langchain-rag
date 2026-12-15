"""Hybrid retrieval: BM25 + dense (+ optional HyDE), fused with reciprocal rank fusion,
optionally followed by a cross-encoder style reranker over the top fused candidates."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from dataclasses import dataclass, field

from . import llm
from .config import Settings
from .index import Indexes, tokenize

QUERY_INSTRUCT = (
    "Instruct: Given a developer question about LangChain or a related library, retrieve "
    "documentation or source code passages that help answer it\nQuery: "
)

HYDE_PROMPT = """Write a short, technical passage (about 120 words) that would answer this \
LangChain question as it might appear in the library's documentation or source code. \
Mention the specific classes, functions, parameters and imports that are likely involved. \
Do not add caveats.

Question:
{question}"""

# Same instruction as the query embedding, so both models are asked the same thing.
RERANK_INSTRUCT = (
    "Given a developer question about LangChain or a related library, judge whether the "
    "documentation or source code passage helps answer it"
)

MODES = ("bm25", "dense", "hybrid", "hybrid_hyde", "hybrid_rerank", "hybrid_hyde_rerank")


@dataclass
class Retrieval:
    ranked: list[int]  # corpus positions, best first
    lists: dict[str, list[int]] = field(default_factory=dict)  # per-retriever rankings
    hyde: str = ""
    timings: dict = field(default_factory=dict)
    rerank_scores: list[float] = field(default_factory=list)


def rrf(lists: list[list[int]], k: int = 60) -> list[int]:
    """Equal-weight reciprocal rank fusion; ties keep first-seen order."""
    score: dict[int, float] = {}
    for ranking in lists:
        for rank, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda d: -score[d])


def _minmax(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    return {p: (v - lo) / (hi - lo) if hi > lo else 1.0 for p, v in scores.items()}


def convex(lexical: dict[int, float], semantic: list[dict[int, float]], alpha: float) -> list[int]:
    """Convex score fusion (experiment E3): alpha * lexical + (1 - alpha) * mean semantic score.

    Each list holds scores of its own top candidates and is min-max normalised; a document missing
    from a list scores 0 there. `semantic` is [dense] or [dense, hyde]. Ties: lower position first.
    """
    bm = _minmax(lexical)
    sem = [_minmax(x) for x in semantic]
    keys = set(bm).union(*sem)
    score = {p: alpha * bm.get(p, 0.0) + (1 - alpha) * sum(x.get(p, 0.0) for x in sem) / len(sem)
             for p in keys}
    return sorted(keys, key=lambda p: (-score[p], p))


def _clip(text: str, chars: int = 2000) -> str:
    return text if len(text) <= chars else text[:chars]


class Retriever:
    def __init__(self, s: Settings, idx: Indexes, rerank_cache: Path | None = None):
        self.s, self.idx = s, idx
        self.rerank_cache_path = rerank_cache
        self.rerank_cache: dict[str, dict] = {}
        if rerank_cache and rerank_cache.exists():
            for line in rerank_cache.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rerank_cache[r["key"]] = r

    def rerank_text(self, question: str, pos: int) -> str:
        """What the reranker reads: the path plus the same window the generator will see."""
        doc = self.idx.docs[pos]
        return f"{doc.path}\n{best_window(doc.text, question, self.s.chunk_chars)}"

    async def arerank(self, question: str, positions: list[int]) -> tuple[list[int], dict]:
        """Reorder `positions` by reranker score. Returns (order, info)."""
        ids = [self.idx.docs[i].doc_id for i in positions]
        key = hashlib.sha1(json.dumps([self.s.rerank_model, self.s.chunk_chars, question, ids]).encode()).hexdigest()
        hit = self.rerank_cache.get(key)
        if hit is None:
            t0 = time.perf_counter()
            scores = await llm.arerank(self.s, _clip(question), [self.rerank_text(question, i) for i in positions],
                                       instruction=RERANK_INSTRUCT)
            hit = {"key": key, "scores": scores, "latency_s": round(time.perf_counter() - t0, 3)}
            if self.rerank_cache_path is not None:
                self.rerank_cache[key] = hit
                self.rerank_cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.rerank_cache_path.open("a") as f:
                    f.write(json.dumps(hit) + "\n")
            cached = False
        else:
            cached = True
        order = sorted(range(len(positions)), key=lambda j: -hit["scores"][j])  # stable on ties
        return [positions[j] for j in order], {"rerank_s": hit["latency_s"], "rerank_from_cache": cached,
                                               "scores": [hit["scores"][j] for j in order]}

    def rerank(self, question: str, positions: list[int]) -> tuple[list[int], dict]:
        return llm.run_sync(self.arerank(question, positions))

    async def ahyde(self, question: str) -> tuple[str, float]:
        text, info = await llm.acomplete(
            self.s,
            self.s.gen_model,
            [{"role": "user", "content": HYDE_PROMPT.format(question=_clip(question))}],
            max_tokens=220,
        )
        return text, info["latency_s"]

    def hyde(self, question: str) -> tuple[str, float]:
        return llm.run_sync(self.ahyde(question))

    def search(self, question: str, mode: str = "hybrid_hyde", hyde_text: str | None = None) -> Retrieval:
        """Synchronous wrapper around `asearch`."""
        return llm.run_sync(self.asearch(question, mode, hyde_text))

    async def asearch(self, question: str, mode: str = "hybrid_hyde", hyde_text: str | None = None) -> Retrieval:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        use_rerank = mode.endswith("_rerank")
        mode = mode.removesuffix("_rerank")
        n, out = self.s.candidates, Retrieval(ranked=[])
        scores: dict[str, dict[int, float]] = {}  # per-list scores, for convex fusion
        t0 = time.perf_counter()
        if mode != "dense":
            scores["bm25"] = dict(self.idx.bm25_search(question, n))
            out.lists["bm25"] = list(scores["bm25"])
        out.timings["bm25_s"] = round(time.perf_counter() - t0, 3)
        if mode != "bm25":
            t1 = time.perf_counter()
            vecs_in = [QUERY_INSTRUCT + _clip(question)]
            if mode == "hybrid_hyde":
                if hyde_text is None:
                    hyde_text, out.timings["hyde_gen_s"] = await self.ahyde(question)
                out.hyde = hyde_text
                # The hypothetical answer is embedded as a document, not as a query.
                vecs_in.append(hyde_text)
            vecs = await llm.aembed(self.s, vecs_in)
            scores["dense"] = dict(self.idx.dense_search(vecs[0], n))
            out.lists["dense"] = list(scores["dense"])
            if mode == "hybrid_hyde":
                scores["hyde"] = dict(self.idx.dense_search(vecs[1], n))
                out.lists["hyde"] = list(scores["hyde"])
            out.timings["dense_s"] = round(time.perf_counter() - t1, 3)
        if mode in ("bm25", "dense"):
            out.ranked = out.lists[mode]
        elif self.s.fusion == "convex":
            semantic = [scores["dense"]] + ([scores["hyde"]] if "hyde" in scores else [])
            out.ranked = convex(scores["bm25"], semantic, self.s.fusion_alpha)
        elif self.s.fusion == "rrf":
            out.ranked = rrf(list(out.lists.values()), self.s.rrf_k)
        else:
            raise ValueError(f"FUSION must be 'rrf' or 'convex', not {self.s.fusion!r}")
        if use_rerank:
            top = self.s.rerank_top
            reordered, info = await self.arerank(question, out.ranked[:top])
            out.lists["fused"] = out.ranked
            out.ranked = reordered + out.ranked[top:]
            out.rerank_scores = info.pop("scores")
            out.timings.update(info)
        out.timings["retrieval_s"] = round(time.perf_counter() - t0, 3)
        if use_rerank and out.timings["rerank_from_cache"]:
            out.timings["retrieval_s"] = round(out.timings["retrieval_s"] + out.timings["rerank_s"], 3)
        return out


def best_window(text: str, question: str, chars: int) -> str:
    """Keep the part of a long chunk that best matches the question.

    Chunks have a median of ~3.9k characters and can exceed 20k. Truncating to the first N
    characters can cut the evidence (e.g. a parameter defined late in a file); instead the
    window with the most question-term hits is kept, marked with ellipses.
    """
    if len(text) <= chars:
        return text
    terms = set(tokenize(question))
    step = max(200, chars // 6)
    best_start, best_score = 0, -1
    for start in range(0, len(text) - chars + step, step):
        window = text[start : start + chars]
        score = sum(1 for t in tokenize(window) if t in terms)
        if score > best_score:
            best_start, best_score = start, score
    start = min(best_start, max(0, len(text) - chars))
    snippet = text[start : start + chars]
    prefix = "[...]\n" if start > 0 else ""
    suffix = "\n[...]" if start + chars < len(text) else ""
    return prefix + snippet + suffix

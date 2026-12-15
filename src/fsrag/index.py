"""Sparse (BM25) and dense (embedding) indexes over the corpus chunks."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import bm25s
import numpy as np

from . import llm
from .config import Settings
from .data import Doc

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my no not of on or so such that the their then there these this to was we what when
    where which while who why will with you your""".split()
)
EMBED_SHARD = 2048


def tokenize(text: str) -> list[str]:
    """Code-aware tokens: whole identifiers plus their snake_case/CamelCase parts.

    "RetrievalQA.from_chain_type" -> retrievalqa, retrieval, qa, from_chain_type, from, chain, type
    """
    out: list[str] = []
    for ident in _IDENT.findall(text):
        low = ident.lower()
        parts = [p.lower() for piece in ident.split("_") for p in _CAMEL.findall(piece)]
        if low not in STOPWORDS:
            out.append(low)
        if len(parts) > 1:
            out.extend(p for p in parts if p not in STOPWORDS and len(p) > 1)
    return out


def doc_text(d: Doc) -> str:
    # The source path is a strong topical signal (e.g. ".../vectorstores/chroma.py").
    return f"{d.path}\n{d.text}"


def _paths(s: Settings) -> dict[str, Path]:
    root = s.index_dir
    return {
        "ids": root / "doc_ids.json",
        "bm25": root / "bm25",
        "emb_dir": root / "emb_shards",
        "emb": root / "embeddings.npy",
        "meta": root / "embeddings.json",
    }


def build_bm25(s: Settings, docs: list[Doc]) -> None:
    p = _paths(s)
    p["ids"].parent.mkdir(parents=True, exist_ok=True)
    p["ids"].write_text(json.dumps([d.doc_id for d in docs]))
    t0 = time.time()
    retriever = bm25s.BM25()
    retriever.index([tokenize(doc_text(d)) for d in docs], show_progress=False)
    retriever.save(str(p["bm25"]))
    print(f"BM25 index: {len(docs):,} chunks in {time.time() - t0:.0f}s")


def build_embeddings(s: Settings, docs: list[Doc]) -> None:
    """Embed in shards so an interrupted build resumes instead of restarting."""
    p = _paths(s)
    p["emb_dir"].mkdir(parents=True, exist_ok=True)
    texts = [doc_text(d) for d in docs]
    n_shards = (len(texts) + EMBED_SHARD - 1) // EMBED_SHARD
    t0 = time.time()
    for k in range(n_shards):
        shard = p["emb_dir"] / f"{k:04d}.npy"
        if shard.exists():
            continue
        chunk = texts[k * EMBED_SHARD : (k + 1) * EMBED_SHARD]
        vecs = llm.embed(s, chunk).astype(np.float16)
        assert vecs.shape[0] == len(chunk)
        # Write then rename, so an interrupted write never leaves a shard that looks complete.
        tmp = shard.with_name(shard.stem + ".tmp.npy")
        np.save(tmp, vecs)
        tmp.replace(shard)
        done = k + 1
        rate = (time.time() - t0) / max(1, done)
        print(f"  embeddings shard {done}/{n_shards} (~{rate:.0f}s per shard)", flush=True)
    shards = [np.load(p["emb_dir"] / f"{k:04d}.npy") for k in range(n_shards)]
    for k, arr in enumerate(shards):
        expected = min(EMBED_SHARD, len(texts) - k * EMBED_SHARD)
        if arr.shape[0] != expected or not np.isfinite(arr).all():
            raise RuntimeError(f"embedding shard {k:04d} is damaged; delete it and rerun ingest")
    emb = np.concatenate(shards)
    assert emb.shape[0] == len(docs), "embedding count does not match corpus"
    np.save(p["emb"], emb)
    p["meta"].write_text(json.dumps({"model": s.embed_model, "shape": list(emb.shape)}))
    print(f"Embeddings: {emb.shape} in {time.time() - t0:.0f}s")


class Indexes:
    """Loaded indexes with the corpus, aligned by position."""

    def __init__(self, s: Settings, docs: list[Doc]):
        p = _paths(s)
        ids = json.loads(p["ids"].read_text())
        if ids != [d.doc_id for d in docs]:
            raise RuntimeError("Index does not match the corpus; rerun `ingest`.")
        self.docs = docs
        self.by_id = {d.doc_id: d for d in docs}
        self.bm25 = bm25s.BM25.load(str(p["bm25"]))
        self.emb = np.load(p["emb"]).astype(np.float32) if p["emb"].exists() else None
        if self.emb is not None:
            meta = json.loads(p["meta"].read_text())
            if meta["model"] != s.embed_model:
                raise RuntimeError(
                    f"Embeddings were built with {meta['model']}, but EMBED_MODEL is "
                    f"{s.embed_model}. Rebuild with `ingest --rebuild-embeddings`."
                )

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        idx, scores = self.bm25.retrieve([toks], k=k, show_progress=False)
        return [(int(i), float(sc)) for i, sc in zip(idx[0], scores[0]) if sc > 0]

    def dense_search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.emb @ qvec
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(i), float(sims[i])) for i in top]

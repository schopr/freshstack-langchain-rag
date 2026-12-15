"""All model calls go through LiteLLM, so the provider is a configuration choice."""

from __future__ import annotations

import time

import litellm
import numpy as np

from .config import Settings

litellm.suppress_debug_info = True
litellm.drop_params = True  # ignore parameters a given provider does not support


def _kwargs(s: Settings) -> dict:
    kw = {"timeout": s.timeout, "num_retries": 2}
    if s.api_base:
        kw["api_base"] = s.api_base
    if s.api_key:
        kw["api_key"] = s.api_key
    return kw


def complete(
    s: Settings,
    model: str,
    messages: list[dict],
    max_tokens: int = 800,
    temperature: float = 0.0,
) -> tuple[str, dict]:
    """Return (text, info) where info has latency and token usage."""
    t0 = time.perf_counter()
    resp = litellm.completion(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=0,
        **_kwargs(s),
    )
    usage = getattr(resp, "usage", None)
    info = {
        "latency_s": round(time.perf_counter() - t0, 3),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "finish_reason": resp.choices[0].finish_reason,
    }
    return (resp.choices[0].message.content or "").strip(), info


def rerank(s: Settings, query: str, documents: list[str], instruction: str | None = None) -> list[float]:
    """Relevance scores in the order of `documents`."""
    kw = {"instruction": instruction} if instruction else {}
    resp = litellm.rerank(model=s.rerank_model, query=query, documents=documents,
                          return_documents=False, **kw, **_kwargs(s))
    scores = [0.0] * len(documents)
    for r in resp.results:
        scores[r["index"]] = float(r["relevance_score"])
    return scores


def embed(s: Settings, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """L2-normalised float32 embeddings, one row per text."""
    out = []
    for i in range(0, len(texts), batch_size):
        resp = litellm.embedding(model=s.embed_model, input=texts[i : i + batch_size], **_kwargs(s))
        data = sorted(resp.data, key=lambda d: d["index"])
        out.extend(d["embedding"] for d in data)
    arr = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)

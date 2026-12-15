"""All model calls go through LiteLLM, so the provider is a configuration choice."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Coroutine

import litellm
import numpy as np

from .config import Settings

litellm.suppress_debug_info = True
litellm.drop_params = True  # ignore parameters a given provider does not support


def _kwargs(s: Settings, generator: bool = False) -> dict:
    """Request options. The generator may have its own endpoint and key (GEN_API_BASE / GEN_API_KEY)."""
    kw = {"timeout": s.timeout, "num_retries": 2}
    base = (s.gen_api_base if generator else "") or s.api_base
    key = (s.gen_api_key if generator else "") or s.api_key
    if base:
        kw["api_base"] = base
    if key:
        kw["api_key"] = key
    return kw


_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _background_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _loop_lock:
        if _loop is None or _loop.is_closed():
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="fsrag-async", daemon=True).start()
        return _loop


def run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine to completion from synchronous code. Never call this from `async def`."""
    fut = asyncio.run_coroutine_threadsafe(coro, _background_loop())
    try:
        return fut.result()
    except BaseException:
        fut.cancel()
        raise

async def acomplete(
    s: Settings,
    model: str,
    messages: list[dict],
    max_tokens: int = 800,
    temperature: float = 0.0,
) -> tuple[str, dict]:
    """Return (text, info) where info has latency and token usage."""
    t0 = time.perf_counter()
    resp = await litellm.acompletion(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=0,
        **_kwargs(s, generator=model == s.gen_model),
    )
    usage = getattr(resp, "usage", None)
    info = {
        "latency_s": round(time.perf_counter() - t0, 3),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "finish_reason": resp.choices[0].finish_reason,
    }
    return (resp.choices[0].message.content or "").strip(), info


async def arerank(s: Settings, query: str, documents: list[str], instruction: str | None = None) -> list[float]:
    """Relevance scores in the order of `documents`."""
    kw = {"instruction": instruction} if instruction else {}
    resp = await litellm.arerank(model=s.rerank_model, query=query, documents=documents,
                                 return_documents=False, **kw, **_kwargs(s))
    scores = [0.0] * len(documents)
    for r in resp.results:
        scores[r["index"]] = float(r["relevance_score"])
    return scores


async def aembed(s: Settings, texts: list[str], batch_size: int = 64, concurrency: int = 1) -> np.ndarray:
    """L2-normalised float32 embeddings, one row per text, in input order.

    `concurrency` > 1 sends batches in parallel (useful with a hosted API); order is preserved.
    """
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(batch: list[str]) -> list[list[float]]:
        async with sem:
            resp = await litellm.aembedding(model=s.embed_model, input=batch, **_kwargs(s))
        return [d["embedding"] for d in sorted(resp.data, key=lambda d: d["index"])]

    parts = await asyncio.gather(*(one(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)))
    arr = np.asarray([row for part in parts for row in part], dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def complete(s: Settings, model: str, messages: list[dict], max_tokens: int = 800,
             temperature: float = 0.0) -> tuple[str, dict]:
    return run_sync(acomplete(s, model, messages, max_tokens, temperature))


def rerank(s: Settings, query: str, documents: list[str], instruction: str | None = None) -> list[float]:
    return run_sync(arerank(s, query, documents, instruction))


def embed(s: Settings, texts: list[str], batch_size: int = 64, concurrency: int = 1) -> np.ndarray:
    return run_sync(aembed(s, texts, batch_size, concurrency))

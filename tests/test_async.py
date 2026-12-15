"""Offline tests for the async model calls: no server, no network."""

import argparse
import asyncio
import dataclasses
from types import SimpleNamespace

import pytest

from fsrag import llm
from fsrag.config import Settings, add_model_args, settings_from_args
from fsrag.data import Doc
from fsrag.generate import agenerate_answer, generate_answer
from fsrag.retrieve import Retriever


def _fake_complete(replies):
    """An async stand-in for llm.acomplete that returns scripted replies and records the calls."""
    calls = []

    async def acomplete(s, model, messages, max_tokens=800, temperature=0.0):
        calls.append((model, messages[-1]["content"][:40]))
        await asyncio.sleep(0)
        return replies[len(calls) - 1], {"latency_s": 0.0, "prompt_tokens": 1, "completion_tokens": 1,
                                         "finish_reason": "stop"}

    return acomplete, calls


SOURCES = [{"n": 1, "doc_id": "d1", "text": "Use add_documents with a list.", "path": "a.md"},
           {"n": 2, "doc_id": "d2", "text": "Other text.", "path": "b.md"}]


def test_sync_wrapper_matches_async_result(monkeypatch):
    reply = "EVIDENCE: SUFFICIENT\nPass a list to add_documents [1]."
    f, _ = _fake_complete([reply, reply])
    monkeypatch.setattr(llm, "acomplete", f)
    s = Settings()
    a = asyncio.run(agenerate_answer(s, "how?", SOURCES))
    b = generate_answer(s, "how?", SOURCES)
    assert (a.status, a.text, a.citations) == (b.status, b.text, b.citations)
    assert b.citations == {1: "d1"}


def test_gate_refusal_and_repair_paths_are_awaited(monkeypatch):
    gate_no = '{"decision": "insufficient", "missing_information": [], "reason": "not covered"}'
    f, calls = _fake_complete([gate_no])
    monkeypatch.setattr(llm, "acomplete", f)
    s = dataclasses.replace(Settings(), guard_gate=True)
    ans = asyncio.run(agenerate_answer(s, "q", SOURCES))
    assert ans.status == "INSUFFICIENT" and len(calls) == 1  # refused before generation

    uncited = "EVIDENCE: SUFFICIENT\nJust do it."
    fixed = "EVIDENCE: SUFFICIENT\nPass a list [1]."
    f, calls = _fake_complete([uncited, fixed])
    monkeypatch.setattr(llm, "acomplete", f)
    s = dataclasses.replace(Settings(), guard_repair=True)
    ans = asyncio.run(agenerate_answer(s, "q", SOURCES))
    assert len(calls) == 2 and ans.guard.get("repaired") and ans.status == "SUFFICIENT"


def test_sync_wrapper_works_inside_a_running_loop_thread():
    async def inner():
        return await asyncio.to_thread(llm.run_sync, asyncio.sleep(0, result=7))

    assert asyncio.run(inner()) == 7


def test_asearch_equals_search(monkeypatch):
    docs = [Doc(f"d{i}", f"text {i}", "") for i in range(4)]
    idx = SimpleNamespace(
        docs=docs,
        bm25_search=lambda q, k: [(0, 10.0), (1, 5.0), (2, 0.1)],
        dense_search=lambda v, k: [(2, 0.9), (1, 0.6), (3, 0.1)],
    )

    async def fake_embed(s, texts, batch_size=64, concurrency=1):
        return [[0.0]] * len(texts)

    monkeypatch.setattr(llm, "aembed", fake_embed)
    r = Retriever(Settings(), idx)
    assert asyncio.run(r.asearch("q", mode="hybrid")).ranked == r.search("q", mode="hybrid").ranked


def test_aembed_keeps_order_and_normalises(monkeypatch):
    import litellm

    async def fake(model, input, **kw):  # returns rows out of order, as some servers do
        data = [{"index": i, "embedding": [float(len(t)), 0.0]} for i, t in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))

    monkeypatch.setattr(litellm, "aembedding", fake)
    out = asyncio.run(llm.aembed(Settings(), ["a", "bb", "ccc"], batch_size=2, concurrency=2))
    assert out.shape == (3, 2) and out[:, 0].tolist() == [1.0, 1.0, 1.0] and abs(out[0] @ out[0] - 1) < 1e-6


def test_concurrency_limit_is_respected():
    running = peak = 0

    async def task(sem):
        nonlocal running, peak
        async with sem:
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1

    async def main(n):
        sem = asyncio.Semaphore(n)
        await asyncio.gather(*(task(sem) for _ in range(12)))

    asyncio.run(main(3))
    assert peak == 3


def test_model_and_api_overrides(monkeypatch):
    monkeypatch.setenv("MY_GEN_KEY", "secret-from-env")
    p = argparse.ArgumentParser()
    add_model_args(p)
    a = p.parse_args(["--gen-model", "openai/gpt-4o-mini", "--gen-api-base", "https://api.example.com/v1",
                      "--gen-api-key-env", "MY_GEN_KEY"])
    s = settings_from_args(a)
    assert s.gen_model == "openai/gpt-4o-mini" and s.gen_api_key == "secret-from-env"
    base = Settings()
    assert s.embed_model == base.embed_model and s.api_base == base.api_base  # untouched
    # the generator gets its own endpoint, every other model keeps the shared one
    assert llm._kwargs(s, generator=True)["api_base"] == "https://api.example.com/v1"
    assert llm._kwargs(s, generator=False)["api_base"] == base.api_base
    assert llm._kwargs(s, generator=False)["api_key"] == base.api_key
    with pytest.raises(SystemExit):
        settings_from_args(p.parse_args(["--api-key-env", "NOT_SET_ANYWHERE_123"]))

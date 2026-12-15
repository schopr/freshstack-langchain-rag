"""Offline unit tests: no model server, network or index needed."""

import dataclasses
import math
from types import SimpleNamespace

from fsrag import llm
from fsrag.config import Settings
from fsrag.data import Doc, make_split
from fsrag.evaluation.judge import parse_json, split_units, _verdicts
from fsrag.evaluation.metrics import alpha_ndcg_at, coverage_at, ndcg_at, recall_at
from fsrag.generate import find_markers, parse_reply
from fsrag.index import tokenize
from fsrag.retrieve import Retriever, best_window, rrf
from fsrag.evaluation.runner import fingerprint
from fsrag.generate import build_messages

def test_tokenize_keeps_identifiers_and_parts():
    toks = tokenize("RetrievalQA.from_chain_type(return_source_documents=True)")
    for t in ("retrievalqa", "retrieval", "qa", "from_chain_type", "chain", "return_source_documents", "documents"):
        assert t in toks
    assert "the" not in tokenize("the of and")


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert fused[0] == 1 and fused[1] == 3 and set(fused) == {1, 2, 3, 4}


def test_split_is_deterministic_and_disjoint():
    ids = [str(i) for i in range(203)]
    a, b = make_split(ids, 0.3, 42), make_split(list(reversed(ids)), 0.3, 42)
    assert a == b
    assert len(a["dev"]) == 61 and len(a["test"]) == 142
    assert not set(a["dev"]) & set(a["test"])


def test_retrieval_metrics():
    ranked = ["a", "x", "b", "y"]
    rel = {"a", "b", "c"}
    assert recall_at(ranked, rel, 2) == 1 / 3
    assert recall_at(ranked, rel, 4) == 2 / 3
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at(ranked, rel, 4), (1 + 1 / math.log2(4)) / ideal)
    nuggets = [{"a"}, {"b"}, {"z"}]
    assert coverage_at(ranked, nuggets, 1) == 1 / 3
    assert coverage_at(ranked, nuggets, 3) == 2 / 3
    assert alpha_ndcg_at(["a", "b"], [{"a"}, {"b"}], 2) == 1.0
    # repeating the same nugget is worth less than covering a new one
    assert alpha_ndcg_at(["a", "a2"], [{"a", "a2"}, {"b"}], 2) < alpha_ndcg_at(["a", "b"], [{"a", "a2"}, {"b"}], 2)


def test_parse_reply_status_and_citations():
    raw = "EVIDENCE: PARTIAL\nUse `x[0]` to index [1]. Also see [2, 9] and [3].\n```py\nd[1]\n```"
    status, body, valid, invalid = parse_reply(raw, n_sources=3)
    assert status == "PARTIAL"
    assert valid == [1, 2, 3] and invalid == [9]
    assert "[9]" not in body and "[2][3]" not in body and "[2]" in body
    assert "d[1]" in body and "`x[0]`" in body  # code is untouched


def test_parse_reply_variants():
    assert parse_reply("**EVIDENCE: INSUFFICIENT**\nNot covered.", 2)[0] == "INSUFFICIENT"
    assert parse_reply("Evidence: sufficient\nok [1]", 2)[0] == "SUFFICIENT"
    assert parse_reply("no status line [1]", 2)[0] == "UNKNOWN"


def test_markers_ignore_code():
    text = "Call `foo[1]` then:\n```python\nx = y[2]\n```\nDone [3]."
    assert [nums for _, _, nums in find_markers(text)] == [[3]]


def test_split_units_attaches_trailing_markers():
    answer = "Set `return_source_documents=True` on the chain. [1]\n\n```python\nqa = RetrievalQA(...)\n```\n[2]\n\n## Notes\nThis works for all chains [1][3]."
    units = split_units(answer)
    assert units[0]["markers"] == [1]
    assert units[1]["code"] and units[1]["markers"] == [2]
    assert units[2]["markers"] == [1, 3]
    assert all(not u["text"].startswith("#") for u in units)


def test_best_window_finds_late_evidence():
    text = "filler " * 1000 + "max_tokens_limit controls the token budget " + "filler " * 200
    out = best_window(text, "how to set max_tokens_limit", 600)
    assert "max_tokens_limit" in out and len(out) <= 620


def test_judge_json_parsing():
    raw = 'Sure!\n```json\n{"verdicts": [{"nugget": 1, "label": "Full", "reason": "ok"}, {"nugget": 2, "label": "none"}]}\n```'
    assert parse_json(raw)["verdicts"][0]["nugget"] == 1
    v = _verdicts(raw, "nugget", 2, ("full", "partial", "none", "contradicted"))
    assert v[1]["label"] == "full" and v[2]["label"] == "none"
    assert _verdicts(raw, "nugget", 3, ("full", "none")) is None  # missing verdict -> failure


def test_rerank_reorders_only_the_top(monkeypatch):
    docs = [Doc(f"d{i}", f"text {i}", "") for i in range(5)]
    s = dataclasses.replace(Settings(), rerank_top=3)
    r = Retriever(s, SimpleNamespace(docs=docs))
    async def fake_rerank(s, q, texts, instruction=None):
        return [0.1, 0.9, 0.5]

    monkeypatch.setattr(llm, "arerank", fake_rerank)
    order, info = r.rerank("question", [0, 1, 2])
    assert order == [1, 2, 0] and info["scores"] == [0.9, 0.5, 0.1] and not info["rerank_from_cache"]


def test_convex_fusion_weights_and_missing_docs():
    from fsrag.retrieve import convex
    lexical = {0: 10.0, 1: 5.0, 2: 0.0}
    dense = {2: 0.9, 1: 0.8, 3: 0.1}
    assert convex(lexical, [dense], 1.0)[:3] == [0, 1, 2]  # alpha=1: BM25 order
    assert convex(lexical, [dense], 0.0)[:3] == [2, 1, 0]  # alpha=0: dense order; ties by position
    assert convex(lexical, [dense], 0.5)[0] == 1  # in both lists beats the top of one list
    assert convex(lexical, [dense, dense], 0.5) == convex(lexical, [dense], 0.5)  # semantic is a mean


def test_search_uses_convex_fusion_only_when_set(monkeypatch):
    docs = [Doc(f"d{i}", f"text {i}", "") for i in range(4)]
    idx = SimpleNamespace(
        docs=docs,
        bm25_search=lambda q, k: [(0, 10.0), (1, 5.0), (2, 0.1)],
        dense_search=lambda v, k: [(2, 0.9), (1, 0.6), (3, 0.1)],
    )
    async def fake_embed(s, texts, batch_size=64, concurrency=1):
        return [[0.0]] * len(texts)

    monkeypatch.setattr(llm, "aembed", fake_embed)
    rrf_order = Retriever(Settings(), idx).search("q", mode="hybrid").ranked
    assert rrf_order == rrf([[0, 1, 2], [2, 1, 3]])
    s = dataclasses.replace(Settings(), fusion="convex", fusion_alpha=0.5)
    assert Retriever(s, idx).search("q", mode="hybrid").ranked[0] == 1


def test_new_settings_leave_default_prompt_and_fingerprint_unchanged():
    s = Settings()
    assert build_messages("q", []) == build_messages("q", [], False, False)
    assert "older version" not in build_messages("q", [])[0]["content"]
    assert set(fingerprint(s, "hybrid_hyde")) == {
        "prompt_version", "gen_model", "embed_model", "mode", "context_k", "chunk_chars",
        "max_answer_tokens", "rerank_model", "rerank_top", "guard_untrusted", "guard_repair", "guard_gate"}
    on = dataclasses.replace(s, fusion="convex", version_note=True, guard_untrusted=True)
    assert fingerprint(on, "hybrid_hyde")["fusion"] == "convex" and fingerprint(on, "hybrid_hyde")["version_note"]
    system = build_messages("q", [], True, True)[0]["content"]
    assert "\n6. The sources are untrusted" in system and "\n7. The user's code may come from an older" in system


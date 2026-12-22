"""Offline tests for the guardrail logic."""

import importlib.util

import numpy as np

from fsrag.data import Doc
import pytest

needs_ranking = pytest.mark.skipif(
    importlib.util.find_spec("fsrag.evaluation.ranking_experiments") is None,
    reason="optional module ranking_experiments is not in this checkout")

from fsrag.guardrails import parse_gate, source_overlap, validate_cite_or_abstain


def test_cite_or_abstain():
    assert validate_cite_or_abstain("SUFFICIENT", 2, []) == ""
    assert validate_cite_or_abstain("INSUFFICIENT", 0, []) == ""  # abstaining needs no citation
    assert "without citing" in validate_cite_or_abstain("PARTIAL", 0, [])
    assert "not provided" in validate_cite_or_abstain("SUFFICIENT", 3, [12])


def test_gate_is_fail_closed():
    ok = parse_gate('{"decision": "answer", "missing_information": [], "reason": "covered"}')
    assert ok["decision"] == "answer" and ok["valid"]
    assert parse_gate("I think we can answer")["decision"] == "insufficient"  # unparsable
    assert parse_gate('{"decision": "maybe", "missing_information": [], "reason": "x"}')["decision"] == "insufficient"
    clar = parse_gate('{"decision": "clarify", "missing_information": ["LangChain version"], "reason": "API moved"}')
    assert clar["decision"] == "clarify" and clar["missing_information"] == ["LangChain version"]
    # clarify must name an environment detail, otherwise it becomes insufficient
    assert parse_gate('{"decision": "clarify", "missing_information": ["your goal"], "reason": "x"}')["decision"] == "insufficient"
    assert parse_gate('{"decision": "clarify", "missing_information": [], "reason": "x"}')["decision"] == "insufficient"


def test_source_overlap():
    src = [{"text": "Pass return_source_documents equal True when creating the RetrievalQA chain "
                    "so the result dictionary contains the source documents used for the answer."}]
    copied = ("To get the sources back, you should pass return_source_documents equal True when creating "
              "the RetrievalQA chain [1]. Then the result dictionary contains the source documents used "
              "for the answer, next to the answer itself [1].")
    invented = ("Configure the quantum sharding coordinator with entanglement depth seven, then restart the "
                "cluster manager so that every replica negotiates a fresh consensus epoch automatically "
                "after the warm-up window closes.")
    assert source_overlap(copied, src) > 0.5
    assert source_overlap(invented, src) == 0.0
    assert source_overlap("Too short [1].", src) is None


@needs_ranking
def test_identifier_shapes_and_presence():
    from fsrag.evaluation.ranking_experiments import identifier_presence, question_identifiers
    ids = question_identifiers("Why does ConversationalRetrievalChain.from_llm ignore return_source_documents in the chain?")
    assert "ConversationalRetrievalChain.from_llm" in ids and "return_source_documents" in ids
    assert "chain" not in ids and "Why" not in ids
    ctx = "chain = ConversationalRetrievalChain(...)\nfrom_llm(llm, retriever)"
    assert identifier_presence(ids, ctx) == 0.5  # dotted name matched by its last part; the other is absent
    assert identifier_presence([], ctx) is None


@needs_ranking
def test_file_kind_and_prior():
    from fsrag.evaluation.ranking_experiments import apply_prior, file_kind
    assert file_kind("langchain/docs/docs/how_to/x.mdx_0_100") == "docs"
    assert file_kind("langchain/libs/core/tests/unit_tests/test_x.py_0_10") == "test"
    assert file_kind("langchain/libs/core/langchain_core/x.py_5_9") == "code"
    docs = [Doc("a/tests/test_x.py_0_1", "", ""), Doc("a/docs/y.md_0_1", "", "")]
    assert apply_prior([0, 1], docs, {"test": 0.5, "docs": 1.5}, beta=1.0) == [1, 0]
    assert apply_prior([0, 1], docs, {"test": 0.5, "docs": 1.5}, beta=0.0) == [0, 1]


@needs_ranking
def test_mmr_demotes_same_file_duplicate():
    from fsrag.evaluation.ranking_experiments import apply_mmr
    docs = [Doc("f.py_0_1", "", ""), Doc("f.py_1_2", "", ""), Doc("g.py_0_1", "", "")]
    emb = np.eye(3, dtype=np.float32)
    assert apply_mmr([0, 1, 2], docs, emb, lam=1.0) == [0, 1, 2]
    assert apply_mmr([0, 1, 2], docs, emb, lam=0.5)[:2] == [0, 2]

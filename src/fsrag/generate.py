"""Grounded answer generation with numbered sources, citation mapping and abstention."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from . import llm
from .config import Settings
from .data import Doc
from .guardrails import (
    GATE_PROMPT,
    REPAIR_PROMPT,
    UNTRUSTED_RULE,
    parse_gate,
    source_overlap,
    validate_cite_or_abstain,
)
from .retrieve import Retrieval, Retriever, best_window

ABSTAIN_STATUSES = ("INSUFFICIENT", "CLARIFY")
# Bump when SYSTEM_PROMPT / USER_TEMPLATE / the demo exchange change; stored with every run.
PROMPT_VERSION = "v3-oneshot"

SYSTEM_PROMPT = """You are a technical assistant for LangChain and related libraries \
(LangChain Python/JS, LlamaIndex, OpenAI and Azure samples). Answer using ONLY the numbered \
sources you are given: documentation and source-code excerpts from an October 2024 snapshot.

Rules:
1. Every factual statement and every code example must come from the sources and must end with \
the citation of the source(s) that support it, like [2] or [1][4]. Use only the source numbers \
you were given. Never cite a source for something it does not say.
2. Do not use outside knowledge or guess. If something the user needs is not in the sources, say \
plainly that the sources do not cover it.
3. The first line of your reply must be exactly one of:
EVIDENCE: SUFFICIENT   (the sources contain what is needed to answer the question)
EVIDENCE: PARTIAL      (the sources answer only part; answer that part and state what is missing)
EVIDENCE: INSUFFICIENT (the sources do not contain the answer; say so in one or two sentences \
and mention anything relevant they do contain, with citations. Do not invent a solution.)
4. Be concise and practical: start with the direct answer or fix, then a short code example if \
the sources support it. Match the language (Python or JavaScript) the user is using.
5. Cite sentence by sentence: put the marker at the end of EACH sentence and on the line right \
after EACH code block, not once at the end of the answer."""

# A one-shot demonstration of the citation format. Small models copy a demonstrated format far
# more reliably than a described one. The demo sources are illustrative, not corpus chunks.
DEMO_USER = """Sources:

[1] langchain/docs/docs/how_to/qa_sources.ipynb_0_2100
To return the documents a RetrievalQA chain used, set return_source_documents=True:
qa = RetrievalQA.from_chain_type(llm, retriever=retriever, return_source_documents=True)
result = qa.invoke({"query": question})
result["source_documents"] holds the retrieved Document objects.

[2] langchain/libs/langchain/langchain/chains/retrieval_qa/base.py_0_3000
class BaseRetrievalQA(Chain):
    return_source_documents: bool = False
    \"\"\"Return the source documents or not.\"\"\"

Question:
How can I see which documents RetrievalQA used for its answer? Does it work with streaming?"""

DEMO_ASSISTANT = """EVIDENCE: PARTIAL
Create the chain with `return_source_documents=True`; the flag defaults to `False` [1][2].
```python
qa = RetrievalQA.from_chain_type(llm, retriever=retriever, return_source_documents=True)
result = qa.invoke({"query": question})
docs = result["source_documents"]
```
[1]
The retrieved `Document` objects are then in `result["source_documents"]` [1].
The sources do not say whether this works with streaming."""

USER_TEMPLATE = """Sources:

{sources}

Question:
{question}

Reply format reminder: first line "EVIDENCE: SUFFICIENT", "EVIDENCE: PARTIAL" or \
"EVIDENCE: INSUFFICIENT". Then the answer, with a source marker such as [3] at the end of \
every sentence and on the line after every code block. Do not state anything the sources do \
not support."""

STATUSES = ("SUFFICIENT", "PARTIAL", "INSUFFICIENT")
_STATUS_RE = re.compile(r"^\s*\**\s*EVIDENCE\s*:?\s*\**\s*(SUFFICIENT|PARTIAL|INSUFFICIENT)\b\**", re.I)
_CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
_FENCE_RE = re.compile(r"```.*?(?:```|$)", re.S)
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")


@dataclass
class Answer:
    question: str
    status: str  # SUFFICIENT | PARTIAL | INSUFFICIENT | UNKNOWN (status line missing)
    text: str  # answer body with [n] markers, invalid markers removed
    sources: list[dict]  # context given to the model: {"n", "doc_id", "url", "text"}
    citations: dict[int, str]  # cited marker -> doc_id
    invalid_markers: list[int] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    hyde: str = ""
    raw: str = ""
    guard: dict = field(default_factory=dict)  # guardrail decisions (gate, repair, overlap)

    @property
    def abstained(self) -> bool:
        return self.status in ABSTAIN_STATUSES

    @property
    def cited_doc_ids(self) -> list[str]:
        return [self.citations[n] for n in sorted(self.citations)]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cited_doc_ids"] = self.cited_doc_ids
        d["citations"] = {str(k): v for k, v in self.citations.items()}
        return d


def _mask_code(text: str) -> str:
    """Blank out code so that `x[0]` inside code is not read as a citation."""
    blank = lambda m: re.sub(r"[^\n]", " ", m.group(0))  # noqa: E731
    return _INLINE_CODE_RE.sub(blank, _FENCE_RE.sub(blank, text))


def find_markers(text: str) -> list[tuple[int, int, list[int]]]:
    """(start, end, numbers) for each citation marker outside code."""
    masked = _mask_code(text)
    out = []
    for m in _CITE_RE.finditer(masked):
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        out.append((m.start(), m.end(), nums))
    return out


def parse_reply(raw: str, n_sources: int) -> tuple[str, str, list[int], list[int]]:
    """Return (status, body, valid_numbers, invalid_numbers)."""
    lines = raw.strip().splitlines()
    status, body_lines = "UNKNOWN", lines
    for i, line in enumerate(lines[:3]):
        m = _STATUS_RE.match(line)
        if m:
            status = m.group(1).upper()
            body_lines = lines[:i] + lines[i + 1 :]
            break
    body = "\n".join(body_lines).strip()
    valid: list[int] = []
    invalid: list[int] = []
    pieces, last = [], 0
    for start, end, nums in find_markers(body):
        good = [n for n in nums if 1 <= n <= n_sources]
        invalid.extend(n for n in nums if not 1 <= n <= n_sources)
        valid.extend(good)
        pieces.append(body[last:start])
        pieces.append("".join(f"[{n}]" for n in good))  # normalise [1, 3] -> [1][3]
        last = end
    pieces.append(body[last:])
    body = re.sub(r"[ \t]+\n", "\n", "".join(pieces)).strip()
    return status, body, sorted(set(valid)), invalid


def build_sources(docs: list[Doc], question: str, chars: int) -> list[dict]:
    return [
        {"n": i + 1, "doc_id": d.doc_id, "url": d.url, "text": best_window(d.text, question, chars)}
        for i, d in enumerate(docs)
    ]


def format_sources(sources: list[dict]) -> str:
    return "\n\n".join(f"[{s['n']}] {s['doc_id']}\n{s['text']}" for s in sources)


# Optional rule (VERSION_NOTE=1). FreshStack questions are older than the October 2024 sources, so the
# user's code often names an API differently from the sources (renamed parameter, class or import).
VERSION_RULE = """{n}. The user's code may come from an older version of the library than the sources. \
First fix the user's actual problem in the API they already use; do not rewrite their code to a \
newer API unless the sources show that their API cannot do what they need. When the user's code and \
the sources name the same thing differently (a renamed class, parameter, method or import path), \
add one sentence naming both, for example: "Your code's `modelName` is the older name; the sources \
use `model` [2]." Never claim an old form is deprecated or removed unless a source says so."""


def build_messages(
    question: str, sources: list[dict], untrusted_rule: bool = False, version_rule: bool = False
) -> list[dict]:
    system = SYSTEM_PROMPT + ("\n" + UNTRUSTED_RULE if untrusted_rule else "")
    if version_rule:
        system += "\n" + VERSION_RULE.format(n=7 if untrusted_rule else 6)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": DEMO_USER},
        {"role": "assistant", "content": DEMO_ASSISTANT},
        {"role": "user", "content": USER_TEMPLATE.format(sources=format_sources(sources), question=question)},
    ]


async def arun_gate(s: Settings, question: str, sources: list[dict]) -> tuple[dict, float]:
    """Answerability gate: a separate call that decides answer / clarify / insufficient."""
    messages = [
        {"role": "system", "content": GATE_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{format_sources(sources)}\n\nQuestion:\n{question}"},
    ]
    raw, info = await llm.acomplete(s, s.gen_model, messages, max_tokens=200)
    return {**parse_gate(raw), "raw": raw}, info["latency_s"]


def run_gate(s: Settings, question: str, sources: list[dict]) -> tuple[dict, float]:
    return llm.run_sync(arun_gate(s, question, sources))


def gate_refusal(gate: dict) -> tuple[str, str]:
    if gate["decision"] == "clarify":
        missing = "; ".join(gate["missing_information"])
        return "CLARIFY", f"The answer depends on details the question does not give: {missing}. {gate['reason']}".strip()
    return "INSUFFICIENT", (
        "The knowledge source does not contain enough information to answer this question. "
        + (gate.get("reason") or "")
    ).strip()


async def agenerate_answer(
    s: Settings,
    question: str,
    sources: list[dict],
    timings: dict | None = None,
    hyde: str = "",
    gate: dict | None = None,
) -> Answer:
    """Generate from fixed sources, applying the enabled guardrails.

    `gate` may be passed in (a precomputed gate decision) so experiments can reuse it.
    """
    timings = dict(timings or {})
    t0 = time.perf_counter()
    guard: dict = {}
    if s.guard_gate:
        if gate is None:
            gate, timings["gate_s"] = await arun_gate(s, question, sources)
        guard["gate"] = {k: gate[k] for k in ("decision", "missing_information", "reason", "valid")}
        if gate["decision"] != "answer":
            status, text = gate_refusal(gate)
            timings["total_s"] = round(time.perf_counter() - t0, 3)
            return Answer(question, status, text, sources, {}, timings=timings, hyde=hyde, guard=guard)

    messages = build_messages(question, sources, s.guard_untrusted, s.version_note)
    raw, info = await llm.acomplete(s, s.gen_model, messages, max_tokens=s.max_answer_tokens)
    status, body, valid, invalid = parse_reply(raw, len(sources))
    timings["generation_s"] = info["latency_s"]

    if s.guard_repair:
        reason = validate_cite_or_abstain(status, len(valid), invalid)
        guard["repair_reason"] = reason
        if reason:
            repair = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": REPAIR_PROMPT.format(reason=reason, k=len(sources))},
            ]
            raw2, info2 = await llm.acomplete(s, s.gen_model, repair, max_tokens=s.max_answer_tokens)
            timings["repair_s"] = info2["latency_s"]
            status, body, valid, invalid = parse_reply(raw2, len(sources))
            raw = raw + "\n\n--- repair ---\n" + raw2
            if validate_cite_or_abstain(status, len(valid), invalid):
                status = "UNVERIFIED"  # still uncited after one repair: shown with a warning
            guard["repaired"] = True

    overlap = source_overlap(body, sources)
    guard["overlap"] = overlap
    if s.guard_overlap_min and overlap is not None and overlap < s.guard_overlap_min:
        guard["low_overlap"] = True
    timings["total_s"] = round(time.perf_counter() - t0, 3)
    return Answer(
        question=question,
        status=status,
        text=body,
        sources=sources,
        citations={n: sources[n - 1]["doc_id"] for n in valid},
        invalid_markers=invalid,
        timings=timings,
        usage={k: info[k] for k in ("prompt_tokens", "completion_tokens", "finish_reason")},
        hyde=hyde,
        raw=raw,
        guard=guard,
    )


def generate_answer(
    s: Settings,
    question: str,
    sources: list[dict],
    timings: dict | None = None,
    hyde: str = "",
    gate: dict | None = None,
) -> Answer:
    """Synchronous wrapper around `agenerate_answer` (same arguments, same result)."""
    return llm.run_sync(agenerate_answer(s, question, sources, timings, hyde, gate))


async def aanswer_question(
    s: Settings,
    retriever: Retriever,
    question: str,
    mode: str | None = None,
    retrieval: Retrieval | None = None,
) -> Answer:
    mode = mode or s.default_mode
    t0 = time.perf_counter()
    if retrieval is None:
        retrieval = await retriever.asearch(question, mode=mode)
    docs = [retriever.idx.docs[i] for i in retrieval.ranked[: s.context_k]]
    sources = build_sources(docs, question, s.chunk_chars)
    ans = await agenerate_answer(s, question, sources, timings=retrieval.timings, hyde=retrieval.hyde)
    ans.timings["total_s"] = round(time.perf_counter() - t0, 3)
    return ans


def answer_question(
    s: Settings,
    retriever: Retriever,
    question: str,
    mode: str | None = None,
    retrieval: Retrieval | None = None,
) -> Answer:
    """Synchronous wrapper around `aanswer_question`."""
    return llm.run_sync(aanswer_question(s, retriever, question, mode, retrieval))


STATUS_TEXT = {
    "SUFFICIENT": "Answer supported by the retrieved sources.",
    "PARTIAL": "Partial answer: the knowledge source covers only part of this question.",
    "INSUFFICIENT": "Not enough information: the knowledge source does not contain an answer.",
    "UNKNOWN": "Evidence status not reported by the model; check the citations.",
    "CLARIFY": "Need more details: the answer depends on information the question does not give.",
    "UNVERIFIED": "Warning: this answer does not cite the knowledge source; treat it as unverified.",
}


def render(ans: Answer, show_context: bool = False) -> str:
    lines = [f"[{ans.status}] {STATUS_TEXT[ans.status]}", "", ans.text, ""]
    if ans.guard.get("low_overlap"):
        lines.insert(1, "Warning: little of this answer's wording appears in the cited sources; check them.")
    if ans.citations:
        lines.append("Cited sources:")
        for n in sorted(ans.citations):
            src = ans.sources[n - 1]
            lines.append(f"  [{n}] {src['doc_id']}")
            if src["url"]:
                lines.append(f"       {src['url']}")
    else:
        lines.append("Cited sources: none")
    if ans.invalid_markers:
        lines.append(f"(removed citation markers not in the context: {sorted(set(ans.invalid_markers))})")
    if show_context:
        lines.append("\nRetrieved context (in prompt order):")
        lines.extend(f"  [{src['n']}] {src['doc_id']}" for src in ans.sources)
    t = ans.timings
    lines.append(
        f"\n(retrieval {t.get('retrieval_s', 0):.1f}s incl. HyDE {t.get('hyde_gen_s', 0):.1f}s, "
        f"generation {t.get('generation_s', 0):.1f}s)"
    )
    return "\n".join(lines)

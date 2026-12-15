"""LLM judges for answer quality (nugget coverage) and citation support.

Both judges return JSON. Statements are split from the answer in code, not by the judge, so
the unit being judged is always a literal piece of the answer.
"""

from __future__ import annotations

import json
import re

from .. import llm
from ..config import Settings
from ..generate import find_markers

NUGGET_SYSTEM = """You grade answers to programming questions. You get a question, a \
generated answer, and numbered key facts ("nuggets") taken from an accepted reference answer.

For each nugget decide whether the generated answer conveys it:
- "full": the answer states this fact or an equivalent, specifically enough to be useful.
- "partial": the answer points in the same direction but is vaguer, incomplete or only hints at it.
- "none": the answer does not convey it (including answers that only say information is missing).
- "contradicted": the answer states something incompatible with the nugget.

Judge meaning, not wording; paraphrases and equivalent code count. Ignore citation markers. \
A generic statement that would fit any question is not "full".
Reply with JSON only:
{"verdicts": [{"nugget": 1, "label": "full|partial|none|contradicted", "reason": "<= 20 words"}]}"""

NUGGET_USER = """Question:
{question}

Generated answer:
{answer}

Nuggets:
{nuggets}"""

CITATION_SYSTEM = """You check whether cited sources support statements. You get numbered \
source excerpts and numbered statements from an answer; each statement lists the sources it cites.

For each statement decide, using ONLY the text of the sources it cites:
- "supported": the cited source text states or directly shows what the statement says \
(for code: the API names, parameters and usage appear in the cited source).
- "partial": part of the statement is supported, but some claim or detail is not.
- "unsupported": the cited sources do not support it (topically related is not enough).

Do not use your own knowledge to fill gaps.
Reply with JSON only:
{"verdicts": [{"statement": 1, "label": "supported|partial|unsupported", "reason": "<= 20 words"}]}"""

CITATION_USER = """Sources:

{sources}

Statements:
{statements}"""

NUGGET_LABELS = ("full", "partial", "none", "contradicted")
CITATION_LABELS = ("supported", "partial", "unsupported")


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _verdicts(raw: str, key: str, n: int, labels: tuple[str, ...]) -> dict[int, dict] | None:
    data = parse_json(raw)
    if not isinstance(data, dict) or not isinstance(data.get("verdicts"), list):
        return None
    out: dict[int, dict] = {}
    for v in data["verdicts"]:
        try:
            i = int(v.get(key))
        except (TypeError, ValueError):
            continue
        label = str(v.get("label", "")).strip().lower()
        if 1 <= i <= n and label in labels:
            out[i] = {"label": label, "reason": str(v.get("reason", ""))[:300]}
    return out if len(out) == n else None


async def _aask(s: Settings, system: str, user: str, key: str, n: int, labels) -> tuple[dict | None, str]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    raw = ""
    for attempt in range(2):
        raw, _ = await llm.acomplete(s, s.judge_model, messages, max_tokens=120 + 70 * n)
        verdicts = _verdicts(raw, key, n, labels)
        if verdicts is not None:
            return verdicts, raw
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"Invalid. Reply with JSON only, one verdict for each of the {n} items."},
        ]
    return None, raw


def _ask(s: Settings, system: str, user: str, key: str, n: int, labels) -> tuple[dict | None, str]:
    return llm.run_sync(_aask(s, system, user, key, n, labels))


async def ajudge_nuggets(s: Settings, question: str, answer: str, nuggets: list[str]) -> dict:
    listing = "\n".join(f"{i}. {t}" for i, t in enumerate(nuggets, 1))
    user = NUGGET_USER.format(question=question[:3000], answer=answer or "(empty)", nuggets=listing)
    verdicts, raw = await _aask(s, NUGGET_SYSTEM, user, "nugget", len(nuggets), NUGGET_LABELS)
    return {"verdicts": verdicts, "raw": raw if verdicts is None else ""}


def judge_nuggets(s: Settings, question: str, answer: str, nuggets: list[str]) -> dict:
    return llm.run_sync(ajudge_nuggets(s, question, answer, nuggets))


# ---------------------------------------------------------------- statement units

_FENCE_BLOCK = re.compile(r"```.*?```", re.S)
_ONLY_MARKERS = re.compile(r"^[\s\[\]\d,;.()]*$")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\[(\"'*])")


def split_units(answer: str) -> list[dict]:
    """Split an answer into statements: sentences/bullets, and whole code blocks.

    Each unit is {"text", "markers": [n, ...], "code": bool}. Markers that stand alone right
    after a sentence or a code block ("... done. [2]", "```\n[3]") are attached to that unit.
    """
    units: list[dict] = []

    def add_text(block: str) -> None:
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for sent in _SENT_SPLIT.split(line):
                markers = [n for _, _, nums in find_markers(sent) for n in nums]
                plain = re.sub(r"\[\d{1,2}\]", "", sent).strip(" -*>\t")
                if _ONLY_MARKERS.match(plain or ""):
                    if units and markers:
                        units[-1]["markers"] = sorted(set(units[-1]["markers"] + markers))
                    continue
                if len(plain) < 12:
                    continue
                units.append({"text": sent.strip(), "markers": sorted(set(markers)), "code": False})

    pos = 0
    for m in _FENCE_BLOCK.finditer(answer):
        add_text(answer[pos : m.start()])
        units.append({"text": m.group(0), "markers": [], "code": True})
        pos = m.end()
    add_text(answer[pos:])
    return units


async def ajudge_citations(s: Settings, answer: str, sources: list[dict]) -> dict:
    """Judge every cited statement against the text of the sources it cites."""
    units = split_units(answer)
    cited = [u for u in units if u["markers"]]
    result = {
        "n_units": len(units),
        "n_cited_units": len(cited),
        "n_code_units": sum(u["code"] for u in units),
        "units": units,
        "verdicts": {},
        "raw": "",
    }
    if not cited:
        return result
    used = sorted({n for u in cited for n in u["markers"]})
    src_text = "\n\n".join(f"[{n}] {sources[n - 1]['doc_id']}\n{sources[n - 1]['text']}" for n in used)
    listing = "\n".join(
        f"{i}. (cites {', '.join(f'[{n}]' for n in u['markers'])}) {u['text']}" for i, u in enumerate(cited, 1)
    )
    verdicts, raw = await _aask(
        s, CITATION_SYSTEM, CITATION_USER.format(sources=src_text, statements=listing),
        "statement", len(cited), CITATION_LABELS,
    )
    result["verdicts"] = verdicts
    result["raw"] = raw if verdicts is None else ""
    return result


def judge_citations(s: Settings, answer: str, sources: list[dict]) -> dict:
    return llm.run_sync(ajudge_citations(s, answer, sources))

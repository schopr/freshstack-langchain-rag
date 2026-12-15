"""Structure-aware units inside a FreshStack chunk (suggestion 1).

FreshStack chunk IDs are fixed (the relevance judgments name them), so units are *sub-chunks*:
a document is scored by its best unit and the ranking is still over original doc_ids.
Chunks are fragments of files, so a real parser would choke on many of them; the splitters
here are line/regex based and tolerate fragments.

Each unit = (header, body). The header carries what the fragment alone often lacks:
path, enclosing class and symbol name (code) or the heading trail (markdown).
"""
from __future__ import annotations

import re

MAX_UNIT = 1800   # chars, about 450 tokens: fits the 512-token embedding limit
MIN_UNIT = 200    # shorter units are merged into the next one

_PY_DEF = re.compile(r"^(?P<ind> {0,4})(?:async\s+def|def|class)\s+(?P<name>\w+)")
_PY_DECO = re.compile(r"^ {0,4}@")
_MD_HEAD = re.compile(r"^(#{1,4})\s+(.*\S)")
_NB_CELL = re.compile(r'\n\s*\{\s*\n\s*"cell_type":\s*"(\w+)"')


def _pieces(text: str, limit: int = MAX_UNIT) -> list[str]:
    """Cut an over-long body at line boundaries."""
    if len(text) <= limit:
        return [text]
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:                      # minified JSON / very long lines
            if cur:
                out.append(cur); cur = ""
            out.append(line[:limit]); line = line[limit:]
        if len(cur) + len(line) > limit and cur:
            out.append(cur); cur = ""
        cur += line
    if cur:
        out.append(cur)
    return out


def _split_python(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines(keepends=True)
    starts: list[tuple[int, str]] = []          # (line index, header)
    cls = ""
    for i, line in enumerate(lines):
        m = _PY_DEF.match(line)
        if not m:
            continue
        if i > 0 and _PY_DECO.match(lines[i - 1]):  # decorators stay with their def
            continue
        ind, name = len(m["ind"]), m["name"]
        is_class = line.lstrip().startswith("class ")
        if ind == 0:
            cls = name if is_class else ""
            header = name
        else:
            header = f"{cls}.{name}" if cls else name
        j = i
        while j > 0 and _PY_DECO.match(lines[j - 1]):
            j -= 1
        starts.append((j, header))
    if not starts:
        return [("", text)]
    units = []
    if starts[0][0] > 0:
        units.append(("", "".join(lines[: starts[0][0]])))   # imports / fragment start
    for n, (i, header) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        units.append((header, "".join(lines[i:end])))
    return units


def _split_markdown(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines(keepends=True)
    units, trail, cur, cur_h = [], [], [], ""
    for line in lines:
        m = _MD_HEAD.match(line)
        if m:
            if cur:
                units.append((cur_h, "".join(cur)))
            level = len(m.group(1))
            trail = trail[: level - 1] + [m.group(2)]
            cur_h, cur = " > ".join(trail), [line]
        else:
            cur.append(line)
    if cur:
        units.append((cur_h, "".join(cur)))
    return units


def _split_notebook(text: str) -> list[tuple[str, str]]:
    cuts = [m.start() for m in _NB_CELL.finditer(text)]
    if not cuts:
        return [("", text)]
    kinds = [m.group(1) for m in _NB_CELL.finditer(text)]
    bounds = [0] + cuts + [len(text)]
    units = [("notebook preamble", text[bounds[0]:bounds[1]])]
    for k, kind in enumerate(kinds):
        units.append((f"{kind} cell", text[bounds[k + 1]:bounds[k + 2]]))
    return units


def split_units(path: str, text: str) -> list[tuple[str, str]]:
    """Return [(header, body)], bodies <= MAX_UNIT, tiny units merged forward."""
    ext = path.rsplit(".", 1)[-1].lower()
    if ext == "py":
        raw = _split_python(text)
    elif ext in ("md", "mdx", "rst"):
        raw = _split_markdown(text)
    elif ext == "ipynb":
        raw = _split_notebook(text)
    else:
        raw = [("", text)]
    merged: list[tuple[str, str]] = []
    carry_h, carry = "", ""
    for h, b in raw:
        if carry:
            h, b = carry_h or h, carry + b
            carry_h, carry = "", ""
        if len(b) < MIN_UNIT:
            carry_h, carry = h, b
        else:
            merged.append((h, b))
    if carry:
        merged.append((carry_h, carry)) if not merged else merged.__setitem__(
            -1, (merged[-1][0], merged[-1][1] + carry))
    out = []
    for h, b in merged or [("", text)]:
        out.extend((h, p) for p in _pieces(b))
    return out

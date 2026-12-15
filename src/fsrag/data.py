"""FreshStack LangChain corpus, queries, judgments and the dev/test split."""

from __future__ import annotations

import ast
import json
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from datasets import load_dataset

from .config import Settings

CORPUS = ("freshstack/corpus-oct-2024", "langchain", "train")
QUERIES = ("freshstack/queries-oct-2024", "langchain", "test")


@dataclass
class Doc:
    doc_id: str
    text: str
    url: str

    @property
    def path(self) -> str:
        # doc ids look like "<repo>/<path>_<start>_<end>"
        return self.doc_id.rsplit("_", 2)[0]


@dataclass
class Query:
    query_id: str
    title: str
    body: str
    answer: str  # reference answer: evaluation only
    nuggets: list[dict]  # [{"id", "text", "relevant": set[str]}]: evaluation only

    @property
    def question(self) -> str:
        return f"{self.title.strip()}\n\n{self.body.strip()}"

    @property
    def relevant(self) -> set[str]:
        return set().union(*(n["relevant"] for n in self.nuggets)) if self.nuggets else set()


def _load(spec, s: Settings):
    name, config, split = spec
    return load_dataset(name, config, split=split, cache_dir=str(s.data_dir / "hf"))


def _url(meta) -> str:
    if isinstance(meta, str):
        try:
            meta = ast.literal_eval(meta)
        except (ValueError, SyntaxError):
            return ""
    return (meta or {}).get("url", "")


@lru_cache(maxsize=1)
def _corpus_cached(data_dir: str) -> tuple[Doc, ...]:
    s = Settings(data_dir=Path(data_dir))
    rows = _load(CORPUS, s)
    docs: dict[str, Doc] = {}
    for doc_id, text, meta in zip(rows["_id"], rows["text"], rows["metadata"]):
        if doc_id in docs:
            # 9 ids repeat. Identical rows collapse; differing text is kept, not dropped.
            if text.strip() and text.strip() not in docs[doc_id].text:
                docs[doc_id].text += "\n\n" + text
            continue
        docs[doc_id] = Doc(doc_id, text, _url(meta))
    return tuple(docs.values())


def load_corpus(s: Settings) -> list[Doc]:
    return list(_corpus_cached(str(s.data_dir)))


def load_queries(s: Settings) -> list[Query]:
    out = []
    for r in _load(QUERIES, s):
        nuggets = [
            {"id": n["_id"], "text": n["text"], "relevant": set(n["relevant_corpus_ids"] or [])}
            for n in r["nuggets"]
        ]
        out.append(Query(r["query_id"], r["query_title"], r["query_text"], r["answer_text"], nuggets))
    return out


def make_split(query_ids: list[str], dev_fraction: float, seed: int) -> dict[str, list[str]]:
    ids = sorted(query_ids)
    random.Random(seed).shuffle(ids)
    n_dev = math.ceil(len(ids) * dev_fraction)
    return {"dev": sorted(ids[:n_dev]), "test": sorted(ids[n_dev:])}


def split_path(s: Settings) -> Path:
    return s.data_dir / "splits.json"


def write_split(s: Settings, queries: list[Query]) -> dict:
    path = split_path(s)
    if path.exists():
        return json.loads(path.read_text())
    split = make_split([q.query_id for q in queries], s.dev_fraction, s.split_seed)
    split["_how"] = (
        f"sorted query ids, random.Random({s.split_seed}).shuffle, "
        f"first ceil({s.dev_fraction:.0%}) -> dev, rest -> test"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1))
    return split


def queries_for(s: Settings, split: str, limit: int | None = None) -> list[Query]:
    ids = set(json.loads(split_path(s).read_text())[split])
    qs = [q for q in load_queries(s) if q.query_id in ids]
    qs.sort(key=lambda q: q.query_id)
    return qs[:limit] if limit else qs


def load_out_of_scope(s: Settings) -> list[dict]:
    path = s.data_dir / "out_of_scope.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

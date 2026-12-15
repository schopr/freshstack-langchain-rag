"""Command-line interface: ingest, ask, chat and evaluation commands."""

from __future__ import annotations

import argparse
import json
import shutil
import sys

from .config import add_model_args, settings_from_args
from .data import load_corpus, load_queries, write_split
from .evaluation import add_commands
from .generate import answer_question, render
from .index import Indexes, _paths, build_bm25, build_embeddings
from .retrieve import MODES, Retriever


def _assistant(s):
    return Retriever(s, Indexes(s, load_corpus(s)))


def cmd_ingest(args) -> None:
    s = settings_from_args(args)
    docs = load_corpus(s)
    print(f"Corpus: {len(docs):,} unique chunks")
    split = write_split(s, load_queries(s))
    print(f"Split: {len(split['dev'])} dev / {len(split['test'])} test queries -> data/splits.json")
    if args.rebuild_embeddings:
        p = _paths(s)
        shutil.rmtree(p["emb_dir"], ignore_errors=True)
        p["emb"].unlink(missing_ok=True)
    build_bm25(s, docs)
    if not args.bm25_only:
        build_embeddings(s, docs)


def cmd_ask(args) -> None:
    s = settings_from_args(args)
    ans = answer_question(s, _assistant(s), args.question, mode=args.mode)
    print(json.dumps(ans.to_dict(), indent=1) if args.json else render(ans, args.show_context))


def cmd_chat(args) -> None:
    s = settings_from_args(args)
    print("Loading indexes...", flush=True)
    retriever = _assistant(s)
    print(
        "LangChain knowledge assistant. Answers come only from the FreshStack corpus "
        "(October 2024 snapshot).\nType a question; finish multi-line input with an empty line. "
        "Commands: /context (toggle retrieved list), /quit."
    )
    show_context = False
    while True:
        lines: list[str] = []
        try:
            first = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if first.strip() in ("/quit", "/exit", "/bye"):
            return
        if first.strip() == "/context":
            show_context = not show_context
            print(f"Retrieved context list {'on' if show_context else 'off'}.")
            continue
        lines.append(first)
        # Allow pasted multi-line questions (tracebacks, code): read until an empty line.
        while first.strip():
            try:
                first = input("... ")
            except EOFError:
                break
            lines.append(first)
        question = "\n".join(lines).strip()
        if not question:
            continue
        print("Searching and generating (local models, ~20-40 s)...", flush=True)
        try:
            print("\n" + render(answer_question(s, retriever, question, mode=args.mode), show_context))
        except Exception as exc:  # keep the session alive on model/server errors
            print(f"Error: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fsrag", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="download data, write the split, build indexes")
    p.add_argument("--bm25-only", action="store_true")
    p.add_argument("--rebuild-embeddings", action="store_true")
    add_model_args(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--mode", choices=MODES, default=None)
    p.add_argument("--show-context", action="store_true")
    p.add_argument("--json", action="store_true")
    add_model_args(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive question answering")
    p.add_argument("--mode", choices=MODES, default=None)
    add_model_args(p)
    p.set_defaults(func=cmd_chat)

    add_commands(sub)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

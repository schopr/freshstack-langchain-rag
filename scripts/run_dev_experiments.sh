#!/usr/bin/env bash
# Development-set experiments, in order. Each step resumes if interrupted.
# Requires the host model server (host/model_server.py) and a finished `ingest`.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { docker compose run --rm -T app "$@"; }

run eval-retrieval --split dev                 # bm25 / dense / hybrid / hybrid_hyde, with and without rerank
run eval-ranking --split dev --mode hybrid_hyde          # E1-E3 (sweet-search ideas), no generation
run eval-ranking --split dev --mode hybrid_hyde_rerank
run eval-answers --split dev --tag main        # baseline answers + judge (hybrid_hyde)
run eval-oos --tag main                        # out-of-scope abstention, baseline
run eval-sufficiency --split dev               # E4 no-LLM sufficiency check
run eval-answers --split dev --tag rerank --mode hybrid_hyde_rerank   # end-to-end effect of reranking
run eval-guardrails --split dev --base-tag main
run eval-injection --split dev --base-tag main --n 15
run eval-sufficiency --split dev               # again, now with the LLM gate (G3) to compare against

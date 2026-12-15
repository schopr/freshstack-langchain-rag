#!/usr/bin/env bash
# The single test-split run (142 questions), baseline configuration chosen on dev:
# hybrid + HyDE, RRF fusion, 8 chunks of 2,000 characters, no reranker, no guardrails,
# no version note, 512-token index (data/index). Same fsrag:dev image as the later dev runs.
set -euo pipefail
cd "$(dirname "$0")/.."
run() {
  docker run --rm -i --env-file .env -e FUSION=rrf -e VERSION_NOTE=0 \
    -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" fsrag:dev "$@"
}
echo "=== test run started $(date '+%F %T') ==="
run eval-retrieval --split test                      # all six modes, as on dev (Table 1)
run eval-answers --split test --tag main --mode hybrid_hyde
echo "=== test run finished $(date '+%F %T') ==="

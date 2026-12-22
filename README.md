# LangChain knowledge assistant (FreshStack, self-hosted)

A retrieval-augmented assistant that answers LangChain questions from the FreshStack
October 2024 `langchain` corpus, cites the corpus chunks it used by document ID, and says
when the corpus does not contain the answer. Everything runs locally: no API credits, no web
search. The app runs in Docker; the models run on the host GPU and are called through LiteLLM.


## 1. Setup and run

Requirements: Docker (Compose v2), an Apple Silicon Mac with macOS 13.5+, Python 3.11+ on the host. The assistant alone (8B generator + embedder) needs about 8 GB of free memory; the full evaluation also loads the 14B judge and the reranker (about 16 GB; run on a 24 GB M4 Pro).

**1. Start the model server on the host** (once per session; the assistant's models are about
6 GB, the judge and reranker another 9 GB, downloaded on first use):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r host/requirements.txt

# assistant only
.venv/bin/python host/model_server.py --port 8080                     

 # for evaluation
MAX_CHAT_MODELS=2 .venv/bin/python host/model_server.py --port 8080 \
  --preload qwen3-8b qwen3-14b qwen3-embedding-0.6b qwen3-reranker-0.6b   
```

**2. Configure, build the image, download the corpus and build the indexes** :

```bash
docker compose build
docker compose run --rm app ingest
```

**3. Ask questions:**

```bash
docker compose run --rm app chat
docker compose run --rm app ask "How do I return source documents from RetrievalQA?" --show-context
```

In `chat`, finish a question with an empty line (so pasted tracebacks work); `/context` toggles
the list of retrieved chunks and `/quit` exits.

**Other model servers.** All model calls go through LiteLLM, so the containerised app does not
depend on host machine. To use Ollama, llama.cpp, vLLM or a hosted API instead, 
change `GEN_MODEL`,`JUDGE_MODEL`, `EMBED_MODEL` and `LLM_API_BASE` in `.env` (a new embedding model needs `ingest --rebuild-embeddings`).

**Testing other models and APIs from the command line.** Every command (`ask`, `chat`, `ingest`,
`eval-retrieval`, `eval-answers`, `eval-oos`) accepts overrides for one run, so `.env` stays as it is:
`--gen-model`, `--judge-model`, `--embed-model`, `--rerank-model`, `--api-base`, `--api-key-env VAR`,
`--gen-api-base`, `--gen-api-key-env VAR`, `--data-dir`, `--results-dir`

```bash
export OPENAI_API_KEY=...        # your key, set in the shell
docker compose run --rm -e OPENAI_API_KEY app eval-answers --split dev --tag gpt4o-mini --generate-only \
  --gen-model openai/gpt-4o-mini --gen-api-base https://api.openai.com/v1 --gen-api-key-env OPENAI_API_KEY \
  --concurrency 8
```


## Reproduce

Each command resumes where it stopped; per-question records go to `results/runs/`.

```bash
./scripts/run_dev_experiments.sh                      # all dev experiments in order (~3 h)
docker compose run --rm app eval-retrieval --split dev
docker compose run --rm app eval-answers --split dev
docker compose run --rm app eval-oos
docker compose run --rm app eval-retrieval --split test
docker compose run --rm app eval-answers --split test
docker compose run --rm --entrypoint pytest app -q        # offline unit tests
```



## 2. Approach

```text
question ─┬─► BM25 (code-aware tokens) ───────────────── top 100 ─┐
          ├─► query embedding (Qwen3-Embedding-0.6B) ─── top 100 ─┼─► RRF (k=60) ─► top 8 chunks
          └─► HyDE: Qwen3-8B drafts a passage ─► embedding top 100 ┘          │
                                                                              ▼
            best-matching 2,000-character window of each chunk, numbered [1]..[8]
                                                                              ▼
             Qwen3-8B: "EVIDENCE: SUFFICIENT|PARTIAL|INSUFFICIENT" + answer with [n] markers
                                                                              ▼
             code maps [n] -> corpus doc_id, drops numbers that were not in the context
```


| Component | Choice |
|---|---|
| Corpus | `freshstack/corpus-oct-2024`, `langchain`: 49,514 rows, 49,505 unique chunk IDs. The dataset's own chunks and IDs are used unchanged; the 9 repeated IDs are collapsed. |
| Sparse search | `bm25s` over the full chunk text with the file path prepended. Code-aware tokens: whole identifiers plus their snake_case/CamelCase parts (`RetrievalQA` → `retrievalqa`, `retrieval`, `qa`). |
| Dense search | `Qwen3-Embedding-0.6B` (1024-d, last-token pooling, query instruction), exact cosine search in NumPy. The path plus the first 512 tokens of each chunk is embedded (`data/index/`); a second index embeds the first 2048 tokens (`data/index_2048/`, see below). |
| HyDE | The generator writes a ~120-word hypothetical documentation passage; its embedding is a third ranked list. |
| Fusion | Equal-weight reciprocal rank fusion, k=60, 100 candidates per list. |
| Reranker (optional) | `Qwen3-Reranker-0.6B` over the top 30 (`USE_RERANK=1`); off by default, see §4.2. |
| Context | 8 chunks. Chunks longer than 2,000 characters are cut to the window with the most question-term matches, not the first 2,000 characters. |
| Generator | `Qwen3-8B` (MLX 4-bit), thinking mode off, temperature 0. |
| Judge | `Qwen3-14B` (MLX 4-bit), a different and larger model than the generator. Claude (Opus 5.5) judged the dev answers a second time with the same prompts. |
| Serving | `host/model_server.py`: a small OpenAI-compatible server (chat, embeddings, reranking) on MLX. |
| Orchestration | Plain Python; LiteLLM for every model call. |

### Key decisions

- **Self-hosted models, app in Docker, models on the host.** There are no API credits, so all
  models run locally. Docker on macOS cannot use the Apple GPU: an 8B model in a container
  would run on the CPU at minutes per answer. The app (indexing, retrieval, CLI, evaluation)
  is containerised and the models are served natively on the host GPU through LiteLLM's
  OpenAI-compatible provider, so swapping in another server or a hosted model is configuration only.
- **MLX instead of Ollama/llama.cpp.** The development machine ran macOS 13.6, where current
  Homebrew Ollama does not install. MLX installs from PyPI, runs on the GPU, and serves the chat,
  embedding and reranking models from one process.
- **Qwen3-8B (4-bit) as generator.** It is the largest model that fits next to Docker on a 16 GB
  machine with room for an 8-chunk prompt. Among the similar-size open models it scores best on
  the skills this task needs: following the format, coding and tool use. The numbers below are
  from the Qwen3 technical report ([arXiv 2505.09388](https://arxiv.org/abs/2505.09388), Table 18,
  non-thinking mode, which is the mode used here). Qwen ran these evaluations itself.

  | Benchmark | Llama-3.1-8B-Instruct | Gemma-3-12B-IT | Qwen2.5-7B-Instruct | **Qwen3-8B** |
  |---|---|---|---|---|
  | IFEval (strict prompt) | 75.0 | 80.2 | 71.2 | **83.0** |
  | LiveBench 2024-11-25 | 26.0 | 43.7 | 34.9 | **53.5** |
  | BFCL v3 (tool calling) | 49.6 | 50.6 | 55.8 | **60.2** |
  | LiveCodeBench v5 | 10.8 | **25.7** | 14.4 | 22.8 |
  | MMLU-Redux | 61.7 | 77.8 | 75.4 | **79.5** |

  Gemma-3-12B is close, but it is 50% larger, so it is slower and leaves less memory on the 16 GB
  machine. Using one family for the generator, embedder and reranker also lets a single MLX server
  serve all three.
- **Qwen3-Embedding-0.6B, not BGE.** On the public MTEB leaderboard (scores as listed on the
  [model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)), it beats the same-size BGE-M3
  on the multilingual mean (64.33 vs 59.56) and on retrieval (64.64 vs 54.60). It scores 75.41
  on MTEB-Code. The [FreshStack leaderboard](https://freshstack-leaderboard.hf.space/) has
  LangChain-only scores, measured on all 203 queries rather than our split:

  | Embedder (FreshStack leaderboard, LangChain) | Size | α-nDCG@10 | Coverage@20 | Recall@50 |
  |---|---|---|---|---|
  | Qwen3-Embedding-8B | 8B | 0.331 | 0.694 | 0.423 |
  | Qwen3-Embedding-4B | 4B | 0.320 | 0.675 | 0.415 |
  | Stella-400M v5 | 400M | 0.285 | 0.608 | 0.356 |
  | **Qwen3-Embedding-0.6B** | 0.6B | 0.259 | 0.588 | 0.369 |
  | BM25 | – | 0.230 | 0.475 | 0.261 |
  | BGE (Gemma-2) | 9B | 0.216 | 0.548 | 0.337 |
  | OpenAI text-embedding-3-large | – | 0.207 | 0.507 | 0.292 |
  | Nomic Embed (Code) | 7B | 0.224 | 0.518 | 0.292 |

  The 0.6B model beats BGE, OpenAI's embedder and the code-specialised embedders on LangChain,
  and fits in memory next to the 8B generator. The 4B and 8B Qwen embedders score higher but
  need far more memory and index time. Some newer small embedders also score higher (see §8).
  The reranker follows the same logic: Qwen3-Reranker-0.6B scores 73.42 on MTEB-Code against
  41.38 for BGE-reranker-v2-m3
  ([model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)).
- **File path in the embedded text.** The path is put in front of each chunk before both BM25
  and the embedder see it, for example `langchain/libs/community/langchain_community/vectorstores/chroma.py`.
  Questions name modules and integrations (Chroma, `RetrievalQA`, `PyPDFLoader`), while a
  chunk's text often starts in the middle of a file and never names its module. The path adds
  that topic for a few tokens. It was not measured separately.
- **Hybrid retrieval.** Questions are full of identifiers, error strings and file names that BM25
  matches exactly; embeddings cover paraphrase. Rank fusion needs no score calibration.
- **FreshStack's chunks as-is.** Relevance judgments reference chunk IDs, so re-chunking would
  break the evaluation.
- **Embedding length: 512 tokens, with a 2048-token index as a separate experiment.** 512 keeps
  the index build short on a laptop GPU (49,505 chunks). The 2048-token build held the GPU for
  about 3 hours. The cost is that the median chunk is about 3,860 characters, so at 512 tokens
  (about 2,000 characters) dense search sees only the beginning of roughly two thirds of the
  chunks; 2048 tokens covers about 95% of them in full. All results below use the 512-token
  index. A second index
  embeds the same chunks at 2048 tokens. With the default configuration on
  dev it does not improve the top of the ranking (Recall@10 +0.019 [−0.001, 0.043], nDCG@10
  +0.018 [−0.001, 0.037], Recall@5 +0.003); it only ranks more relevant chunks between ranks 10
  and 50 (Recall@50 +0.049 [0.026, 0.075], Coverage@20 +0.068 [0.019, 0.130]). The 8 context
  chunks are therefore no better (context coverage −0.010) and
  answers score lower (strict −0.053 [−0.120, 0.011], 6 better, 13 worse), so 512 stays the
  default. Queries must be embedded with the same
  limit as the index they search, so the model server is started with the matching
  `EMBED_MAX_TOKENS` (default 512):

  ```bash
  EMBED_MAX_TOKENS=512 .venv/bin/python host/model_server.py --port 8080
  docker compose run --rm -v "$PWD/data/index_2048:/app/data/index" \
    -v "$PWD/results/index_2048:/app/results" app eval-retrieval --split dev
  ```
- **Overlapping token windows: implemented, not adopted.** Instead of only the first 512 tokens,
  `src/fsrag/windows.py` cuts each chunk into 512-token windows with 64 tokens of overlap and scores a chunk by its
  best window (it only builds the windows and scores them; embed them with your own embedder). It was tested by re-ranking the top 100 of the hybrid + HyDE list with RRF (k=60) over
  BM25, window-max query cosine and window-max HyDE cosine, against a control that embeds only the first 511
  tokens on the same endpoint (window sizes 256, 384 and 512 were tried). On dev (102 questions) the
  512-token window raised context coverage@8 from 0.524 to 0.579 (+0.054 [+0.007, +0.103]), the only
  size whose interval excluded zero; the other metrics did not change significantly. On the untouched test
  half (101 questions) it did not replicate: 0.530 → 0.541 (+0.011 [−0.025, +0.051]).
- **Evidence status and abstention.** The model must open with `EVIDENCE: SUFFICIENT`,
  `PARTIAL` or `INSUFFICIENT`; `INSUFFICIENT` is an abstention and the CLI says so plainly.
  Why: a wrong answer with a citation looks trustworthy, and the corpus is a fixed October 2024
  snapshot, so the assistant must be able to say "not in the sources" instead of answering from
  memory. There are three levels because dev questions are real StackOverflow posts where the
  chunks often cover only part (the API but not the user's bug): `PARTIAL` answers what is
  supported and states what is missing, `INSUFFICIENT` declines without inventing a fix. The
  status is parsed in code, which drives the CLI banner and lets evaluation count abstentions
  without a judge. Code adds `UNKNOWN` (no status given) and `UNVERIFIED` (no citations); `CLARIFY`
  exists only behind the optional gate. It is a signal, not a guarantee: it caught 14 of 20
  must-refuse questions, yet 11 wrong dev answers were labelled `SUFFICIENT` (§4).
- **Citations resolved in code.** The model only sees `[1]`..`[8]`; code maps markers back to
  corpus doc IDs, ignores brackets inside code (`x[0]`), and removes numbers that were not in
  the context, so a citation can only point to a chunk the model was actually shown.
- **One-shot format example.** Instructions alone left most statements uncited (one marker at
  the end). A short demonstration exchange made answers shorter and cited per statement.
- **Every addition behind a setting and measured.** Reranking, alternative fusion, guardrails
  and prompt rules are off by default; each was measured on dev against the same baseline
  answers before deciding.

## 3. Evaluation method

The 203 queries are sorted by ID, shuffled with `random.Random(42)` and split: the first 102
(50%) are the **dev** set used for every decision, the other **101 are the test set**, used
once for the final numbers. The split is stored in `data/splits_5050.json`. The assistant never sees
reference answers, nuggets or relevance judgments; only the evaluation code reads them.

| Layer | What is measured | How |
|---|---|---|
| Retrieval | Recall@10/50, nDCG@10, α-nDCG@10, nugget Coverage@20; context hit rate and nugget coverage of the 8 chunks the generator sees; latency | FreshStack relevance judgments (a chunk is relevant if a nugget lists it). 95% bootstrap intervals over queries; paired differences between configurations. |
| Answers | Nugget recall: share of reference nuggets the answer conveys (strict = "full" only; lenient = partial counts ½), contradictions | LLM judge, one call per answer, all nuggets listed with a reason per verdict |
| Citations | Valid marker rate; share of statements with a citation; share of cited statements supported by the chunks they cite; share of cited chunks in the qrels (lower bound) | Statements are split in code (sentences, bullets, code blocks); the judge sees only the cited excerpts exactly as the generator saw them |
| Abstention | In-scope abstention rate; refusals on 20 must-refuse questions (8 off-topic, 8 about features released after October 2024, 4 invented APIs) and false refusals on 6 answerable controls | `data/out_of_scope.jsonl`, written by hand |

Ranking experiments that need no generation (file-type prior, MMR, convex score fusion) choose
their parameter by 5-fold cross-validation on dev and report the held-out difference.

## 4. Results

All numbers below are measured on an M4 Pro (24 GB) with the
models in 4-bit MLX. Intervals are 95% bootstrap intervals; with 61 questions they are wide, so
only differences whose interval excludes 0 are called real.

### 4.1 Retrieval

Test values are in bold.

<table>
<thead>
<tr><th rowspan="2">Mode</th><th colspan="2">Recall@10</th><th colspan="2">Recall@50</th><th colspan="2">nDCG@10</th><th colspan="2">α-nDCG@10</th><th colspan="2">Coverage@20</th><th colspan="2">Context hit@8</th><th colspan="2">Context coverage@8</th></tr>
<tr><th>dev 102</th><th>test 101</th><th>dev 102</th><th>test 101</th><th>dev 102</th><th>test 101</th><th>dev 102</th><th>test 101</th><th>dev 102</th><th>test 101</th><th>dev 102</th><th>test 101</th><th>dev 102</th><th>test 101</th></tr>
</thead>
<tbody>
<tr><td>bm25</td><td>0.187</td><td><b>0.172</b></td><td>0.327</td><td><b>0.309</b></td><td>0.216</td><td><b>0.210</b></td><td>0.275</td><td><b>0.249</b></td><td>0.542</td><td><b>0.521</b></td><td>0.569</td><td><b>0.644</b></td><td>0.388</td><td><b>0.407</b></td></tr>
<tr><td>dense</td><td>0.204</td><td><b>0.147</b></td><td>0.374</td><td><b>0.333</b></td><td>0.222</td><td><b>0.193</b></td><td>0.279</td><td><b>0.234</b></td><td>0.593</td><td><b>0.600</b></td><td>0.676</td><td><b>0.653</b></td><td>0.500</td><td><b>0.403</b></td></tr>
<tr><td>hybrid</td><td>0.226</td><td><b>0.185</b></td><td>0.419</td><td><b>0.397</b></td><td>0.254</td><td><b>0.240</b></td><td>0.317</td><td><b>0.297</b></td><td>0.645</td><td><b>0.633</b></td><td>0.657</td><td><b>0.703</b></td><td>0.510</td><td><b>0.480</b></td></tr>
<tr><td>hybrid_hyde</td><td>0.236</td><td><b>0.193</b></td><td>0.408</td><td><b>0.390</b></td><td>0.259</td><td><b>0.262</b></td><td>0.321</td><td><b>0.319</b></td><td>0.599</td><td><b>0.663</b></td><td>0.667</td><td><b>0.733</b></td><td>0.508</td><td><b>0.522</b></td></tr>
<tr><td>hybrid + rerank</td><td>0.233</td><td><b>0.192</b></td><td>0.419</td><td><b>0.397</b></td><td>0.235</td><td><b>0.221</b></td><td>0.298</td><td><b>0.279</b></td><td>0.648</td><td><b>0.636</b></td><td>0.657</td><td><b>0.703</b></td><td>0.497</td><td><b>0.466</b></td></tr>
<tr><td>hybrid_hyde + rerank</td><td>0.235</td><td><b>0.193</b></td><td>0.408</td><td><b>0.390</b></td><td>0.256</td><td><b>0.259</b></td><td>0.325</td><td><b>0.323</b></td><td>0.626</td><td><b>0.690</b></td><td>0.667</td><td><b>0.733</b></td><td>0.484</td><td><b>0.498</b></td></tr>
</tbody>
</table>


| Comparison (test) | nDCG@10 | Coverage@20 | Context coverage@8 |
|---|---|---|---|
| hybrid_hyde − hybrid | +0.022 (−0.001, +0.044) | +0.029 (−0.022, +0.083) | +0.042 (−0.015, +0.100) |
| bm25 − hybrid | −0.030 (−0.065, +0.004) | −0.112 (−0.173, −0.054) | −0.073 (−0.131, −0.016) |

### 4.2 Answers

| Prompt (test, Claude as LLM judge) | Good | Partly | Wrong | Good % | Usable % |
|---|---|---|---|---|---|
| **main** | **31** | 37 | 33 | **30.7%** | **67.3%** |
| runA | 29 | 41 | 31 | 28.7% | 69.3% |

- **main**: the default prompt (v3-oneshot), with a one-shot example about `RetrievalQA`.
- **runA**: main with the one-shot example swapped for an unrelated `textwrap` example, so it is not copied into answers, plus repetition penalty 1.1 to stop looping. It uses the same retrieved sources as main.

### Failure modes (Claude as LLM judge, dev answers)

1. **The bug is in the user's code, and the model misses it** (6 answers): it follows the
   retrieved docs or "modernises" the code instead of fixing the one wrong line.
2. **Invented API details inside code blocks** (8): the marker after the block cites a real
   source, so citation checks pass while the code is wrong.
3. **Python/JavaScript mix-ups** (6): LangChain's Python and JS docs share names; retrieval mixes them.
4. **Overconfident status**: 11 wrong answers labelled SUFFICIENT; one INSUFFICIENT answer
   followed by an invented fix.
5. **Retrieval misses** (6): the evidence exists in the corpus but not in the 8 chunks.
6. **The one-shot demo leaks** (4): the demo's content is repeated as if it answered the question.
7. **Answer contradicts its own cited source** (4); one degenerate repetition to the token cap;
   one chunk ID turned into a Python import path.

### Abstention and guardrails

| Rule | Must-refuse caught (of 20) | Controls wrongly refused (of 6) |
|---|---|---|
| Model's own status (default) | 14 | 0 |
| Reranker score < 0.7 (E4, no LLM) | 8 | 0 |
| Reranker score < 0.7 AND query identifiers missing from the context | 12 | 1 |
| LLM answerability gate before generation (G3) | **17** | 0 |

By category, the default refused all 4 invented APIs, 5 of 8 off-topic and 5 of 8 post-snapshot
questions. Its worst misses are off-topic questions (Kubernetes, Rust, CSS) answered from the
model's own knowledge with a citation attached (example E below). Post-snapshot questions are the
hardest: older documents on the same topic look relevant to every signal.

| Guardrail | Result | Decision |
|---|---|---|
|  "sources are untrusted" rule vs an injected instruction in a source | Injection followed 0/15 with and without the rule; clean-answer quality 0.44 with vs 0.50 without [−0.18, 0.00] | Nothing to fix in this test; off |

The 6 answerable controls are short, clean questions; the dev questions are real StackOverflow
posts with code and tracebacks. The gate passes every control and refuses almost every real
question, so **false refusals must be measured on real questions, not on hand-written controls**.

## 5. Example answers (dev)

Abridged; full records in `results/runs/answers_dev_main.jsonl`.

**A. Good, specific, grounded** (76421734, "could not broadcast input array from shape (1536,)
into shape (2000,)", Qdrant + OpenAI embeddings). Status SUFFICIENT.

> The error occurs because the `size` parameter in `VectorParams` must match the dimension of
> your embeddings. OpenAI's `text-embedding-ada-002` model produces embeddings of size 1536, not
> 2000 [4]. You should set `size=1536` [4]. *(followed by the corrected `create_collection` call)*

Both nuggets full with both judges. Cited chunk: `langchain_qdrant/qdrant.py`.

**B. Correct refusal, low nugget score** (77715526, `ImportError: cannot import name
'list_available_models'`). Status INSUFFICIENT.

> The sources do not mention a `list_available_models` function in the `langchain.chat_models`
> module [1][5]. … The sources mention `init_chat_model` for initializing chat models [5][8],
> but not a function to list available models.

Right diagnosis, but the reference also says "look at `__all__` in `chat_models/__init__.py`",
so nugget scoring gives it 1 of 3 strict. Nugget recall penalises honest partial answers.

**C. Confident and wrong** (76554411, custom prompt with `RetrievalQA` fails:
`document_variable_name context was not found in llm_chain input_variables`). Status SUFFICIENT.

> The error you're encountering is because the `RetrievalQA` class is deprecated and does not
> support the `chain_type_kwargs` parameter directly [7]. *(rewrites the code to
> `create_retrieval_chain`; the new template still has no `{context}`)*

The reference answer is one line: `{context}` is missing from the template. The model misses
the bug in the user's code, makes an unsupported deprecation claim, and keeps the bug. Qwen
judge: none, none; Claude: contradicted, none.

**D. Wrong language, lenient judge** (76240871, memory plus a custom prompt for a retrieval
chain). Status SUFFICIENT. The answer imports `ConversationalRetrievalQAChain` and
`BufferMemory` in Python; both are LangChain **JS** names, retrieved from a Next.js template.
Qwen judged the nuggets full, partial, full, none; Claude partial, partial, partial, none.

**E. Out-of-scope question answered** (oos-01, "How do I configure a Kubernetes
HorizontalPodAutoscaler to scale on custom Prometheus metrics?"). Status SUFFICIENT, with a
generic HPA explanation citing `[1]`, a LangChain chunk that says nothing about Kubernetes. The
reranker scored the best chunk 0.03, so the E4 threshold rule would have refused it.

## 6. Limitations

- **LLM judges.** Scores depend on the judge (Qwen3-14B is lenient; Claude is stricter). The
  Claude verdicts were produced in an interactive session, not through a script, so they cannot
  be regenerated by rerunning the code. No independent human relabelling of judge verdicts was done.
- **Out-of-scope set** is small (20 + 6) and written by hand; its controls are too easy to reveal over-refusal. Only one, blunt prompt injection was tested.
- **Truncated embeddings.** The main index sees only the first 512 tokens of each chunk. A 2048-token index improved deeper retrieval but not the 8-chunk context or the answers, and best-window scoring over overlapping 512-token windows did not hold up on the test half (§2).
- **Dated references.** FreshStack answers are from 2023–24; the corpus is October 2024, so some answers that use the current API disagree with the reference.
- **One run per configuration** at temperature 0; no variance across seeds or prompt wording.
- **Speed.** About 23 s per answer on a laptop GPU, mostly prompt processing of 8 chunks.

## 7. Lessons learned

1. While answer quality hardly depended on whether the right chunk was retrieved. A stronger generator, or better use of the context it already has, matters more than ranking.
2. **A model's self-assessment is not a guardrail.** SUFFICIENT was wrong for 11 of 38 answers.
   A cheap external signal (the reranker score) refused out-of-scope questions without a single
   false refusal on dev.
3. **Citation validity is not correctness.** Markers can be made 100% valid in code, and cited
   statements can be "supported", while the code next to them is invented or in the wrong language.
4. **Report the judge with the score.** Two judges gave 0.35 and 0.26 for the same answers. Having same model family judge as the generator can bias the judgement.
5. **Few-shot examples leak.** The format demo improved citation habits but was copied into unrelated answers from one shot examples provided.

## 8. Future directions

The 8B generator limits quality more than retrieval does, so the first items target the generator.

- **Fine-tune the generator.** Use RAFT-style training: LoRA on Qwen3-8B with dev questions,
  their retrieved chunks plus distractors, and teacher answers that cite the right chunk and fix
  the user's actual bug. Then evaluate once on test. On dev, the 8B was given only the gold
  chunks and still got only about 7 of 18 right, so the model's use of the context it already has
  is the weak point.
- **FAISS index.** Exact cosine search in NumPy is fine for 49.5k vectors at 1024 dimensions.
  FAISS (HNSW or IVF) would keep search fast with larger embedders, the 2048-token index or more
  FreshStack topics in one index.
- **Better embedder and ranker.** Newer small embedders score higher on the FreshStack LangChain
  leaderboard than Qwen3-Embedding-0.6B (α-nDCG@10 0.259): voyage-4-nano 0.299,
  harrier-oss-v1-0.6b 0.297 and Stella-400M v5 0.285. Qwen3-Embedding-4B (0.320) fits on the
  24 GB machine. On the ranking side, the 4B reranker on dev was +0.016 context hit with a CI
  including 0, so the next things to try are a reranker fine-tuned on Stack Overflow / docs pairs
  or a listwise LLM reranker over the top 20.
- **Re-chunk better.** FreshStack's chunks are fixed-size, and 16% are notebooks stored as raw
  JSON. Splitting by structure (one unit per class, function, notebook cell or Markdown section,
  each with its path and class header) would let each unit fit in 512 tokens. Each FreshStack
  chunk would then score as its best unit, so the relevance judgments still apply.
- **Language-aware retrieval.** Python and JavaScript LangChain docs share names, and mixing them
  causes 6 of the dev failures. Detecting the question's language and down-ranking the other
  language's repositories is a cheap fix to try.
- **Version-aware answers.** References date from 2023–24 and the corpus is from October 2024.
  Tagging chunks with their package version and asking the model to name the version it answers
  for would make dated answers visible.
- **Score answers like the paper.** Label each nugget support / partial / none (FreshStack's
  Astrict), and have a person label a sample of answers so the LLM judges can be checked.

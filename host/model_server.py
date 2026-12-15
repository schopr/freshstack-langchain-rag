"""
Endpoints:
  GET  /v1/models
  POST /v1/chat/completions   {"model", "messages", "max_tokens", "temperature", "seed"}
  POST /v1/embeddings         {"model", "input": str | [str]}
  POST /v1/rerank             {"model", "query", "documents": [str], "top_n", "instruction"}
                              (vLLM/Cohere-style response; LiteLLM provider "hosted_vllm")

Run:  .venv/bin/python host/model_server.py --port 8080
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm import utils as mlx_utils
from mlx_lm.sample_utils import make_sampler

# Short aliases used in .env; any Hugging Face repo id is accepted as well.
ALIASES = {
    "qwen3-8b": "Qwen/Qwen3-8B-MLX-4bit",
    "qwen3-14b": "Qwen/Qwen3-14B-MLX-4bit",
    "qwen3-4b": "Qwen/Qwen3-4B-MLX-4bit",
    "qwen3-embedding-0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3-reranker-0.6b": "Qwen/Qwen3-Reranker-0.6B",
}
MODEL_FILES = ["*.json", "*.safetensors", "*.txt", "tokenizer*"]
# Must match the index being searched: data/index/ was embedded at 512, data/index_2048/ at 2048.
EMBED_MAX_TOKENS = int(os.environ.get("EMBED_MAX_TOKENS", "512"))
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", "16"))
RERANK_MAX_DOC_TOKENS = int(os.environ.get("RERANK_MAX_DOC_TOKENS", "512"))
RERANK_BATCH = int(os.environ.get("RERANK_BATCH", "8"))
# Prompt format from the Qwen3-Reranker model card: relevance = P("yes") at the last position.
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

_lock = threading.Lock()
_chat: dict[str, tuple] = {}  # at most MAX_CHAT_MODELS entries, least recently used first
MAX_CHAT_MODELS = int(os.environ.get("MAX_CHAT_MODELS", "1"))
mx.set_cache_limit(int(float(os.environ.get("MLX_CACHE_GB", "1")) * 2**30))
_embed: dict[str, tuple] = {}
_rerank: dict[str, tuple] = {}


def _resolve(name: str) -> str:
    name = name.split("/", 1)[1] if name.startswith("openai/") else name
    return ALIASES.get(name, name)


def _free() -> None:
    gc.collect()
    mx.clear_cache()


def chat_model(name: str):
    repo = _resolve(name)
    if repo in _chat:
        _chat[repo] = _chat.pop(repo)  # mark as most recently used
    else:
        while len(_chat) >= MAX_CHAT_MODELS:
            evicted = next(iter(_chat))
            del _chat[evicted]
            print(f"[server] unloading chat model {evicted}", flush=True)
        _free()
        print(f"[server] loading chat model {repo}", flush=True)
        _chat[repo] = load(repo)
    return _chat[repo]


def _embedding_classes(config):
    """Qwen3-Embedding checkpoints are saved without the "model." prefix (no LM head)."""
    model_class, args_class = mlx_utils._get_classes(config=config)

    class EmbeddingModel(model_class):
        def sanitize(self, weights):
            weights = {k if k.startswith("model.") else f"model.{k}": v for k, v in weights.items()}
            return super().sanitize(weights)

    return EmbeddingModel, args_class


def embed_model(name: str):
    repo = _resolve(name)
    if repo not in _embed:
        print(f"[server] loading embedding model {repo}", flush=True)
        path = Path(repo)
        if not path.exists():
            path = Path(snapshot_download(repo, allow_patterns=MODEL_FILES))
        model, _ = mlx_utils.load_model(path, get_model_classes=_embedding_classes)
        _embed[repo] = (model, mlx_utils.load_tokenizer(path))
    return _embed[repo]


def rerank_model(name: str):
    repo = _resolve(name)
    if repo not in _rerank:
        print(f"[server] loading reranker {repo}", flush=True)
        path = Path(repo)
        if not path.exists():
            path = Path(snapshot_download(repo, allow_patterns=MODEL_FILES))
        model, _ = mlx_utils.load_model(path)
        _rerank[repo] = (model, mlx_utils.load_tokenizer(path))
    return _rerank[repo]


def chat(body: dict) -> dict:
    model, tok = chat_model(body["model"])
    messages = body["messages"]
    # Qwen3 thinking mode is off by default: it multiplies latency on a laptop GPU.
    thinking = bool(body.get("enable_thinking", False))
    prompt = tok.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=thinking
    )
    temp = float(body.get("temperature") or 0.0)
    if body.get("seed") is not None:
        mx.random.seed(int(body["seed"]))
    sampler = make_sampler(temp=temp, top_p=float(body.get("top_p") or 1.0))
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
    text, last = "", None
    t0 = time.time()
    for last in stream_generate(model, tok, prompt, max_tokens=max_tokens, sampler=sampler):
        text += last.text
    # Remove an empty or residual thinking block if the template emitted one.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    finish = "length" if last is not None and last.generation_tokens >= max_tokens else "stop"
    usage = {
        "prompt_tokens": last.prompt_tokens if last else len(prompt),
        "completion_tokens": last.generation_tokens if last else 0,
    }
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    print(
        f"[server] chat {body['model']}: {usage['prompt_tokens']} in / "
        f"{usage['completion_tokens']} out in {time.time() - t0:.1f}s",
        flush=True,
    )
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }
        ],
        "usage": usage,
    }


def _last_token_embeddings(model, ids_batch: list[list[int]]) -> mx.array:
    """
    Turns a batch of tokenized texts into one embedding vector per text. 
    """
    lengths = [len(x) for x in ids_batch]
    width = max(lengths)
    pad = ids_batch[0][-1]
    # Right padding is harmless for last-token pooling: attention is causal, so a padded
    # position can never influence an earlier (real) token.
    x = mx.array([ids + [pad] * (width - len(ids)) for ids in ids_batch])
    hidden = model.model(x)
    idx = mx.array([n - 1 for n in lengths])
    vecs = hidden[mx.arange(len(ids_batch)), idx].astype(mx.float32)
    return vecs / mx.linalg.norm(vecs, axis=-1, keepdims=True)


def embed(body: dict) -> dict:
    model, tok = embed_model(body["model"])
    inputs = body["input"]
    inputs = [inputs] if isinstance(inputs, str) else list(inputs)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    encoded = []
    for text in inputs:
        ids = tok.encode(text, add_special_tokens=False)[: EMBED_MAX_TOKENS - 1]
        encoded.append(ids + [eos])
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    out: list = [None] * len(encoded)
    for start in range(0, len(order), EMBED_BATCH):
        batch = order[start : start + EMBED_BATCH]
        vecs = _last_token_embeddings(model, [encoded[i] for i in batch])
        mx.eval(vecs)
        for i, v in zip(batch, vecs.tolist()):
            out[i] = v
    n_tokens = sum(len(x) for x in encoded)
    return {
        "object": "list",
        "model": body["model"],
        "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(out)],
        "usage": {"prompt_tokens": n_tokens, "total_tokens": n_tokens},
    }


def _yes_probability(model, ids_batch: list[list[int]], yes: int, no: int) -> mx.array:
    lengths = [len(x) for x in ids_batch]
    width = max(lengths)
    # Right padding is safe for the same reason as in _last_token_embeddings (causal attention).
    x = mx.array([ids + [ids[-1]] * (width - len(ids)) for ids in ids_batch])
    hidden = model.model(x)
    last = hidden[mx.arange(len(ids_batch)), mx.array([n - 1 for n in lengths])]
    # Only the last position goes through the LM head: full logits would need B x T x 151k floats.
    head = getattr(model, "lm_head", None)
    logits = (head(last) if head is not None else model.model.embed_tokens.as_linear(last)).astype(mx.float32)
    pair = mx.stack([logits[:, no], logits[:, yes]], axis=-1)
    return mx.softmax(pair, axis=-1)[:, 1]


def rerank(body: dict) -> dict:
    model, tok = rerank_model(body["model"])
    query, docs = body["query"], list(body["documents"])
    docs = [d["text"] if isinstance(d, dict) else str(d) for d in docs]
    instruction = body.get("instruction") or RERANK_INSTRUCTION
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    head = tok.encode(RERANK_PREFIX + f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: ",
                      add_special_tokens=False)
    tail = tok.encode(RERANK_SUFFIX, add_special_tokens=False)
    encoded = [head + tok.encode(d, add_special_tokens=False)[:RERANK_MAX_DOC_TOKENS] + tail for d in docs]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    scores: list = [0.0] * len(encoded)
    t0 = time.time()
    for start in range(0, len(order), RERANK_BATCH):
        batch = order[start : start + RERANK_BATCH]
        p = _yes_probability(model, [encoded[i] for i in batch], yes, no)
        mx.eval(p)
        for i, v in zip(batch, p.tolist()):
            scores[i] = v
    n_tokens = sum(len(x) for x in encoded)
    print(f"[server] rerank {len(docs)} docs / {n_tokens} tokens in {time.time() - t0:.1f}s", flush=True)
    ranked = sorted(range(len(docs)), key=lambda i: -scores[i])[: body.get("top_n") or len(docs)]
    results = [{"index": i, "relevance_score": scores[i]} for i in ranked]
    if body.get("return_documents"):
        for r in results:
            r["document"] = {"text": docs[r["index"]]}
    return {"id": "rerank-" + uuid.uuid4().hex, "model": body["model"], "results": results,
            "usage": {"total_tokens": n_tokens}}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("/v1/models", "/models", "/health"):
            models = [{"id": a, "object": "model", "repo": r} for a, r in ALIASES.items()]
            self._send(200, {"object": "list", "data": models})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):  # noqa: N802
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            path = self.path.rstrip("/")
            with _lock:
                if path.endswith("/chat/completions"):
                    result = chat(body)
                elif path.endswith("/embeddings"):
                    result = embed(body)
                elif path.endswith("/rerank"):
                    result = rerank(body)
                else:
                    self._send(404, {"error": {"message": "not found"}})
                    return
            self._send(200, result)
            mx.clear_cache()
        except Exception as exc:  # report errors to the client in OpenAI format
            self._send(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

    def log_message(self, *args):  # keep the console readable
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--preload", nargs="*", default=[], help="models to load at start")
    args = parser.parse_args()
    for name in args.preload:
        (embed_model if "embedding" in name else rerank_model if "reranker" in name else chat_model)(name)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[server] listening on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

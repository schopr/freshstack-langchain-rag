"""Settings. Everything model-related is an environment variable (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(os.environ.get("FSRAG_ROOT", Path(__file__).resolve().parents[2]))


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    # LiteLLM model strings. "openai/<name>" + LLM_API_BASE targets any OpenAI-compatible server.
    gen_model: str = field(default_factory=lambda: _env("GEN_MODEL", "openai/qwen3-8b"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "openai/qwen3-8b"))
    embed_model: str = field(
        default_factory=lambda: _env("EMBED_MODEL", "openai/qwen3-embedding-0.6b")
    )
    # LiteLLM's hosted_vllm provider speaks the vLLM/Cohere rerank API that host/model_server.py serves
    rerank_model: str = field(
        default_factory=lambda: _env("RERANK_MODEL", "hosted_vllm/qwen3-reranker-0.6b")
    )
    api_base: str = field(
        default_factory=lambda: _env("LLM_API_BASE", "http://host.docker.internal:8080/v1")
    )
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "local"))
    timeout: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT", "600")))

    # Retrieval and generation
    candidates: int = 100  # per retriever list before fusion
    rrf_k: int = 60
    context_k: int = field(default_factory=lambda: int(_env("CONTEXT_K", "8")))
    chunk_chars: int = field(default_factory=lambda: int(_env("CHUNK_CHARS", "2000")))
    use_hyde: bool = field(default_factory=lambda: _env("USE_HYDE", "1") == "1")
    use_rerank: bool = field(default_factory=lambda: _env("USE_RERANK", "0") == "1")
    rerank_top: int = field(default_factory=lambda: int(_env("RERANK_TOP", "30")))  # fused candidates rescored
    # How the hybrid lists are combined: "rrf" (reciprocal rank fusion) or "convex" (experiment E3:
    # alpha * BM25 + (1 - alpha) * semantic, each min-max normalised over its top candidates).
    fusion: str = field(default_factory=lambda: _env("FUSION", "rrf"))
    fusion_alpha: float = field(default_factory=lambda: float(_env("FUSION_ALPHA", "0.5")))
    max_answer_tokens: int = 900
    version_note: bool = field(default_factory=lambda: _env("VERSION_NOTE", "0") == "1")

    # Guardrails (off unless enabled; each is measured as an experiment)
    guard_untrusted: bool = field(default_factory=lambda: _env("GUARD_UNTRUSTED", "0") == "1")
    guard_repair: bool = field(default_factory=lambda: _env("GUARD_REPAIR", "0") == "1")
    guard_gate: bool = field(default_factory=lambda: _env("GUARD_GATE", "0") == "1")
    # Answers whose 4-gram overlap with their sources is below this get a warning (0 = off)
    guard_overlap_min: float = field(default_factory=lambda: float(_env("GUARD_OVERLAP_MIN", "0")))

    # Data
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    results_dir: Path = field(
        default_factory=lambda: Path(_env("RESULTS_DIR", str(ROOT / "results")))
    )
    dev_fraction: float = 0.50
    split_seed: int = 42

    @property
    def default_mode(self) -> str:
        return "hybrid" + ("_hyde" if self.use_hyde else "") + ("_rerank" if self.use_rerank else "")

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


def settings() -> Settings:
    return Settings()

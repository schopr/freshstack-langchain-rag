"""Settings. Everything model-related is an environment variable (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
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
    # Optional separate endpoint for the generator (and HyDE/gate/repair), so a hosted model can be
    # tested while embeddings and reranking stay on the local server. Empty = use api_base/api_key.
    gen_api_base: str = field(default_factory=lambda: _env("GEN_API_BASE", ""))
    gen_api_key: str = field(default_factory=lambda: _env("GEN_API_KEY", ""))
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


# ---- command-line overrides of the environment (models and API) -------------------------------------

def add_model_args(parser) -> None:
    """Options that override the environment / .env for one command, so other models can be tested."""
    g = parser.add_argument_group("models and API (override the environment for this run)")
    g.add_argument("--gen-model", help="LiteLLM model string for generation, HyDE, gate and repair")
    g.add_argument("--judge-model", help="LiteLLM model string for the judge")
    g.add_argument("--embed-model", help="embedding model (must match the built index, see ingest)")
    g.add_argument("--rerank-model", help="reranker model")
    g.add_argument("--api-base", help="base URL for all models (OpenAI-compatible server)")
    g.add_argument("--api-key-env", metavar="VAR", help="name of the environment variable holding the API key")
    g.add_argument("--gen-api-base", help="base URL for the generator only (embeddings/rerank keep --api-base)")
    g.add_argument("--gen-api-key-env", metavar="VAR", help="environment variable with the generator's API key")
    g.add_argument("--data-dir", type=Path, help="folder with the indexes and caches")
    g.add_argument("--results-dir", type=Path, help="folder for run files and reports")


def _key_from_env(var: str) -> str:
    value = os.environ.get(var, "").strip()
    if not value:
        raise SystemExit(f"environment variable {var} is not set or is empty")
    return value


def settings_from_args(args) -> Settings:
    """`settings()` plus whatever the model/API options on the command line override.

    Keys are read from environment variables by name, so they never appear on the command line.
    """
    over: dict = {}
    for name in ("gen_model", "judge_model", "embed_model", "rerank_model", "api_base", "gen_api_base",
                 "data_dir", "results_dir"):
        value = getattr(args, name, None)
        if value:
            over[name] = value
    if getattr(args, "api_key_env", None):
        over["api_key"] = _key_from_env(args.api_key_env)
    if getattr(args, "gen_api_key_env", None):
        over["gen_api_key"] = _key_from_env(args.gen_api_key_env)
    return replace(Settings(), **over)


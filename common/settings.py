"""Single source of truth for every tunable. Override any field with OMNI_<FIELD> env vars."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

NEU_LABELS: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OMNI_", env_file=".env", extra="ignore", frozen=True)

    # --- paths ---
    data_dir: Path = Path("data")
    uploads_dir: Path = Path("data/uploads")
    manuals_dir: Path = Path("data/manuals")
    torch_ckpt: Path = Path("data/models/effnetb0_neu.pt")
    onnx_path: Path = Path("data/models/effnetb0_neu.onnx")
    cam_weights: Path = Path("data/models/effnetb0_neu_fc.npy")  # classifier weights for CAM
    ood_path: Path = Path("data/models/ood.npz")  # class centroids + threshold (dl_model.fit_ood)
    analytics_db: Path = Path("data/analytics.db")
    rag_db: Path = Path("data/rag_fts.db")

    # --- deep learning ---
    labels: tuple[str, ...] = NEU_LABELS
    ort_threads: int = Field(default=2, ge=1, le=16)

    # --- RAG ---
    qdrant_url: str | None = None  # None -> embedded on-disk Qdrant at qdrant_path
    qdrant_path: Path = Path("data/qdrant")
    collection: str = "manuals"
    # "sentence-transformers" (PyTorch, best quality) or "fastembed" (ONNX, no PyTorch, 512 MB hosts).
    embed_backend: Literal["sentence-transformers", "fastembed"] = "sentence-transformers"
    # Quality-first defaults. Lighter fallbacks for a laptop without a GPU:
    #   OMNI_EMBED_MODEL=BAAI/bge-small-en-v1.5  OMNI_RERANK_MODEL=BAAI/bge-reranker-base
    embed_model: str = "BAAI/bge-large-en-v1.5"  # 1024-d
    # BGE v1.5 retrieval wants this prefix on queries only (not on passages).
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    rerank_model: str = "BAAI/bge-reranker-v2-m3"  # raw logits -> sigmoid -> [0, 1]
    candidate_k: int = Field(default=20, ge=5, le=100)  # per retriever, before fusion
    rrf_k: int = Field(default=60, ge=1)
    rag_top_k: int = Field(default=5, ge=1, le=5)
    rag_max_context_tokens: int = Field(default=1500, ge=100, le=1500)
    # Spec value. Re-tune per reranker: scripts in evals/ sweep it on the golden set.
    rerank_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    # --- SQL ---
    sql_max_rows: int = Field(default=200, ge=1, le=1000)
    sql_timeout_s: float = Field(default=2.0, gt=0)

    # --- MCP / agent ---
    mcp_url: str = "http://localhost:8001/mcp"  # or "inprocess": API hosts the MCP server in-memory
    tool_timeout_s: float = Field(default=15.0, gt=0)
    groq_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GROQ_API_KEY")
    # Strongest tool-calling model on Groq at time of writing; check
    # https://console.groq.com/docs/models and override with OMNI_LLM_MODEL if it moved.
    llm_model: str = "openai/gpt-oss-120b"
    # Tried in order when the previous model is rate-limited (free tiers cap requests per model per day).
    llm_fallback_models: tuple[str, ...] = ("openai/gpt-oss-20b",)
    judge_model: str = "moonshotai/kimi-k2-instruct"  # different family than the agent -> less self-grading bias
    max_tool_calls: int = Field(default=3, ge=1, le=3)
    max_request_tokens: int = Field(default=8000, ge=1000)
    max_output_tokens: int = Field(default=512, ge=64)
    max_upload_bytes: int = 5 * 1024 * 1024
    rate_limit_requests: int = Field(default=60, ge=1)   # per client IP ...
    rate_limit_window_s: float = Field(default=600, gt=0)  # ... per 10 minutes


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

"""Embedding + reranking backends behind one tiny interface.

- "sentence-transformers": PyTorch models (BGE-large, bge-reranker-v2-m3). Best quality; local/Compose default.
- "fastembed":             ONNX models, no PyTorch (bge-small, MiniLM reranker). Fits a 512 MB free host.

Rerank scores are always returned in [0, 1] (sigmoid of the cross-encoder logit), so the refusal
threshold means the same thing for both backends (it still needs re-tuning per model: evals --sweep).
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np

from common.settings import Settings


@dataclass(frozen=True)
class TextModels:
    embed_passages: Callable[[Sequence[str]], np.ndarray]   # (n, d), L2-normalised
    embed_query: Callable[[str], np.ndarray]                 # (d,),  L2-normalised
    rerank: Callable[[str, Sequence[str]], list[float]]      # scores in [0, 1]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _normalise(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def load_text_models(s: Settings, need_reranker: bool = True) -> TextModels:
    if s.embed_backend == "fastembed":
        from fastembed import TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        cache = os.environ.get("FASTEMBED_CACHE_PATH")  # baked into the image at build time
        # threads=ort_threads: one intra-op pool per session keeps RSS small on 512 MB hosts.
        emb = TextEmbedding(s.embed_model, cache_dir=cache, threads=s.ort_threads)
        ce = TextCrossEncoder(s.rerank_model, cache_dir=cache, threads=s.ort_threads) if need_reranker else None

        def embed_passages(texts: Sequence[str]) -> np.ndarray:
            return _normalise(np.asarray(list(emb.embed(list(texts))), dtype=np.float32))

        def embed_query(q: str) -> np.ndarray:
            return _normalise(np.asarray(next(iter(emb.embed([s.embed_query_prefix + q]))), dtype=np.float32))

        def rerank(q: str, texts: Sequence[str]) -> list[float]:
            assert ce is not None
            logits = np.asarray(list(ce.rerank(q, list(texts))), dtype=np.float64)
            return _sigmoid(logits).tolist()

        return TextModels(embed_passages, embed_query, rerank)

    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    st = SentenceTransformer(s.embed_model)
    cross = CrossEncoder(s.rerank_model, max_length=512) if need_reranker else None

    def st_passages(texts: Sequence[str]) -> np.ndarray:
        return np.asarray(st.encode(list(texts), normalize_embeddings=True, batch_size=32), dtype=np.float32)

    def st_query(q: str) -> np.ndarray:
        return np.asarray(st.encode(s.embed_query_prefix + q, normalize_embeddings=True), dtype=np.float32)

    def st_rerank(q: str, texts: Sequence[str]) -> list[float]:
        assert cross is not None
        # Explicit sigmoid (sentence-transformers>=4 API), independent of the model card's default.
        scores = cross.predict([(q, t) for t in texts], activation_fn=torch.nn.Sigmoid(),
                               convert_to_numpy=True, batch_size=16)
        return np.asarray(scores, dtype=np.float64).clip(0.0, 1.0).tolist()

    return TextModels(st_passages, st_query, st_rerank)

"""Hybrid retrieval: BM25 (SQLite FTS5) + dense (Qdrant) -> RRF -> cross-encoder -> hard cutoff.

Pure logic lives in small functions (rrf_fuse, fts_match_query, pack_context) so it is
unit-tested without any model download. Models are injected as callables.
"""
from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from common.settings import Settings
from common.tokens import approx_tokens

DenseSearch = Callable[[str, int], list[str]]              # (query, k) -> chunk_ids
RerankFn = Callable[[str, Sequence[str]], list[float]]     # (query, texts) -> scores in [0, 1]

REFUSAL_REASON = "no_grounded_evidence"


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk_id: str
    source: str
    text: str
    rerank_score: float = Field(ge=0.0, le=1.0)


class RetrievalResult(BaseModel):
    status: Literal["ok", "refused"]
    chunks: list[Chunk] = Field(default_factory=list, max_length=5)
    top_score: float = 0.0
    context_tokens: int = 0
    reason: str | None = None


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)). Rank-only, so BM25 and
    cosine scales never need calibrating against each other. Ties break on id (deterministic)."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def fts_match_query(query: str, max_terms: int = 16) -> str | None:
    """Turn free text into a safe FTS5 MATCH expression. Every term is double-quoted, so
    user input can never inject FTS operators (NEAR, *, column filters, quotes)."""
    terms = [t for t in _TOKEN.findall(query.lower()) if len(t) > 1][:max_terms]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms)) or None


def pack_context(chunks: Sequence[Chunk], max_chunks: int, max_tokens: int) -> list[Chunk]:
    """Greedy pack by rerank order under both caps; truncates only if the very first chunk
    alone overflows (so we never return an empty context for a confident hit)."""
    packed: list[Chunk] = []
    used = 0
    for c in chunks[:max_chunks]:
        cost = approx_tokens(c.text)
        if used + cost <= max_tokens:
            packed.append(c)
            used += cost
        elif not packed:
            packed.append(c.model_copy(update={"text": c.text[: max_tokens * 4]}))
            break
    return packed


class HybridRetriever:
    def __init__(self, settings: Settings, dense_search: DenseSearch, rerank: RerankFn) -> None:
        self.s = settings
        self._dense = dense_search
        self._rerank = rerank
        self._db_uri = f"{Path(settings.rag_db).resolve().as_uri()}?mode=ro"

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_uri, uri=True, check_same_thread=False)

    def bm25(self, query: str, k: int) -> list[str]:
        match = fts_match_query(query)
        if match is None:
            return []
        with self._conn() as conn:
            rows = conn.execute(
                # bm25() is lower-is-better in SQLite FTS5
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, k),
            ).fetchall()
        return [r[0] for r in rows]

    def _load(self, ids: Sequence[str]) -> dict[str, tuple[str, str]]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._conn() as conn:
            rows = conn.execute(f"SELECT chunk_id, source, text FROM chunks WHERE chunk_id IN ({marks})", list(ids))
            return {cid: (src, txt) for cid, src, txt in rows}

    def rank(self, query: str) -> list[Chunk]:
        """Full pipeline up to (not including) the cutoff. Used by retrieve() and by evals,
        so Recall@5 and threshold sweeps measure exactly what production runs."""
        k = self.s.candidate_k
        fused = rrf_fuse([self.bm25(query, k), self._dense(query, k)], k=self.s.rrf_k)[:k]
        docs = self._load([cid for cid, _ in fused])
        cands = [(cid, *docs[cid]) for cid, _ in fused if cid in docs]
        if not cands:
            return []
        scores = self._rerank(query, [t for _, _, t in cands])
        return sorted(
            (Chunk(chunk_id=cid, source=src, text=txt, rerank_score=round(sc, 4))
             for (cid, src, txt), sc in zip(cands, scores, strict=True)),
            key=lambda c: (-c.rerank_score, c.chunk_id),
        )

    def retrieve(self, query: str) -> RetrievalResult:
        ranked = self.rank(query)
        if not ranked:
            return RetrievalResult(status="refused", reason=REFUSAL_REASON)
        top = ranked[0].rerank_score
        # Hard, deterministic refusal: decided by a number, not by the LLM's mood.
        if top < self.s.rerank_threshold:
            return RetrievalResult(status="refused", top_score=top, reason=REFUSAL_REASON)

        keep = [c for c in ranked if c.rerank_score >= self.s.rerank_threshold]
        packed = pack_context(keep, self.s.rag_top_k, self.s.rag_max_context_tokens)
        return RetrievalResult(
            status="ok",
            chunks=packed,
            top_score=top,
            context_tokens=sum(approx_tokens(c.text) for c in packed),
        )


def build_default_retriever(settings: Settings) -> HybridRetriever:
    """Wire real models. Heavy imports are local so tests and the API never load them."""
    import numpy as np
    import torch
    from qdrant_client import QdrantClient
    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedder = SentenceTransformer(settings.embed_model)
    reranker = CrossEncoder(settings.rerank_model, max_length=512)
    qdrant = (QdrantClient(url=settings.qdrant_url) if settings.qdrant_url
              else QdrantClient(path=str(settings.qdrant_path)))

    def dense(query: str, k: int) -> list[str]:
        vec = embedder.encode(settings.embed_query_prefix + query, normalize_embeddings=True)
        hits = qdrant.query_points(settings.collection, query=vec.tolist(), limit=k, with_payload=["chunk_id"])
        return [p.payload["chunk_id"] for p in hits.points if p.payload]

    def rerank(query: str, texts: Sequence[str]) -> list[float]:
        # Explicit sigmoid (sentence-transformers>=4 API) so the score is a [0,1] number the
        # 0.35 threshold is stated against, regardless of the model card's default activation.
        scores = reranker.predict([(query, t) for t in texts], activation_fn=torch.nn.Sigmoid(),
                                  convert_to_numpy=True, batch_size=16)
        return np.asarray(scores, dtype=np.float64).clip(0.0, 1.0).tolist()

    return HybridRetriever(settings, dense, rerank)

"""Chunk markdown manuals and build BOTH indexes from the same chunk ids.

    python -m rag.ingest
Idempotent: drops and rebuilds the FTS tables and the Qdrant collection.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from pathlib import Path

from common.settings import Settings, get_settings

log = logging.getLogger("omniops.ingest")

FTS_DDL = """
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS chunks_fts;
CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, source TEXT NOT NULL, text TEXT NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, chunk_id UNINDEXED, source UNINDEXED, tokenize='porter unicode61');
"""


def chunk_markdown(text: str, max_words: int = 180, overlap: int = 30) -> list[str]:
    """Split on headings first (keeps procedures intact), then window long sections.
    Each window is prefixed with its heading so it stays self-describing."""
    sections = re.split(r"(?m)^(?=#{1,3} )", text)
    out: list[str] = []
    for sec in filter(str.strip, sections):
        heading = sec.splitlines()[0].lstrip("# ").strip()
        words = sec.split()
        step = max_words - overlap
        for start in range(0, max(len(words) - overlap, 1), step):
            body = " ".join(words[start : start + max_words])
            out.append(body if start == 0 else f"{heading}: {body}")
    return out


def build_chunks(manuals_dir: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for path in sorted(manuals_dir.glob("*.md")):
        for i, chunk in enumerate(chunk_markdown(path.read_text(encoding="utf-8"))):
            rows.append((f"{path.stem}::{i:03d}", path.name, chunk))
    return rows


def ingest(s: Settings) -> int:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    rows = build_chunks(s.manuals_dir)
    if not rows:
        raise SystemExit(f"no *.md files in {s.manuals_dir}")

    s.rag_db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(s.rag_db) as conn:
        conn.executescript(FTS_DDL)
        conn.executemany("INSERT INTO chunks VALUES (?,?,?)", rows)
        conn.executemany("INSERT INTO chunks_fts(text, chunk_id, source) VALUES (?,?,?)",
                         [(t, cid, src) for cid, src, t in rows])

    model = SentenceTransformer(s.embed_model)
    vecs = model.encode([t for _, _, t in rows], normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    qdrant = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=str(s.qdrant_path))
    if qdrant.collection_exists(s.collection):
        qdrant.delete_collection(s.collection)
    qdrant.create_collection(s.collection, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    qdrant.upsert(
        s.collection,
        points=[
            PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=v.tolist(),
                        payload={"chunk_id": cid, "source": src})
            for (cid, src, _), v in zip(rows, vecs, strict=True)
        ],
    )
    qdrant.close()
    log.info("indexed %d chunks from %s", len(rows), s.manuals_dir)
    return len(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest(get_settings())

import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from common.settings import Settings
from rag.ingest import FTS_DDL, chunk_markdown
from rag.retriever import Chunk, HybridRetriever, fts_match_query, pack_context, rrf_fuse


def test_rrf_rewards_agreement() -> None:
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["a"] == fused["b"] and fused["a"] > fused["c"] > 0
    assert "d" in fused


def test_rrf_deterministic_ties() -> None:
    assert [d for d, _ in rrf_fuse([["z"], ["y"]])] == ["y", "z"]


def test_fts_query_neutralises_operators() -> None:
    q = fts_match_query('descaler" OR NEAR(x y) * text:foo -bar')
    assert q is not None and all(part.startswith('"') and part.endswith('"') for part in q.split(" OR "))
    assert fts_match_query("?? !!") is None


def test_pack_context_caps() -> None:
    chunks = [Chunk(chunk_id=f"d::{i:03d}", source="d.md", text="x" * 2000, rerank_score=0.9) for i in range(8)]
    packed = pack_context(chunks, max_chunks=5, max_tokens=1500)  # 500 tokens each
    assert len(packed) == 3 and sum(len(c.text) for c in packed) / 4 <= 1500


def test_pack_context_truncates_oversized_first_chunk() -> None:
    big = Chunk(chunk_id="d::000", source="d.md", text="y" * 20_000, rerank_score=0.9)
    packed = pack_context([big], max_chunks=5, max_tokens=1500)
    assert len(packed) == 1 and len(packed[0].text) == 6000


def test_chunker_keeps_heading_context() -> None:
    md = "# Title\n\n## Section\n" + " ".join(f"w{i}" for i in range(400))
    chunks = chunk_markdown(md, max_words=100, overlap=20)
    assert len(chunks) > 3 and all(c.startswith(("Section", "## Section", "# Title")) for c in chunks)


@pytest.fixture()
def retriever_factory(tmp_path: Path):
    db = tmp_path / "rag.db"
    rows = [("m::000", "m.md", "descaler pressure must be 180 to 220 bar"),
            ("m::001", "m.md", "table roll bearings above 70 C indicate failure"),
            ("s::000", "s.md", "lockout tagout isolate every energy source")]
    with sqlite3.connect(db) as c:
        c.executescript(FTS_DDL)
        c.executemany("INSERT INTO chunks VALUES (?,?,?)", rows)
        c.executemany("INSERT INTO chunks_fts(text, chunk_id, source) VALUES (?,?,?)",
                      [(t, i, s) for i, s, t in rows])

    def make(score: float) -> HybridRetriever:
        s = Settings(rag_db=db)
        dense = lambda q, k: ["m::001", "s::000"]  # noqa: E731
        def rerank(q: str, texts: Sequence[str]) -> list[float]:
            return [score if "descaler" in t else score / 2 for t in texts]
        return HybridRetriever(s, dense, rerank)
    return make


def test_confident_hit_returns_cited_chunks(retriever_factory) -> None:
    r = retriever_factory(0.9).retrieve("descaler pressure")
    assert r.status == "ok" and r.chunks[0].chunk_id == "m::000"
    assert all(c.rerank_score >= 0.35 for c in r.chunks) and len(r.chunks) <= 5


def test_low_score_refuses_deterministically(retriever_factory) -> None:
    for _ in range(3):
        r = retriever_factory(0.30).retrieve("descaler pressure")
        assert r.status == "refused" and r.chunks == [] and r.top_score == pytest.approx(0.30)


def test_boundary_score_is_kept(retriever_factory) -> None:
    assert retriever_factory(0.35).retrieve("descaler").status == "ok"

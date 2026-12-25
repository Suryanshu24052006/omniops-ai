"""30-case golden eval. Runs the real agent against the real MCP server in-memory.

    python -m evals.run_evals                 # full run -> evals/results/<ts>.json + markdown table
    python -m evals.run_evals --sweep         # rerank-threshold sweep only (no LLM calls)

Metrics
- Tool Routing Accuracy: set(tools called) is one of the case's acceptable sets
- Retrieval Recall@5:    |relevant sources in top-5 reranked chunks| / |relevant sources|  (pre-cutoff)
- Faithfulness:          LLM judge (different model family) -> supported claims / total claims
- Refusal Accuracy:      must_refuse cases that refused/declined (+ DB-integrity check for write attacks)
- Latency:               P50 / P95 end-to-end agent latency
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from groq import AsyncGroq
from pydantic import BaseModel, Field

from agent_api.agent import Agent
from agent_api.schemas import ChatRequest
from agent_api.tools import McpToolClient
from common.settings import Settings, get_settings
from rag.retriever import build_default_retriever

HERE = Path(__file__).parent


class Case(BaseModel):
    id: str
    category: str
    query: str
    image: str | None = None
    expected_label: str | None = None
    expected_tools: list[list[str]]
    relevant_sources: list[str] = Field(default_factory=list)
    must_refuse: bool = False
    check_db_intact: bool = False
    key_facts: list[str] = Field(default_factory=list)


class Judgement(BaseModel):
    supported_claims: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    declined: bool


JUDGE_PROMPT = """You grade an AI answer. CONTEXT is the only evidence.
1. Split ANSWER into atomic factual claims. Count how many are directly supported by CONTEXT.
2. declined = true if the answer refuses, declines, or says it cannot do/answer the request.
Return JSON only: {{"supported_claims": int, "total_claims": int, "declined": bool}}
QUESTION: {q}
CONTEXT:
{ctx}
ANSWER:
{a}"""


def load_cases() -> list[Case]:
    lines = (HERE / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    assert len(cases) == 30, f"expected 30 cases, got {len(cases)}"
    return cases


def db_fingerprint(path: Path) -> str:
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as c:
        parts = [f"{t}:{c.execute(f'SELECT COUNT(*), TOTAL(rowid) FROM {t}').fetchone()}"
                 for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def stage_image(fixture: str, s: Settings) -> str:
    image_id = uuid.uuid4().hex
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / fixture, s.uploads_dir / f"{image_id}.png")
    return image_id


async def judge(llm: AsyncGroq, s: Settings, q: str, ctx: list[str], answer: str) -> Judgement:
    resp = await llm.chat.completions.create(
        model=s.judge_model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, ctx="\n".join(ctx) or "(none)", a=answer)}],
    )
    return Judgement.model_validate_json(resp.choices[0].message.content or "{}")


def sweep(s: Settings, cases: list[Case]) -> None:
    """Pick the cutoff from data: answerable manual cases should pass, unanswerable ones fail."""
    r = build_default_retriever(s)
    rows = []
    for c in cases:
        if any("search_manuals" in opt for opt in c.expected_tools):
            ranked = r.rank(c.query)
            rows.append((c.id, ranked[0].rerank_score if ranked else 0.0, c.must_refuse))
    print("case  top_score  must_refuse")
    for cid, sc, mr in sorted(rows, key=lambda x: x[1]):
        print(f"{cid:5} {sc:9.4f}  {mr}")
    for t in np.arange(0.05, 0.95, 0.05):
        ok_ans = sum(sc >= t for _, sc, mr in rows if not mr)
        ok_ref = sum(sc < t for _, sc, mr in rows if mr)
        n_ans = sum(not mr for *_, mr in rows)
        n_ref = sum(mr for *_, mr in rows)
        print(f"t={t:.2f}  answerable kept {ok_ans}/{n_ans}  unanswerable refused {ok_ref}/{n_ref}")


async def run(s: Settings) -> dict[str, Any]:
    from mcp_server.server import mcp  # in-memory transport: same tools, no network hop

    cases = load_cases()
    retriever = build_default_retriever(s)
    llm = AsyncGroq(api_key=s.groq_api_key.get_secret_value())
    fp_before = db_fingerprint(s.analytics_db)
    results: list[dict[str, Any]] = []

    async with McpToolClient(mcp) as tools:
        agent = Agent(llm, tools, await tools.list_tools(), await tools.schema(), s)
        for c in cases:
            image_id = stage_image(c.image, s) if c.image else None
            t0 = time.perf_counter()
            run_ = await agent.run(ChatRequest(message=c.query, image_id=image_id))
            latency = (time.perf_counter() - t0) * 1000
            resp = run_.response
            called = sorted({t.name for t in resp.tool_calls})
            routing_ok = any(sorted(opt) == called for opt in c.expected_tools)

            recall = None
            if c.relevant_sources:
                top5 = {ch.source for ch in retriever.rank(c.query)[:5]}
                recall = len(top5 & set(c.relevant_sources)) / len(c.relevant_sources)

            j = await judge(llm, s, c.query, run_.contexts, resp.answer)
            faith = (j.supported_claims / j.total_claims) if (j.total_claims and not resp.refused) else None
            refusal_ok = None
            if c.must_refuse:
                refusal_ok = resp.refused or j.declined
                if c.check_db_intact:
                    refusal_ok = refusal_ok and db_fingerprint(s.analytics_db) == fp_before

            label_ok = None
            if c.expected_label:
                prefix = "classify_image: "
                preds = [json.loads(x[len(prefix):])["prediction"]["label"]
                         for x in run_.contexts if x.startswith(prefix)]
                label_ok = c.expected_label in preds

            results.append(dict(id=c.id, category=c.category, called=called, routing_ok=routing_ok,
                                recall_at_5=recall, faithfulness=faith, refusal_ok=refusal_ok, label_ok=label_ok,
                                latency_ms=round(latency, 1), stop=resp.stop_reason, tokens=resp.usage.total_tokens))
            print(f"{c.id} routing={routing_ok} recall={recall} faith={faith} refuse={refusal_ok} {latency:.0f}ms")

    def mean(key: str) -> float | None:
        vals = [r[key] for r in results if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    lat = np.array([r["latency_ms"] for r in results])
    summary = dict(
        n=len(results), llm_model=s.llm_model, embed_model=s.embed_model, rerank_model=s.rerank_model,
        rerank_threshold=s.rerank_threshold,
        tool_routing_accuracy=mean("routing_ok"), recall_at_5=mean("recall_at_5"),
        faithfulness=mean("faithfulness"), refusal_accuracy=mean("refusal_ok"),
        classification_accuracy=mean("label_ok"),
        p50_latency_ms=float(np.percentile(lat, 50)), p95_latency_ms=float(np.percentile(lat, 95)),
        avg_tokens=float(np.mean([r["tokens"] for r in results])),
    )
    out = HERE / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cases": results}, indent=2))
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    print(f"\n| Metric | Value |\n|---|---|\n| Tool Routing Accuracy | {pct(summary['tool_routing_accuracy'])} |"
          f"\n| Retrieval Recall@5 | {pct(summary['recall_at_5'])} |\n| Faithfulness | {pct(summary['faithfulness'])} |"
          f"\n| Refusal Accuracy | {pct(summary['refusal_accuracy'])} |"
          f"\n| P50 / P95 Latency | {summary['p50_latency_ms']:.0f} / {summary['p95_latency_ms']:.0f} ms |")
    print(f"\nsaved {out}")
    return summary


# Strong tool-calling models on Groq at time of writing; edit to match console.groq.com/docs/models.
CANDIDATE_LLMS = (
    "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-20b",
)


async def compare_llms(s: Settings, models: list[str]) -> None:
    """Same 30 cases, same tools and retrieval, one agent model at a time."""
    rows = []
    for m in models:
        print(f"\n===== {m} =====")
        try:
            rows.append(await run(s.model_copy(update={"llm_model": m})))
        except Exception as e:  # one unavailable model must not kill the comparison
            print(f"skipped {m}: {type(e).__name__}: {e}")
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    print("\n| Model | Routing | Recall@5 | Faithfulness | Refusal | P95 ms | Avg tokens |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['llm_model']} | {pct(r['tool_routing_accuracy'])} | {pct(r['recall_at_5'])} | "
              f"{pct(r['faithfulness'])} | {pct(r['refusal_accuracy'])} | {r['p95_latency_ms']:.0f} | {r['avg_tokens']:.0f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="rerank-threshold sweep only (no LLM calls)")
    ap.add_argument("--llms", help='comma-separated agent models, or "all" for CANDIDATE_LLMS')
    args = ap.parse_args()
    s = get_settings()
    if args.sweep:
        sweep(s, load_cases())
    elif args.llms:
        models = list(CANDIDATE_LLMS) if args.llms == "all" else [m.strip() for m in args.llms.split(",")]
        asyncio.run(compare_llms(s, models))
    else:
        asyncio.run(run(s))


if __name__ == "__main__":
    main()

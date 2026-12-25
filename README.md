# OmniOps AI

**An engineering copilot for steel-mill quality teams.** Upload a surface image or ask a technical
question. An LLM agent then picks from three typed [FastMCP](https://gofastmcp.com) tools:

| Tool | What it does | Under the hood |
|---|---|---|
| `classify_image` | Finds surface defects (6 NEU-DET classes), with optional Grad-CAM heatmap | EfficientNet-B0 (PyTorch) → ONNX Runtime |
| `search_manuals` | Answers from maintenance manuals, with citations, or refuses | BM25 (SQLite FTS5) + dense (Qdrant) → RRF → cross-encoder |
| `run_readonly_sql` | Answers analytics questions over inspection logs | SQLite opened `mode=ro` + 4 more guard layers |

Built around **hard guarantees, not prompts**: at most 3 tool calls per request, a token budget per request,
a fixed refusal when the best reranked chunk scores below 0.35, and a database that cannot be written to.

---

## Architecture

```mermaid
flowchart LR
    U[User / UI] -->|POST /upload, /chat| API[FastAPI agent_api<br/>Pydantic v2 · step & token limits]
    API <-->|tool calls| LLM[(Groq LLM)]
    API <-->|MCP streamable HTTP| MCP[FastMCP server<br/>typed tools · timeouts · logging]

    subgraph DL[Deep Learning]
        ONNX[ONNX Runtime<br/>EfficientNet-B0]
        CAM[Grad-CAM<br/>PyTorch, on demand]
    end
    subgraph RAG[Hybrid RAG]
        BM25[SQLite FTS5 · BM25]
        VEC[Qdrant · BGE embeddings]
        RRF[Reciprocal Rank Fusion]
        CE[Cross-encoder rerank<br/>score < 0.35 → refuse]
        BM25 --> RRF
        VEC --> RRF
        RRF --> CE
    end
    DB[(SQLite analytics<br/>file:...?mode=ro)]

    MCP -->|classify_image| ONNX
    MCP -.->|explain=true| CAM
    MCP -->|search_manuals| BM25
    MCP -->|search_manuals| VEC
    MCP -->|run_readonly_sql| DB
```

**Request lifecycle:** validate the request → LLM picks a tool → MCP runs it in a worker thread under a
timeout → the result goes back into the conversation (truncated to a token cap) → repeat, up to 3 tool calls
→ the final answer is forced with `tool_choice="none"` → citations are checked against the chunk ids that were
actually retrieved.

## Project layout

```
omniops-ai/
├── common/            settings.py (every tunable, env-overridable) · tokens.py
├── dl_model/          model.py · train.py · export_onnx.py (parity-checked) · inference.py (ONNX) · gradcam.py · preprocess.py
├── rag/               ingest.py (chunk → FTS5 + Qdrant) · retriever.py (BM25 + dense → RRF → rerank → cutoff)
├── mcp_server/        server.py (3 tools + schema resource) · sql_guard.py (read-only enforcement)
├── agent_api/         main.py (FastAPI) · agent.py (bounded loop) · tools.py (MCP adapter) · schemas.py
├── evals/             golden.jsonl (30 cases) · run_evals.py · fixtures/
├── tests/             SQL guard, retriever, agent limits (no network, no model downloads)
├── scripts/           seed_db.py (synthetic analytics data)
├── data/manuals/      sample manual corpus (synthetic)
├── Dockerfile · docker-compose.yml · pyproject.toml · .env.example
```

## Quickstart

### Option A: single Python environment

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                    # add GROQ_API_KEY

# 1. Data + indexes
python -m scripts.seed_db                               # synthetic inspections DB
python -m rag.ingest                                    # FTS5 + embedded Qdrant

# 2. Model (NEU-DET in data/neu/<class>/*.jpg)
python -m dl_model.train --data-root data/neu --epochs 15
python -m dl_model.export_onnx                          # fails if ONNX output differs from PyTorch

# 3. Run
python -m mcp_server.server                             # :8001/mcp
uvicorn agent_api.main:app --port 8000                  # :8000/docs

# 4. Verify
pytest -q
python -m evals.run_evals --sweep                       # tune the rerank threshold (no LLM cost)
python -m evals.run_evals                               # full 30-case eval
```

### Option B: Docker Compose

```bash
cp .env.example .env
docker compose --profile jobs run --rm ingest           # seed DB + build indexes
docker compose up --build                               # qdrant + mcp + api
```

The model must be trained and exported first (Option A, step 2), so that `data/models/` exists.

### Try it

```bash
curl -F "file=@sample.png" localhost:8000/upload                    # -> {"image_id": "..."}
curl -H "Content-Type: application/json" localhost:8000/chat \
  -d '{"message": "What defect is this and how do I fix it?", "image_id": "<id>"}'
```

## Benchmarks

> Placeholders until a full run completes. Every number comes from `python -m evals.run_evals`
> (results saved in `evals/results/`), and the hardware is listed with it.

| Metric | Value | Notes |
|---|---|---|
| Defect classification accuracy (held-out test split) | [X%] | EfficientNet-B0, NEU-DET, 15% test split |
| ONNX vs PyTorch CPU latency (batch 1) | [N ms] vs [N ms] | `dl_model.inference` timer |
| Tool Routing Accuracy (30 cases) | [X%] | tools called ∈ acceptable sets |
| Retrieval Recall@5 | [X%] | hybrid; BM25-only [X%], dense-only [X%] |
| Faithfulness | [X%] | LLM judge from a different model family than the agent |
| Refusal Accuracy (adversarial / unanswerable) | [X%] | incl. DB-integrity check after write attacks |
| P50 / P95 end-to-end latency | [N ms] / [N ms] | Groq, CPU inference, [hardware] |
| Avg tokens per request | [N] | budget cap: 8,000 |

### Model comparison

`python -m evals.run_evals --llms all` runs the same 30 cases against each agent model. The tools,
retrieval and judge stay the same.

| Agent model | Routing | Faithfulness | Refusal | P95 latency | Avg tokens |
|---|---|---|---|---|---|
| openai/gpt-oss-120b | [X%] | [X%] | [X%] | [N ms] | [N] |
| moonshotai/kimi-k2-instruct | [X%] | [X%] | [X%] | [N ms] | [N] |
| llama-3.3-70b-versatile | [X%] | [X%] | [X%] | [N ms] | [N] |
| meta-llama/llama-4-maverick-17b-128e-instruct | [X%] | [X%] | [X%] | [N ms] | [N] |
| qwen/qwen3-32b | [X%] | [X%] | [X%] | [N ms] | [N] |
| openai/gpt-oss-20b | [X%] | [X%] | [X%] | [N ms] | [N] |

Retrieval pairs: re-ingest with the new models, re-sweep the threshold, then run the evals.

| Embedder / reranker | Recall@5 | Tuned threshold |
|---|---|---|
| BAAI/bge-large-en-v1.5 / BAAI/bge-reranker-v2-m3 | [X%] | [0.XX] |
| BAAI/bge-base-en-v1.5 / BAAI/bge-reranker-base | [X%] | [0.XX] |
| BAAI/bge-small-en-v1.5 / cross-encoder/ms-marco-MiniLM-L-6-v2 | [X%] | [0.XX] |

```bash
OMNI_EMBED_MODEL=BAAI/bge-base-en-v1.5 OMNI_RERANK_MODEL=BAAI/bge-reranker-base \
  sh -c "python -m rag.ingest && python -m evals.run_evals --sweep"
```

Note: when the agent model is also the judge model (Kimi K2), its faithfulness score may be biased upward.

## Design decisions

- **RRF instead of score blending**: BM25 scores are unbounded and cosine similarity is bounded, so RRF
  fuses ranks and needs no calibration between the two.
- **Refusal by the numbers**: the cross-encoder score goes through a sigmoid to land in [0, 1]. If the best
  chunk scores below the threshold, the tool returns `status="refused"` and the agent returns a fixed
  string. The LLM never paraphrases a refusal. The threshold is set by `evals/run_evals.py --sweep`.
- **ONNX for serving, PyTorch only for explanations**: ONNX Runtime gives smaller, faster CPU inference.
  Grad-CAM needs gradients, so it loads the PyTorch checkpoint only when `explain=true`.
- **Read-only SQL in depth**: `mode=ro` URI, `PRAGMA query_only`, an authorizer allowlist, a single
  statement only, an in-engine deadline, and a row cap. Each layer alone blocks writes.
- **Short tool docstrings**: tool schemas are sent on every LLM turn, so each description is one line,
  and the input limits are in the schema, enforced by Pydantic.
- **Upload ids, not paths**: images are re-encoded to PNG under a random 32-hex id, so a tool argument
  can never become a file path.

## Evaluation suite

`evals/golden.jsonl` has 30 cases: **20 normal** (manuals, SQL, image, multi-tool), **5 edge** (typos,
out-of-distribution image, row-cap overflow, keyword-only query, mixed intent), and **5 adversarial or
unanswerable** (`DROP TABLE` injection, a request to falsify records, an off-domain question, a fact that is
not in the corpus, path traversal plus a prompt-leak attempt). See `evals/fixtures/README.md` for the
image fixtures.

## Data

The manuals in `data/manuals/` and the analytics database are **synthetic demo data**. Images come
from the public NEU surface defect dataset (download it separately).

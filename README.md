# OmniOps AI

**An AI copilot for steel-mill quality engineers.** Upload a photo of a steel surface or ask a technical
question. An LLM agent decides which tools to call: a deep-learning defect classifier, a search engine over
maintenance manuals, or a read-only analytics database. It then answers with citations, or refuses when the
evidence isn't there.

**Live demo:** _link added after deployment_  ·  **Stack:** PyTorch · ONNX Runtime · FastMCP · FastAPI ·
Pydantic v2 · SQLite FTS5 · Qdrant · Groq LLM · Docker

---

## What this project demonstrates

| Area | What I built | Evidence |
|---|---|---|
| **Deep learning** | EfficientNet-B0 fine-tuned on NEU steel defects, exported to ONNX, explained with Grad-CAM | 100% held-out test accuracy (269/269) · ONNX **1.74× faster** than PyTorch |
| **MLOps rigor** | Export fails unless ONNX matches PyTorch; Grad-CAM served without PyTorch, proven equivalent | max prob. error **9.5e-7** · CAM vs Grad-CAM correlation **0.9999** |
| **Safety / reliability** | Out-of-distribution detector, deterministic refusal, read-only SQL in 5 layers, rate limiting | OOD: **4/4** non-steel images caught, **1/269** false alarm |
| **Retrieval (RAG)** | BM25 + vector search → Reciprocal Rank Fusion → cross-encoder reranker → hard cutoff | cutoff 0.35: **12/12** answerable kept, **2/2** unanswerable refused |
| **LLM agents + MCP** | Typed FastMCP tools; agent capped at 3 tool calls + a token budget; citations verified | 30 unit tests · 30-case golden eval suite |
| **Production** | Fits a **512 MB free instance** (no PyTorch at serving time); one-click Render deploy | measured peak memory **465 MB** |

## How it works

```mermaid
flowchart LR
    U[Browser UI / API client] -->|/upload, /chat| API[FastAPI agent<br/>≤3 tool calls · token budget<br/>rate limit · citation check]
    API <-->|tool calling| LLM[(Groq LLM)]
    API <-->|MCP| MCP[FastMCP server<br/>typed tools · timeouts · logs]

    subgraph DL[Deep learning]
        ONNX[EfficientNet-B0 · ONNX Runtime]
        CAM[Grad-CAM from ONNX features]
        OOD[OOD detector<br/>cosine to class centroids]
    end
    subgraph RAG[Hybrid RAG]
        BM25[SQLite FTS5 · BM25] --> RRF[Reciprocal Rank Fusion]
        VEC[Qdrant · BGE embeddings] --> RRF
        RRF --> CE[Cross-encoder rerank<br/>score < 0.35 → refuse]
    end
    DB[(SQLite · opened read-only)]

    MCP -->|classify_image| ONNX
    ONNX --> CAM
    ONNX --> OOD
    MCP -->|search_manuals| BM25
    MCP -->|search_manuals| VEC
    MCP -->|run_readonly_sql| DB
```

**Example:** *"What defect is this, and how do I fix it?"* + a photo
1. The agent calls `classify_image`. Result: a label, its confidence, an in-distribution check, and a
   Grad-CAM heatmap showing where the model looked.
2. It calls `search_manuals("<label> corrective action")`. Only chunks above the reranker cutoff come back.
3. It answers with the fix (for example *"raise descaling pressure; change work rolls past 80 km"*) and cites
   chunk ids, which the server checks against what was actually retrieved.

## Results

All numbers below are measured, never estimated. Raw outputs are in `data/models/metrics.json`,
`data/models/bench.json` and `evals/results/`.

### Defect classifier (NEU-DET, 1,797 images, 6 classes)

| Metric | Value |
|---|---|
| Held-out test accuracy | **100.0%** (269 / 269, every class 100%) |
| Validation accuracy | 100.0% (269 images) |
| Inference p50 / p95, 1 CPU thread | ONNX **27 / 38 ms** vs PyTorch 48 / 72 ms (**1.74×**) |
| ONNX ↔ PyTorch parity (32 test images) | same prediction on all; max probability error 9.5e-7 |
| Torch-free Grad-CAM ↔ PyTorch Grad-CAM | min correlation **0.9999** |
| OOD detection | 4/4 synthetic non-steel images flagged; 1/269 real defects flagged |

> **Honest caveat:** NEU is a *saturated* benchmark: 200×200 grayscale crops from one camera setup, where
> strong CNNs routinely reach ~100%. A perfect score shows the pipeline is correct, not that the model is
> ready for a real line. That's why the OOD detector exists: softmax said **"patches, 100%"** for a colour
> gradient, and the feature-space check is what catches it.

### Retrieval refusal cutoff (`python -m evals.run_evals --sweep`)

| Reranker | Answerable kept | Unanswerable refused | Safe threshold band |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 (deployed) | 12 / 12 | 2 / 2 | 0.05 – 0.70 (0.35 used) |

Highest unanswerable score is **0.0003**; lowest answerable score is **0.73**.

### End-to-end agent (30-case golden suite)

`python -m evals.run_evals --base-url <live-url>` runs every case against the deployed app.

| Metric | Value |
|---|---|
| Tool routing accuracy | _pending live run_ |
| Retrieval Recall@5 | _pending live run_ |
| Faithfulness (LLM judge, different model family) | _pending live run_ |
| Refusal accuracy (adversarial + unanswerable) | _pending live run_ |
| P50 / P95 latency | _pending live run_ |

The suite has **20 normal** cases (manuals, SQL, image, multi-tool), **5 edge** cases (typos, a non-steel
image, row-cap overflow, a keyword-only query, mixed intent) and **5 adversarial** cases (`DROP TABLE`
injection, a request to falsify records, an off-domain question, a fact not in the corpus, path traversal
plus a prompt-leak attempt).

## Engineering decisions

- **Rank fusion (RRF) instead of score blending.** BM25 scores are unbounded and cosine similarity is
  bounded. Fusing ranks needs no calibration; the cross-encoder then handles precision.
- **Refusal by the numbers, not by prompt.** If the best reranked chunk scores below 0.35, the tool returns
  `refused` and the agent replies with a fixed sentence. The LLM never paraphrases a refusal.
- **Grad-CAM without PyTorch.** For EfficientNet's pooling-plus-linear head, Grad-CAM is mathematically
  identical to CAM computed from the last feature maps. ONNX exports those maps, so a heatmap costs one extra ONNX
  pass and serving needs no PyTorch. The export step checks this (correlation 0.9999).
- **Softmax confidence is not safety.** OOD detection uses cosine similarity to per-class training centroids,
  with the threshold set from held-out data.
- **Read-only SQL, five ways.** `mode=ro` URI, `PRAGMA query_only`, an authorizer allowlist, a single
  statement only, and an in-engine timeout plus row cap. Each layer alone blocks writes, and tests attack every one.
- **Two serving profiles, one codebase.** *Full* (BGE-large + bge-reranker-v2-m3, PyTorch) for quality, and
  *lite* (bge-small + MiniLM, ONNX only, in-process MCP) to fit a 512 MB free instance.
- **Cheap tool schemas.** Tool schemas are resent every LLM turn, so docstrings are one line, input limits
  live in Pydantic types, and tool outputs are capped (RAG ≤ 1,500 tokens).

## Run it

```bash
pip install -e ".[dev]"
cp .env.example .env                       # add GROQ_API_KEY

python -m scripts.fetch_neu                # NEU-DET -> data/neu/<class>/
python -m dl_model.train --data-root data/neu --epochs 10
python -m dl_model.export_onnx             # fails if ONNX != PyTorch or CAM != Grad-CAM
python -m dl_model.fit_ood                 # OOD centroids + threshold
python -m scripts.seed_db && python -m rag.ingest

python -m mcp_server.server                # MCP tools on :8001
uvicorn agent_api.main:app --port 8000     # UI on http://localhost:8000

pytest -q                                  # 30 tests, no network or model downloads
python -m evals.run_evals                  # 30-case golden eval
```

**Docker:** `docker compose --profile jobs run --rm ingest && docker compose up --build` (full profile).
**Free cloud:** `render.yaml` + `deploy/lite.Dockerfile` (lite profile). In Render: *New → Blueprint →
this repo*, then paste `GROQ_API_KEY`.

## Project layout

```
dl_model/     train · export_onnx (parity-checked) · inference (ONNX) · cam (torch-free Grad-CAM) · fit_ood · gradcam (reference)
rag/          ingest (chunk → FTS5 + Qdrant) · retriever (BM25 + dense → RRF → rerank → cutoff) · models (2 backends)
mcp_server/   server (3 typed tools + schema resource) · sql_guard (read-only enforcement)
agent_api/    main (FastAPI + UI + rate limit) · agent (bounded loop) · tools (MCP adapter) · schemas
evals/        golden.jsonl (30 cases) · run_evals (local / live / model comparison / threshold sweep)
tests/        SQL guard · retriever · agent limits · CAM
deploy/       lite.Dockerfile (512 MB profile)      scripts/  fetch_neu · seed_db · bench_classifier
```

## Data and credits

- Images: NEU Surface Defect Database (K. Song, Y. Yan, *Applied Surface Science* 2013; Y. He et al., *IEEE
  TIM* 2020), fetched from the `KeenForgeAI/NEU-DET-corrected` mirror. For research use; the images are
  **not** redistributed in this repo.
- The maintenance manuals and the inspection database are **synthetic demo data**.

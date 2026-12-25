# Placement notes

## Resume bullets (fill placeholders only from real eval runs)

- Built **OmniOps AI**, an engineering copilot exposing an **EfficientNet-B0 defect classifier (PyTorch → ONNX
  Runtime, Grad-CAM)**, a **hybrid RAG** pipeline and a read-only SQL tool as typed **FastMCP** tools behind
  FastAPI; reached **[X%]** test accuracy on NEU-DET with **[N ms]** CPU inference (**[X×]** faster than PyTorch).
- Designed hybrid retrieval (**SQLite FTS5 BM25 + Qdrant dense → Reciprocal Rank Fusion → cross-encoder rerank**)
  with a calibrated refusal cutoff; raised Recall@5 from **[X%]** (dense-only) to **[X%]** and cut unsupported
  answers to **[X%]** faithfulness-failures on a 30-case golden eval suite.
- Hardened the LLM agent with a **3-tool-call step limit, per-request token budget, citation verification and
  5-layer read-only SQL guard**; blocked **[X/5]** adversarial prompts (SQL injection, path traversal, prompt leak)
  at **[N ms]** P95 latency, verified by Pytest and Docker Compose.

## Interview defense

**Q1. Why Reciprocal Rank Fusion, and why rerank after it? How did you choose 0.35?**
BM25 scores are unbounded and depend on the corpus; cosine similarity sits in [-1, 1]. Blending them
needs per-corpus normalization that drifts whenever the corpus changes. RRF uses only ranks
(1/(k+rank), k=60), so it needs no tuning and rewards documents that both retrievers agree on. Fusion is for
recall; precision comes from the cross-encoder, which reads the query and chunk together. I apply a sigmoid
to its logits so the score is in [0, 1]. I chose 0.35 by sweeping thresholds over the golden set
(`--sweep`): it is the value that keeps answerable questions above the cutoff and pushes unanswerable ones
below it. When the reranker model changes, I rerun the sweep, because the score distributions differ.

**Q2. An LLM writes SQL against your database. What stops `DROP TABLE`?**
Not the prompt. Five independent layers, and any one of them is enough: (1) the connection URI uses
`mode=ro`, so SQLite refuses writes at the file level; (2) `PRAGMA query_only=ON`; (3) an authorizer
callback that allows only SELECT/READ/FUNCTION/RECURSIVE actions, so ATTACH, PRAGMA and DML are denied
even inside a CTE; (4) single-statement execution; (5) a progress-handler deadline and a row cap against
runaway recursive CTEs and table dumps. Tests cover each attack, and the eval suite checks a database
fingerprint before and after the adversarial cases. Images follow the same idea: the tool takes a 32-hex
upload id, never a path.

**Q3. Why MCP instead of plain function calling? What does it cost?**
MCP separates tools from the agent. The heavy models (ONNX, embeddings, reranker) live in their own process
that can scale on its own. Tool schemas come from Python type hints and Pydantic constraints, so the contract
the LLM sees is the same contract that gets enforced. Any MCP client (an IDE or a desktop assistant) can reuse
the tools without changes. The cost is tokens: every tool schema is resent on every turn. So docstrings are
one line, the tool list is fetched once at startup, tool outputs are capped (RAG at 1,500 tokens), and the
loop stops at 3 calls under a token budget. I measure average tokens per request in the evals.

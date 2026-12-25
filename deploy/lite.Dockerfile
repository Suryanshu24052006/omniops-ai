# "Lite" serving image: no PyTorch, single process, fits a 512 MB free instance (Render free tier).
#   - classifier + Grad-CAM: ONNX Runtime (CAM from exported feature maps, see dl_model/cam.py)
#   - embeddings + reranker:  fastembed ONNX models (bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2)
#   - MCP server:             hosted in-process by the API (FastMCP in-memory transport)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMNI_EMBED_BACKEND=fastembed \
    OMNI_EMBED_MODEL=BAAI/bge-small-en-v1.5 \
    OMNI_RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 \
    OMNI_MCP_URL=inprocess \
    OMNI_ORT_THREADS=1 \
    OMNI_CANDIDATE_K=8 \
    MALLOC_ARENA_MAX=2 \
    FASTEMBED_CACHE_PATH=/app/.fastembed

RUN useradd -m -u 1000 app
WORKDIR /app

RUN pip install "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9" "pydantic>=2.8" \
    "pydantic-settings>=2.4" "fastmcp>=2.10,<3" "groq>=0.11" "numpy>=1.26" "pillow>=10.4" \
    "onnxruntime>=1.18" "qdrant-client>=1.12" "fastembed>=0.5"

COPY --chown=app . /app
# WORKDIR creates /app as root and COPY --chown only covers copied files: give the dir itself
# to the runtime user so it can create the model cache and uploads folder.
RUN mkdir -p /app/.fastembed /app/data/uploads && chown -R app:app /app
USER app

# Bake DB, both indexes and model weights into the image: no downloads at request time.
RUN python -m scripts.seed_db && python -m rag.ingest \
 && python -c "from rag.models import load_text_models; from common.settings import get_settings; load_text_models(get_settings())"

CMD ["sh", "-c", "uvicorn agent_api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf
WORKDIR /app

# CPU-only torch keeps the image ~4x smaller than the default CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY pyproject.toml ./
RUN pip install "fastapi>=0.115" "uvicorn[standard]>=0.30" "python-multipart>=0.0.9" "pydantic>=2.8" \
    "pydantic-settings>=2.4" "fastmcp>=2.10,<3" "groq>=0.11" "numpy>=1.26" "pillow>=10.4" \
    "onnxruntime>=1.18" "qdrant-client>=1.12" "sentence-transformers>=4.0" "onnx>=1.16"

COPY common ./common
COPY dl_model ./dl_model
COPY rag ./rag
COPY mcp_server ./mcp_server
COPY agent_api ./agent_api
COPY evals ./evals
COPY scripts ./scripts

RUN useradd --create-home app && mkdir -p /app/data /app/.hf && chown -R app /app
USER app

"""FastAPI front door.  uvicorn agent_api.main:app --port 8000"""
from __future__ import annotations

import io
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from groq import AsyncGroq
from PIL import Image, UnidentifiedImageError

from agent_api.agent import Agent
from agent_api.schemas import ChatRequest, ChatResponse, UploadResponse
from agent_api.tools import McpToolClient
from common.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
S = get_settings()
Image.MAX_IMAGE_PIXELS = 25_000_000  # decompression-bomb guard


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not S.groq_api_key.get_secret_value():
        raise RuntimeError("GROQ_API_KEY is not set")
    S.uploads_dir.mkdir(parents=True, exist_ok=True)
    llm = AsyncGroq(api_key=S.groq_api_key.get_secret_value(), max_retries=2, timeout=30)
    async with McpToolClient(S.mcp_url) as tools:
        specs = await tools.list_tools()      # fetched once: schema tokens are a fixed, known cost
        schema = await tools.schema()
        app.state.agent = Agent(llm, tools, specs, schema, S)
        yield
    await llm.close()


app = FastAPI(title="OmniOps AI", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile) -> UploadResponse:
    raw = await file.read(S.max_upload_bytes + 1)
    if len(raw) > S.max_upload_bytes:
        raise HTTPException(413, "image larger than limit")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()                     # structural check
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(415, "not a valid image") from e
    image_id = uuid.uuid4().hex
    img.save(S.uploads_dir / f"{image_id}.png")  # re-encode: strips EXIF / polyglot payloads
    return UploadResponse(image_id=image_id, width=img.width, height=img.height)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    if req.image_id and not (S.uploads_dir / f"{req.image_id}.png").is_file():
        raise HTTPException(404, "unknown image_id")
    run = await request.app.state.agent.run(req)
    return run.response

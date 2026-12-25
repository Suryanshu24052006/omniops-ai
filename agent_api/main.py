"""FastAPI front door.  uvicorn agent_api.main:app --port 8000"""
from __future__ import annotations

import hashlib
import io
import logging
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from groq import AsyncGroq
from PIL import Image, UnidentifiedImageError

from agent_api.agent import Agent
from agent_api.schemas import IMAGE_ID_PATTERN, ChatRequest, ChatResponse, UploadResponse
from agent_api.tools import McpToolClient
from common.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
S = get_settings()
Image.MAX_IMAGE_PIXELS = 25_000_000  # decompression-bomb guard
STATIC = Path(__file__).parent / "static"


class RateLimiter:
    """Sliding-window limit per client IP: a public demo must not drain the LLM budget."""

    def __init__(self, max_requests: int, window_s: float) -> None:
        self.max, self.window = max_requests, window_s
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, request: Request) -> None:
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
        now = time.monotonic()
        q = self.hits[ip]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.max:
            raise HTTPException(429, f"rate limit: {self.max} requests per {int(self.window)}s")
        q.append(now)


limiter = RateLimiter(S.rate_limit_requests, S.rate_limit_window_s)


def db_fingerprint() -> str:
    """Hash of row counts per table, opened read-only: proves write attacks changed nothing."""
    with sqlite3.connect(f"{S.analytics_db.resolve().as_uri()}?mode=ro", uri=True) as c:
        tables = [t for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        parts = [f"{t}:{c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}" for t in tables]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not S.groq_api_key.get_secret_value():
        raise RuntimeError("GROQ_API_KEY is not set")
    S.uploads_dir.mkdir(parents=True, exist_ok=True)
    llm = AsyncGroq(api_key=S.groq_api_key.get_secret_value(), max_retries=2, timeout=60)
    target: object = S.mcp_url
    if S.mcp_url == "inprocess":
        # Single-process mode for small hosts: same MCP server and tools, in-memory transport.
        import asyncio

        from mcp_server.server import mcp, warm
        await asyncio.to_thread(warm)
        target = mcp
    async with McpToolClient(target) as tools:
        specs = await tools.list_tools()      # fetched once: schema tokens are a fixed, known cost
        schema = await tools.schema()
        app.state.agent = Agent(llm, tools, specs, schema, S)
        yield
    await llm.close()


app = FastAPI(title="OmniOps AI", version="1.1.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "llm_model": S.llm_model, "db_fingerprint": db_fingerprint()}


@app.get("/images/{image_id}", include_in_schema=False)
async def get_image(image_id: str) -> FileResponse:
    import re
    if not re.fullmatch(IMAGE_ID_PATTERN, image_id):
        raise HTTPException(404)
    path = S.uploads_dir / f"{image_id}.png"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/png")


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile, request: Request) -> UploadResponse:
    limiter.check(request)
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
    limiter.check(request)
    if req.image_id and not (S.uploads_dir / f"{req.image_id}.png").is_file():
        raise HTTPException(404, "unknown image_id")
    run = await request.app.state.agent.run(req)
    return run.response

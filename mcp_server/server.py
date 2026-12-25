"""OmniOps FastMCP server: 3 typed tools + 1 schema resource.

    python -m mcp_server.server            # streamable HTTP on :8001/mcp
    fastmcp dev mcp_server/server.py       # MCP Inspector

Design rules:
- Docstrings are 1 line: they ship in the tool schema on EVERY LLM turn (token cost).
- Inputs are constrained by Pydantic (Annotated + Field) -> the LLM sees the limits in the schema
  and bad calls fail validation before touching a model or the DB.
- Every tool runs in a worker thread under a timeout; internal errors are logged with a request id
  and surfaced as a short ToolError (no stack traces / paths leak to the LLM).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Annotated, TypeVar

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from PIL import Image
from pydantic import BaseModel, Field

from common.settings import get_settings
from dl_model.inference import OnnxClassifier, Prediction
from mcp_server.sql_guard import SqlGuardError, SqlResult, run_readonly, schema_ddl
from rag.retriever import HybridRetriever, RetrievalResult, build_default_retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("omniops.mcp")
S = get_settings()
T = TypeVar("T")

mcp = FastMCP("omniops")

# 32 lowercase hex chars (uuid4().hex) -> can never be a path; no traversal possible.
ImageId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$", description="id returned by POST /upload")]


class ClassifyResult(BaseModel):
    image_id: str
    prediction: Prediction
    gradcam_image_id: str | None = None


# ---------- lazy singletons (first call pays load cost; warm() pre-loads at startup) ----------
@cache
def _classifier() -> OnnxClassifier:
    return OnnxClassifier(S.onnx_path, S.labels, threads=S.ort_threads)


@cache
def _retriever() -> HybridRetriever:
    return build_default_retriever(S)


@cache
def _gradcam():  # noqa: ANN202 - torch type stays out of module import
    from dl_model.gradcam import load_gradcam
    return load_gradcam(str(S.torch_ckpt), len(S.labels))


@contextmanager
def _span(tool: str, **fields: object) -> Iterator[None]:
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    status = "ok"
    try:
        yield
    except ToolError:
        status = "tool_error"
        raise
    except (TimeoutError, asyncio.TimeoutError) as e:
        status = "timeout"
        raise ToolError(f"{tool} timed out after {S.tool_timeout_s}s") from e
    except Exception as e:
        status = "internal_error"
        log.exception("tool=%s rid=%s failed", tool, rid)
        raise ToolError(f"{tool} failed (ref {rid})") from e
    finally:
        log.info("tool=%s rid=%s status=%s ms=%.1f %s", tool, rid, status,
                 (time.perf_counter() - t0) * 1000, fields)


async def _in_thread(fn: Callable[[], T]) -> T:
    # Note: wait_for cannot kill the worker thread; SQL has its own in-engine deadline,
    # and model calls are bounded by input size, so this is a response-time bound.
    return await asyncio.wait_for(asyncio.to_thread(fn), timeout=S.tool_timeout_s)


# ------------------------------------- tools -------------------------------------
@mcp.tool
async def classify_image(image_id: ImageId, explain: bool = False) -> ClassifyResult:
    """Classify a steel-surface defect image by upload id; explain=true adds a Grad-CAM heatmap."""
    with _span("classify_image", image_id=image_id, explain=explain):
        path = S.uploads_dir / f"{image_id}.png"
        if not path.is_file():
            raise ToolError(f"unknown image_id {image_id}")

        def work() -> ClassifyResult:
            with Image.open(path) as img:
                img.load()
            pred = _classifier().predict(img)
            cam_id = None
            if explain:
                from dl_model.gradcam import overlay
                cam, _ = _gradcam()(img, class_idx=S.labels.index(pred.label))
                cam_id = uuid.uuid4().hex
                overlay(img, cam).save(S.uploads_dir / f"{cam_id}.png")
            return ClassifyResult(image_id=image_id, prediction=pred, gradcam_image_id=cam_id)

        return await _in_thread(work)


@mcp.tool
async def search_manuals(query: Annotated[str, Field(min_length=3, max_length=300)]) -> RetrievalResult:
    """Hybrid search of maintenance manuals; returns <=5 cited chunks or status=refused."""
    with _span("search_manuals", q=query[:80]):
        return await _in_thread(lambda: _retriever().retrieve(query))


@mcp.tool
async def run_readonly_sql(sql: Annotated[str, Field(min_length=8, max_length=2000)]) -> SqlResult:
    """Run ONE read-only SELECT on the inspections DB (schema: resource schema://analytics)."""
    with _span("run_readonly_sql", sql=sql[:120]):
        try:
            return await _in_thread(lambda: run_readonly(S.analytics_db, sql, S.sql_max_rows, S.sql_timeout_s))
        except SqlGuardError as e:
            raise ToolError(str(e)) from e   # actionable message -> LLM can fix its query


@mcp.resource("schema://analytics")
def analytics_schema() -> str:
    """DDL of the read-only analytics DB."""
    return schema_ddl(S.analytics_db)


def warm() -> None:
    """Pre-load models so the first user request is not a cold start."""
    for name, fn in (("classifier", _classifier), ("retriever", _retriever)):
        try:
            fn()
            log.info("warmed %s", name)
        except Exception:  # server still starts; tool returns a clean error until fixed
            log.exception("warm-up failed for %s", name)


if __name__ == "__main__":
    S.uploads_dir.mkdir(parents=True, exist_ok=True)
    warm()
    mcp.run(transport="http", host="0.0.0.0", port=8001)

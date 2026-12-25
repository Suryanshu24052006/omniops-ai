from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

IMAGE_ID_PATTERN = r"^[0-9a-f]{32}$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=2000)
    image_id: str | None = Field(default=None, pattern=IMAGE_ID_PATTERN)
    include_context: bool = False  # return tool evidence (used by the eval harness)


class ToolTrace(BaseModel):
    name: str
    arguments: dict[str, Any]
    ok: bool
    latency_ms: float
    error: str | None = None


class Usage(BaseModel):
    llm_calls: int = 0
    total_tokens: int = 0
    tool_calls: int = 0


class ChatResponse(BaseModel):
    answer: str
    refused: bool = False
    stop_reason: str  # "answer" | "refused" | "step_limit" | "token_budget" | "llm_error" | "out_of_scope"
    citations: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    gradcam_image_id: str | None = None
    context: list[str] | None = None
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    usage: Usage
    llm_model: str | None = None  # model that produced the final turn (fallbacks can switch it)
    latency_ms: float


class UploadResponse(BaseModel):
    image_id: str
    width: int
    height: int

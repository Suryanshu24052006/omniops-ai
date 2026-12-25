"""Thin adapter: FastMCP client -> OpenAI/Groq tool-calling format.

`target` may be a URL (prod: separate MCP process) or the FastMCP server object itself
(evals/tests: in-memory transport, no network).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from fastmcp import Client


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    data: dict[str, Any] | None
    text: str


class ToolClient(Protocol):
    async def list_tools(self) -> list[dict[str, Any]]: ...
    async def call(self, name: str, args: dict[str, Any], timeout: float) -> ToolOutcome: ...
    async def schema(self) -> str: ...


class McpToolClient:
    def __init__(self, target: Any) -> None:
        self._client = Client(target)

    async def __aenter__(self) -> McpToolClient:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.__aexit__(*exc)

    async def list_tools(self) -> list[dict[str, Any]]:
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
            for t in await self._client.list_tools()
        ]

    async def call(self, name: str, args: dict[str, Any], timeout: float) -> ToolOutcome:
        res = await self._client.call_tool(name, args, timeout=timeout, raise_on_error=False)
        text = "\n".join(getattr(c, "text", "") for c in res.content)
        return ToolOutcome(ok=not res.is_error, data=res.structured_content, text=text)

    async def schema(self) -> str:
        contents = await self._client.read_resource("schema://analytics")
        return getattr(contents[0], "text", "")

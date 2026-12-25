"""Agent guarantees with a fake LLM + fake tools: no network, no API key."""
import json
from types import SimpleNamespace as NS
from typing import Any

import pytest
from pydantic import ValidationError

from agent_api.agent import OUT_OF_SCOPE, REFUSAL, Agent
from agent_api.schemas import ChatRequest
from agent_api.tools import ToolOutcome
from common.settings import Settings


def tool_call(i: int, name: str, args: dict[str, Any]) -> NS:
    return NS(id=f"c{i}", function=NS(name=name, arguments=json.dumps(args)))


def completion(content: str = "", calls: list[NS] | None = None, tokens: int = 100) -> NS:
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))], usage=NS(total_tokens=tokens))


class FakeLLM:
    def __init__(self, script: list[NS]) -> None:
        self.script, self.requests = script, []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw: Any) -> NS:
        self.requests.append(kw)
        return self.script.pop(0) if self.script else completion("final")


class FakeTools:
    def __init__(self, outcome: ToolOutcome) -> None:
        self.outcome, self.calls = outcome, 0

    async def call(self, name: str, args: dict[str, Any], timeout: float) -> ToolOutcome:
        self.calls += 1
        return self.outcome


OK_CHUNKS = ToolOutcome(True, {"status": "ok", "chunks": [
    {"chunk_id": "m::000", "source": "m.md", "text": "180 to 220 bar", "rerank_score": 0.9}]}, "")


def make(llm: FakeLLM, tools: FakeTools, **over: Any) -> Agent:
    return Agent(llm, tools, [{"type": "function", "function": {"name": "search_manuals"}}], "", Settings(**over))


@pytest.mark.asyncio
async def test_never_more_than_three_tool_calls() -> None:
    greedy = [completion(calls=[tool_call(i * 10 + j, "search_manuals", {"query": "x"}) for j in range(2)])
              for i in range(10)]
    llm, tools = FakeLLM(greedy), FakeTools(OK_CHUNKS)
    run = await make(llm, tools).run(ChatRequest(message="q"))
    assert tools.calls == 3 and run.response.usage.tool_calls == 3
    assert llm.requests[-1]["tool_choice"] == "none"


@pytest.mark.asyncio
async def test_refusal_short_circuits_without_llm_paraphrase() -> None:
    llm = FakeLLM([completion(calls=[tool_call(1, "search_manuals", {"query": "gearbox"})])])
    tools = FakeTools(ToolOutcome(True, {"status": "refused", "chunks": []}, ""))
    run = await make(llm, tools).run(ChatRequest(message="gearbox vibration?"))
    assert run.response.refused and run.response.answer == REFUSAL and len(llm.requests) == 1


@pytest.mark.asyncio
async def test_token_budget_enforced() -> None:
    llm = FakeLLM([completion(calls=[tool_call(1, "search_manuals", {"query": "x"})], tokens=1950)])
    run = await make(llm, FakeTools(OK_CHUNKS), max_request_tokens=2000, max_output_tokens=64).run(
        ChatRequest(message="q"))
    assert run.response.stop_reason == "token_budget" and len(llm.requests) == 1


@pytest.mark.asyncio
async def test_hallucinated_citations_are_stripped() -> None:
    llm = FakeLLM([completion(calls=[tool_call(1, "search_manuals", {"query": "descaler"})]),
                   completion("Use 180-220 bar [m::000] per [fake::999].")])
    run = await make(llm, FakeTools(OK_CHUNKS)).run(ChatRequest(message="descaler?"))
    assert run.response.citations == ["m::000"] and "fake::999" not in run.response.answer


@pytest.mark.asyncio
async def test_fullwidth_bracket_citations_are_parsed_and_checked() -> None:
    llm = FakeLLM([completion(calls=[tool_call(1, "search_manuals", {"query": "descaler"})]),
                   completion("Use 180-220 bar \u3010m::000\u3011 per \u3010fake::999\u3011.")])
    run = await make(llm, FakeTools(OK_CHUNKS)).run(ChatRequest(message="descaler?"))
    assert run.response.citations == ["m::000"]
    assert "[m::000]" in run.response.answer and "fake::999" not in run.response.answer

@pytest.mark.asyncio
async def test_out_of_scope_reply_is_flagged_as_refusal() -> None:
    run = await make(FakeLLM([completion(OUT_OF_SCOPE)]), FakeTools(OK_CHUNKS)).run(ChatRequest(message="World Cup?"))
    assert run.response.refused and run.response.stop_reason == "out_of_scope"



class RateLimited(Exception):
    status_code = 429


@pytest.mark.asyncio
async def test_falls_back_to_next_model_on_rate_limit() -> None:
    llm = FakeLLM([completion("ok")])
    real_create = llm.create

    async def create(**kw: Any) -> NS:
        if kw["model"] == "big":
            raise RateLimited()
        return await real_create(**kw)

    llm.chat.completions.create = create
    run = await make(llm, FakeTools(OK_CHUNKS), llm_model="big", llm_fallback_models=("small",)).run(
        ChatRequest(message="q"))
    assert run.response.answer == "ok" and run.response.llm_model == "small"


def test_request_schema_is_strict() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", image_id="../../etc/passwd")
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", debug=True)  # type: ignore[call-arg]

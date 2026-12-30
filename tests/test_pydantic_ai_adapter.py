"""Pydantic AI capability adapter: side-effect blocking + record/replay."""

from __future__ import annotations

import os

import pytest

from tracetape import VCR, Kind, ReplayMismatch
from tracetape.storage import JsonlStore

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

pydantic_ai = pytest.importorskip("pydantic_ai")

from conftest import make_vcr  # noqa: E402
from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.messages import (  # noqa: E402
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402

from tracetape.adapters.pydantic_ai import (  # noqa: E402
    SideEffectBlockedError,
)


def _tool_return_count(messages: list[ModelMessage]) -> int:
    n = 0
    for m in messages:
        for p in getattr(m, "parts", ()):
            if p.part_kind == "tool-return":
                n += 1
    return n


def _scripted_tool_model() -> FunctionModel:
    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        n = _tool_return_count(messages)
        if n == 0:
            return ModelResponse(parts=[ToolCallPart("lookup_price", {"item": "widget"})])
        if n == 1:
            return ModelResponse(parts=[ToolCallPart("charge_card", {"amount": 9.99})])
        return ModelResponse(parts=[TextPart("purchase-complete")])

    return FunctionModel(model_fn)


def _make_agent(vcr: VCR, *, counters: dict[str, int]) -> Agent:
    cap = vcr.pydantic_ai(read_only_tools={"lookup_price"})
    agent = Agent(_scripted_tool_model(), capabilities=[cap])

    @agent.tool_plain
    def lookup_price(item: str) -> float:
        counters["read_only"] += 1
        return 9.99

    @agent.tool_plain
    def charge_card(amount: float) -> str:
        counters["side_effect"] += 1
        return f"charged:{amount}"

    return agent


@pytest.mark.asyncio
async def test_read_only_executes_side_effect_stubbed(store_root):
    v = make_vcr(store_root, "pai-unit", "record")
    cap = v.pydantic_ai(read_only_tools={"lookup_price"})
    agent = Agent(_scripted_tool_model(), capabilities=[cap])
    live = {"lookup": 0, "charge": 0}

    @agent.tool_plain
    def lookup_price(item: str) -> float:
        live["lookup"] += 1
        return 1.0

    @agent.tool_plain
    def charge_card(amount: float) -> str:
        live["charge"] += 1
        return "nope"

    with v.run():
        result = await agent.run("buy")
    assert result.output == "purchase-complete"
    assert live["lookup"] == 1
    assert live["charge"] == 0

    spans = {s.name: s for s in v.store.load("pai-unit").spans if s.kind == Kind.TOOL}
    assert spans["charge_card"].output["blocked"] is True
    assert spans["lookup_price"].output == 1.0


@pytest.mark.asyncio
async def test_on_blocked_error(store_root):
    v = make_vcr(store_root, "pai-err", "record")
    cap = v.pydantic_ai(read_only_tools=set(), on_blocked="error")

    async def handler(args):
        return "live"

    call = ToolCallPart("write_db", {"key": "x"})
    with v.run():
        with pytest.raises(SideEffectBlockedError):
            await cap.wrap_tool_execute(
                None, call=call, tool_def=None, args={"key": "x"}, handler=handler
            )

    span = [s for s in v.store.load("pai-err").spans if s.name == "write_db"][0]
    assert span.error is not None
    assert "SideEffectBlockedError" in span.error["type"]


@pytest.mark.asyncio
async def test_on_blocked_callable(store_root):
    v = make_vcr(store_root, "pai-cb", "record")
    cap = v.pydantic_ai(
        read_only_tools=set(),
        on_blocked=lambda name, args: {"custom": name, **args},
    )

    async def handler(args):
        raise AssertionError("must not run")

    call = ToolCallPart("emit", {"x": 1})
    with v.run():
        out = await cap.wrap_tool_execute(
            None, call=call, tool_def=None, args={"x": 1}, handler=handler
        )
    assert out == {"custom": "emit", "x": 1}


@pytest.mark.asyncio
async def test_replay_never_calls_live(store_root):
    counters = {"read_only": 0, "side_effect": 0}
    v = make_vcr(store_root, "pai-replay", "record")
    agent = _make_agent(v, counters=counters)
    with v.run():
        await agent.run("buy")
    assert counters == {"read_only": 1, "side_effect": 0}

    counters = {"read_only": 0, "side_effect": 0}
    v2 = make_vcr(store_root, "pai-replay", "replay")
    agent2 = _make_agent(v2, counters=counters)
    with v2.run():
        out = await agent2.run("buy")
    assert out.output == "purchase-complete"
    assert counters == {"read_only": 0, "side_effect": 0}


@pytest.mark.asyncio
async def test_replay_mismatch_on_args(store_root):
    v = make_vcr(store_root, "pai-mis", "record")
    cap = v.pydantic_ai(read_only_tools={"t"})
    call = ToolCallPart("t", {"a": 1})

    async def handler(args):
        return "ok"

    with v.run():
        await cap.wrap_tool_execute(None, call=call, tool_def=None, args={"a": 1}, handler=handler)

    v2 = make_vcr(store_root, "pai-mis", "replay")
    cap2 = v2.pydantic_ai(read_only_tools={"t"})
    call2 = ToolCallPart("t", {"a": 2})
    with pytest.raises(ReplayMismatch):
        with v2.run():
            await cap2.wrap_tool_execute(
                None, call=call2, tool_def=None, args={"a": 2}, handler=handler
            )


@pytest.mark.asyncio
async def test_agent_e2e_record_replay_cassette(store_root):
    counters = {"read_only": 0, "side_effect": 0}
    v = make_vcr(store_root, "pai-e2e", "record")
    agent = _make_agent(v, counters=counters)
    with v.run():
        recorded = await agent.run("buy widget")
    assert recorded.output == "purchase-complete"
    assert counters == {"read_only": 1, "side_effect": 0}

    run = v.store.load("pai-e2e")
    tool_spans = [s for s in run.spans if s.kind == Kind.TOOL]
    assert len(tool_spans) == 2
    assert JsonlStore(store_root).exists("pai-e2e")

    counters = {"read_only": 0, "side_effect": 0}
    v2 = make_vcr(store_root, "pai-e2e", "replay")
    agent2 = _make_agent(v2, counters=counters)
    with v2.run():
        replayed = await agent2.run("buy widget")
    assert replayed.output == recorded.output
    assert counters == {"read_only": 0, "side_effect": 0}


def test_missing_pydantic_ai_import(monkeypatch):
    import tracetape.adapters.pydantic_ai as mod

    monkeypatch.setattr(mod, "AbstractCapability", None)
    v = VCR("x", store_root="/tmp/tt-test", report=False)
    with pytest.raises(ImportError, match="pydantic-ai"):
        v.pydantic_ai()

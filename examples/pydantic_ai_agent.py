"""Real ``pydantic_ai.Agent`` + OpenAI HTTP model through ``tt run``.

The LLM traffic goes through TraceTape's local proxy (``OPENAI_BASE_URL``); tools
are recorded via ``vcr.pydantic_ai(read_only_tools={"get_order"})`` with
``refund_order`` blocked as a side effect during record.

    tt run pai-agent --openai-upstream http://127.0.0.1:9 -- \\
        python examples/pydantic_ai_agent.py
"""

from __future__ import annotations

import asyncio
import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from tracetape import VCR  # noqa: E402

FINAL_ANSWER = "Order 42 refunded successfully."

vcr = VCR("pai-agent")

_LIVE = {"get_order": 0, "refund_order": 0}


def _openai_model():
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    base = os.environ["OPENAI_BASE_URL"]
    api_key = os.environ.get("OPENAI_API_KEY", "tt-record")
    provider = OpenAIProvider(base_url=base, api_key=api_key)
    return OpenAIChatModel("gpt-4o-mini", provider=provider)


async def _run(*, stream: bool) -> str:
    from pydantic_ai import Agent

    cap = vcr.pydantic_ai(read_only_tools={"get_order"})
    agent = Agent(_openai_model(), capabilities=[cap])

    @agent.tool_plain
    def get_order(order_id: str) -> dict:
        _LIVE["get_order"] += 1
        return {"order_id": order_id, "status": "shipped", "total": 9.99}

    @agent.tool_plain
    def refund_order(order_id: str, amount: float) -> str:
        _LIVE["refund_order"] += 1
        return f"live-refund:{order_id}:{amount}"

    prompt = os.environ.get("TRACETAPE_AGENT_PROMPT", "Refund order 42 for the customer.")
    with vcr.run():
        if stream:
            async with agent.run_stream(prompt) as streamed:
                out = await streamed.get_output()
        else:
            result = await agent.run(prompt)
            out = result.output
    return str(out)


async def main() -> None:
    stream = os.environ.get("TRACETAPE_AGENT_STREAM", "").lower() in ("1", "true", "yes")
    output = await _run(stream=stream)
    print(f"TT_GET_ORDER_COUNT={_LIVE['get_order']}")
    print(f"TT_REFUND_ORDER_COUNT={_LIVE['refund_order']}")
    print(f"TT_OUTPUT={output}")


if __name__ == "__main__":
    asyncio.run(main())

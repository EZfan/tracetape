"""Release-research mini-agent: 3 LLM calls + 2 tool calls.

Runs **fully offline** (no API key, no network) via ``stub_llm`` — while still
exercising the real ``openai`` SDK and the real TraceTape OpenAI adapter. Set
``OPENAI_API_KEY`` to make real calls instead.

    tt record release -- python examples/release_agent.py
    tt replay release -- python examples/release_agent.py     # 0 upstream calls
    tt inspect release                                       # 3 llm + 2 tool
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stub_llm import StubOpenAITransport  # noqa: E402

from tracetape import VCR  # noqa: E402

vcr = VCR("release")  # mode + name from TRACETAPE_MODE / TRACETAPE_RUN


@vcr.tool
def github_release(repo: str) -> str:
    return f"v2.0.0 of {repo}"


@vcr.tool
def github_file(repo: str, path: str) -> str:
    return f"contents of {repo}/{path}"


def _make_client():
    from openai import OpenAI

    from tracetape.adapters.openai import wrap_openai

    if os.environ.get("OPENAI_API_KEY"):
        return wrap_openai(vcr, OpenAI())  # real calls

    def respond(body: dict) -> str:
        msgs = body.get("messages", [])
        last = msgs[-1].get("content", "") if msgs else ""
        return f"thoughts about: {last[:40]}"

    return wrap_openai(vcr, OpenAI(api_key="stub"), inner=StubOpenAITransport(respond))


def main() -> None:
    client = _make_client()
    with vcr.run():
        msgs = [{"role": "user", "content": "What changed in tracetape v2?"}]
        r1 = client.chat.completions.create(model="gpt-test", messages=msgs)
        msgs.append({"role": "assistant", "content": r1.choices[0].message.content})

        rel = github_release("tracetape")
        r2 = client.chat.completions.create(
            model="gpt-test", messages=msgs + [{"role": "tool", "content": rel}]
        )
        msgs.append({"role": "assistant", "content": r2.choices[0].message.content})

        chg = github_file("tracetape", "CHANGELOG.md")
        r3 = client.chat.completions.create(
            model="gpt-test", messages=msgs + [{"role": "tool", "content": chg}]
        )

        print("ANSWER:", r3.choices[0].message.content)
        print("RELEASE:", rel, "| FILE:", chg)


if __name__ == "__main__":
    main()

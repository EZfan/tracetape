"""A deterministic in-process stand-in for the OpenAI Chat Completions API.

Lets ``release_agent.py`` run end-to-end with **no API key and no network** while
still exercising the *real* ``openai`` SDK and the *real* TraceTape OpenAI
adapter (real request/response shapes, real httpx transport path). With
``OPENAI_API_KEY`` set, ``release_agent`` makes real calls instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx


def _chat_completion(content: str) -> dict:
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": 1,
        "model": "stub-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class StubOpenAITransport(httpx.BaseTransport):
    """Returns a deterministic canned chat.completion for any request."""

    def __init__(self, responder: Callable[[dict], str] | None = None):
        self.responder = responder or (lambda body: "ok")

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            body = json.loads(request.content) if request.content else {}
        except (ValueError, TypeError):
            body = {}
        content = self.responder(body)
        return httpx.Response(
            200,
            content=json.dumps(_chat_completion(content)).encode("utf-8"),
            headers={"content-type": "application/json"},
            request=request,
        )

    def close(self) -> None:
        pass

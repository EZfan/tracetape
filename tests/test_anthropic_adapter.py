"""Anthropic adapter tests (messages.create + streaming)."""

import json

import httpx2
import pytest

from tracetape import VCR, Kind
from tracetape.adapters.anthropic import wrap_anthropic

pytest.importorskip("anthropic")

_SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1"}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


class FakeTransport(httpx2.BaseTransport):
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def handle_request(self, request):
        self.calls.append(request)
        return self.responder(request)

    def close(self):
        pass


def _json_resp(body, request=None):
    return httpx2.Response(
        200,
        content=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
        request=request,
    )


def _sse_resp(request=None):
    return httpx2.Response(
        200,
        content=_SSE,
        headers={"content-type": "text/event-stream"},
        request=request,
    )


def _raise(msg):
    def f(*a, **k):
        raise AssertionError(msg)

    return f


@pytest.mark.asyncio
async def test_anthropic_async_stream_record_replay(store_root):
    pytest.importorskip("anthropic")
    from anthropic import AsyncAnthropic

    class FakeAsync(httpx2.AsyncBaseTransport):
        def __init__(self, responder):
            self.responder = responder
            self.calls = []

        async def handle_async_request(self, request):
            self.calls.append(request)
            return self.responder(request)

        async def aclose(self):
            pass

    fake = FakeAsync(lambda rq: _sse_resp(rq))
    v = VCR("t", mode="record", store_root=store_root, report=False)
    client = wrap_anthropic(v, AsyncAnthropic(api_key="sk-test"), inner=fake)
    with v.run():
        stream = await client.messages.create(
            model="claude-test",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        async for _ in stream:
            pass
    assert len(fake.calls) == 1
    span = v.store.load("t").spans[0]
    assert span.name == "messages.create"
    assert "$sse_base64" in span.output["body"]

    fake2 = FakeAsync(_raise("no net"))
    v2 = VCR("t", mode="replay", store_root=store_root, report=False)
    client2 = wrap_anthropic(v2, AsyncAnthropic(api_key="dummy"), inner=fake2)
    with v2.run():
        stream2 = await client2.messages.create(
            model="claude-test",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        async for _ in stream2:
            pass
    assert len(fake2.calls) == 0


def test_anthropic_messages_record_replay(store_root):
    from anthropic import Anthropic

    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "hello"}],
        "model": "claude-test",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    v = VCR("t", mode="record", store_root=store_root, report=False)
    client = wrap_anthropic(
        v,
        Anthropic(api_key="sk-test"),
        inner=FakeTransport(lambda rq: _json_resp(body, rq)),
    )
    with v.run():
        msg = client.messages.create(
            model="claude-test",
            max_tokens=32,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert msg.content[0].text == "hello"

    run = v.store.load("t")
    assert run.spans[0].kind == Kind.LLM and run.spans[0].name == "messages.create"

    v2 = VCR("t", mode="replay", store_root=store_root, report=False)
    client2 = wrap_anthropic(
        v2,
        Anthropic(api_key="dummy"),
        inner=FakeTransport(_raise("net")),
    )
    with v2.run():
        msg2 = client2.messages.create(
            model="claude-test",
            max_tokens=32,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert msg2.content[0].text == "hello"

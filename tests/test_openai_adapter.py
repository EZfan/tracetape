"""OpenAI adapter tests.

The transport is tested directly at the httpx layer (no network, no API key, no
SDK deserialization) for record/replay correctness, plus one end-to-end test
through the real ``openai`` SDK with a fake inner transport.
"""

import json

import httpx
import pytest

from tracetape import VCR, Kind
from tracetape.adapters.openai import (
    AsyncTapeTransport,
    TapeTransport,
    _op_from_url,
    wrap_openai,
)


class FakeTransport(httpx.BaseTransport):
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def handle_request(self, request):
        self.calls.append(request)
        return self.responder(request)

    def close(self):
        pass


class FakeAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    async def handle_async_request(self, request):
        self.calls.append(request)
        return self.responder(request)

    async def aclose(self):
        pass


def _json_resp(body, request=None):
    return httpx.Response(
        200,
        content=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
        request=request,
    )


def _raise(msg):
    def f(*a, **k):
        raise AssertionError(msg)

    return f


def test_op_from_url():
    assert _op_from_url("/v1/responses") == "responses.create"
    assert _op_from_url("/v1/chat/completions") == "chat.completions.create"
    assert _op_from_url("/v1/embeddings") == "embeddings"


def test_transport_record_then_replay(store_root):
    body = {"ok": True, "id": "r1"}
    fake = FakeTransport(lambda rq: _json_resp(body, rq))
    v = VCR("t", mode="record", store_root=store_root, report=False)
    http = httpx.Client(transport=TapeTransport(fake, v))

    with v.run():
        r = http.post(
            "https://api.openai.com/v1/chat/completions", json={"model": "g", "messages": []}
        )
    assert r.json() == body
    assert len(fake.calls) == 1

    run = v.store.load("t")
    assert len(run.spans) == 1
    span = run.spans[0]
    assert span.kind == Kind.LLM and span.name == "chat.completions.create"
    assert span.input == {"model": "g", "messages": []}

    # Replay: zero upstream calls; identical payload returned.
    fake2 = FakeTransport(_raise("replay must not hit the network"))
    v2 = VCR("t", mode="replay", store_root=store_root, report=False)
    http2 = httpx.Client(transport=TapeTransport(fake2, v2))
    with v2.run():
        r2 = http2.post(
            "https://api.openai.com/v1/chat/completions", json={"model": "g", "messages": []}
        )
    assert r2.json() == body
    assert len(fake2.calls) == 0
    assert len(fake.calls) == 1  # record side untouched


def test_transport_responses_op(store_root):
    fake = FakeTransport(lambda rq: _json_resp({"id": "resp_1"}, rq))
    v = VCR("t", mode="record", store_root=store_root, report=False)
    http = httpx.Client(transport=TapeTransport(fake, v))
    with v.run():
        http.post("https://api.openai.com/v1/responses", json={"model": "g", "input": "hi"})
    span = v.store.load("t").spans[0]
    assert span.name == "responses.create"


def test_transport_stream_raises(store_root):
    v = VCR("t", mode="record", store_root=store_root, report=False)
    http = httpx.Client(transport=TapeTransport(FakeTransport(lambda rq: _json_resp({})), v))
    with pytest.raises(NotImplementedError):
        with v.run():
            http.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "g", "stream": True},
            )


def test_transport_redacts_response_headers(store_root):
    def responder(rq):
        return httpx.Response(
            200,
            content=b'{"ok":true}',
            headers={"set-cookie": "sess=secret", "content-type": "application/json"},
        )

    v = VCR("t", mode="record", store_root=store_root, report=False)
    http = httpx.Client(transport=TapeTransport(FakeTransport(responder), v))
    with v.run():
        http.post("https://api.openai.com/v1/chat/completions", json={"model": "g"})
    headers = v.store.load("t").spans[0].output["headers"]
    assert headers["set-cookie"] == "<redacted>"


@pytest.mark.asyncio
async def test_async_transport_record_replay(store_root):
    body = {"ok": True}
    fake = FakeAsyncTransport(lambda rq: _json_resp(body, rq))
    v = VCR("t", mode="record", store_root=store_root, report=False)
    http = httpx.AsyncClient(transport=AsyncTapeTransport(fake, v))
    with v.run():
        async with http as c:
            r = await c.post("https://api.openai.com/v1/chat/completions", json={"model": "g"})
    assert r.json() == body

    fake2 = FakeAsyncTransport(_raise("no net"))
    v2 = VCR("t", mode="replay", store_root=store_root, report=False)
    http2 = httpx.AsyncClient(transport=AsyncTapeTransport(fake2, v2))
    with v2.run():
        async with http2 as c:
            r2 = await c.post("https://api.openai.com/v1/chat/completions", json={"model": "g"})
    assert r2.json() == body
    assert len(fake2.calls) == 0


def test_openai_sdk_end_to_end(store_root):
    pytest.importorskip("openai")
    from openai import OpenAI

    body = {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-test",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    v = VCR("t", mode="record", store_root=store_root, report=False)
    client = wrap_openai(
        v, OpenAI(api_key="sk-test"), inner=FakeTransport(lambda rq: _json_resp(body))
    )
    with v.run():
        resp = client.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "hello"}]
        )
    assert resp.choices[0].message.content == "hi"

    # Replay keyless: a dummy key, zero upstream calls.
    v2 = VCR("t", mode="replay", store_root=store_root, report=False)
    client2 = wrap_openai(v2, OpenAI(api_key="dummy"), inner=FakeTransport(_raise("net")))
    with v2.run():
        resp2 = client2.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "hello"}]
        )
    assert resp2.choices[0].message.content == "hi"

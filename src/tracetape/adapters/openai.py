"""OpenAI adapter via the httpx transport layer.

``vcr.openai(client)`` returns a client whose HTTP transport is TraceTape-aware.
Because we intercept at the transport layer, *both* ``client.responses.create``
and ``client.chat.completions.create`` flow through one code path with no
per-method logic, and replay short-circuits before any network/socket use -- so
a recorded run replays with zero upstream calls (the API key can even be a dummy
string; it is never used during replay).

Streaming (``stream=True``) is not yet supported and raises ``NotImplementedError``.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx

from .._ctx import current
from ..schema import Kind


def _op_from_url(path: str) -> str:
    p = path.rstrip("/")
    if p.endswith("/responses"):
        return "responses.create"
    if p.endswith("/chat/completions"):
        return "chat.completions.create"
    if "/responses" in p:
        return "responses.create"
    if "/chat/completions" in p:
        return "chat.completions.create"
    return p.rsplit("/", 1)[-1] or "request"


def _read_request(request: httpx.Request) -> tuple[str, dict]:
    op = _op_from_url(request.url.path)
    raw = request.content
    try:
        body = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        body = {"$raw": raw.decode("utf-8", "replace")} if raw else {}
    if not isinstance(body, dict):
        body = {"value": body}
    return op, body


def _capture_response(resp: httpx.Response) -> dict:
    body_bytes = resp.content or b""
    try:
        body: Any = json.loads(body_bytes) if body_bytes else None
    except (ValueError, TypeError):
        body = {"$base64": base64.b64encode(body_bytes).decode("ascii")}
    return {
        "status": resp.status_code,
        "headers": dict(resp.headers.items()),
        "body": body,
    }


def _build_response(stored: dict, request: httpx.Request) -> httpx.Response:
    body = stored.get("body")
    if isinstance(body, dict) and "$base64" in body:
        content: bytes = base64.b64decode(body["$base64"])
    elif isinstance(body, (dict, list)):
        content = json.dumps(body).encode("utf-8")
    elif isinstance(body, str):
        content = body.encode("utf-8")
    elif body is None:
        content = b""
    else:
        content = json.dumps(body).encode("utf-8")
    return httpx.Response(
        stored.get("status", 200),
        headers=stored.get("headers") or {},
        content=content,
        request=request,
    )


def _rebuild_request(request: httpx.Request, new_body: dict) -> httpx.Request:
    """Return a new request with a replaced JSON body (used for model-swap forks)."""
    headers = [
        (k, v)
        for k, v in request.headers.multi_items()
        if k.lower() not in ("content-length", "host")
    ]
    return httpx.Request(
        request.method,
        request.url,
        content=json.dumps(new_body).encode("utf-8"),
        headers=headers,
    )


def _serialize_error(e: Exception) -> dict:
    t = type(e)
    return {"type": f"{t.__module__}.{t.__qualname__}", "message": str(e)}


class TapeTransport(httpx.BaseTransport):
    """Sync httpx transport that records/replays OpenAI calls."""

    def __init__(self, inner: httpx.BaseTransport, vcr):
        self._inner = inner
        self._vcr = vcr

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        rt = current.get()
        if rt is None:
            return self._inner.handle_request(request)  # outside a run -> live
        rt._note_adapter("openai")
        op, input_body = _read_request(request)
        if input_body.get("stream"):
            raise NotImplementedError(
                "TraceTape does not yet support streaming responses (stream=True)."
            )
        d = rt.decision(Kind.LLM, op, input_body)
        if d.mode == "replay":
            return _build_response(d.output, request)
        if d.mode == "record_given":  # fork-point intervention replacing the response
            sid = rt.begin_span(Kind.LLM, op, input_body)
            rt.end_span(sid, output=d.output)
            return _build_response(d.output, request)
        # live / live_modified (model swap rebuilds the request body)
        live_request = (
            _rebuild_request(request, d.request) if d.mode == "live_modified" else request
        )
        live_input = d.request if d.mode == "live_modified" else input_body
        sid = rt.begin_span(Kind.LLM, op, live_input)
        t0 = time.perf_counter()
        try:
            resp = self._inner.handle_request(live_request)
        except Exception as e:
            rt.end_span(
                sid, error=_serialize_error(e), duration_ms=(time.perf_counter() - t0) * 1000
            )
            raise
        stored = _capture_response(resp)
        rt.end_span(
            sid,
            output=stored,
            duration_ms=(time.perf_counter() - t0) * 1000,
            state=rt._capture_state(),
        )
        return resp

    def close(self) -> None:
        self._inner.close()


class AsyncTapeTransport(httpx.AsyncBaseTransport):
    """Async httpx transport that records/replays OpenAI calls."""

    def __init__(self, inner: httpx.AsyncBaseTransport, vcr):
        self._inner = inner
        self._vcr = vcr

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        rt = current.get()
        if rt is None:
            return await self._inner.handle_async_request(request)
        rt._note_adapter("openai")
        op, input_body = _read_request(request)
        if input_body.get("stream"):
            raise NotImplementedError(
                "TraceTape does not yet support streaming responses (stream=True)."
            )
        d = rt.decision(Kind.LLM, op, input_body)
        if d.mode == "replay":
            return _build_response(d.output, request)
        if d.mode == "record_given":
            sid = rt.begin_span(Kind.LLM, op, input_body)
            rt.end_span(sid, output=d.output)
            return _build_response(d.output, request)
        live_request = (
            _rebuild_request(request, d.request) if d.mode == "live_modified" else request
        )
        live_input = d.request if d.mode == "live_modified" else input_body
        sid = rt.begin_span(Kind.LLM, op, live_input)
        t0 = time.perf_counter()
        try:
            resp = await self._inner.handle_async_request(live_request)
        except Exception as e:
            rt.end_span(
                sid, error=_serialize_error(e), duration_ms=(time.perf_counter() - t0) * 1000
            )
            raise
        stored = _capture_response(resp)
        rt.end_span(
            sid,
            output=stored,
            duration_ms=(time.perf_counter() - t0) * 1000,
            state=rt._capture_state(),
        )
        return resp

    async def aclose(self) -> None:
        await self._inner.aclose()


def _make_http_client(*, transport, async_: bool):
    """Build an httpx client carrying our transport, preserving SDK defaults."""
    try:
        if async_:
            from openai import DefaultAsyncHttpxClient

            return DefaultAsyncHttpxClient(transport=transport)
        from openai import DefaultHttpxClient

        return DefaultHttpxClient(transport=transport)
    except Exception:
        kw = {"transport": transport, "timeout": httpx.Timeout(600.0, connect=5.0)}
        return httpx.AsyncClient(**kw) if async_ else httpx.Client(**kw)


def wrap_openai(vcr, client, *, inner=None):
    """Return a copy of ``client`` whose HTTP transport records/replays via ``vcr``.

    ``inner`` overrides the underlying live transport (useful for tests; defaults
    to a real ``httpx.HTTPTransport``/``AsyncHTTPTransport`` so RECORD hits the
    network).
    """
    try:
        from openai import AsyncOpenAI

        is_async = isinstance(client, AsyncOpenAI)
    except Exception:  # pragma: no cover - openai optional
        is_async = client.__class__.__name__.startswith("Async")

    if is_async:
        real_inner = inner if inner is not None else httpx.AsyncHTTPTransport()
        transport: httpx.AsyncBaseTransport = AsyncTapeTransport(real_inner, vcr)
        http_client = _make_http_client(transport=transport, async_=True)
    else:
        real_inner = inner if inner is not None else httpx.HTTPTransport()
        transport = TapeTransport(real_inner, vcr)
        http_client = _make_http_client(transport=transport, async_=False)

    try:
        return client.with_options(http_client=http_client)
    except Exception:
        # Fallback for SDK versions where with_options doesn't accept http_client.
        try:
            client._client = http_client
        except Exception:  # pragma: no cover
            pass
        return client

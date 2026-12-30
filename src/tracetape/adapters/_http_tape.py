"""Shared httpx / httpx2 transport logic for LLM SDK adapters."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from typing import Any

from .._ctx import current
from ..schema import Kind


def http_module_for_wrapped_client(client: Any):
    """Return ``httpx2`` when the SDK wired an httpx2 client, else legacy ``httpx``."""
    inner = getattr(client, "_client", None)
    if inner is not None:
        try:
            import httpx2

            if isinstance(inner, (httpx2.Client, httpx2.AsyncClient)):
                return httpx2
        except ImportError:
            pass
    import httpx

    return httpx


def default_inner_transport(http, *, async_: bool):
    return http.AsyncHTTPTransport() if async_ else http.HTTPTransport()


def transport_classes(http):
    """Build sync/async tape transport classes bound to ``http`` (httpx or httpx2)."""

    class TapeTransport(http.BaseTransport):
        def __init__(
            self,
            inner: http.BaseTransport,
            vcr,
            *,
            adapter: str,
            op_from_url: Callable[[str], str],
        ):
            self._inner = inner
            self._vcr = vcr
            self._adapter = adapter
            self._op_from_url = op_from_url

        def handle_request(self, request: http.Request) -> http.Response:
            return _handle_sync(
                http,
                self._inner,
                self._vcr,
                request,
                adapter=self._adapter,
                op_from_url=self._op_from_url,
            )

        def close(self) -> None:
            self._inner.close()

    class AsyncTapeTransport(http.AsyncBaseTransport):
        def __init__(
            self,
            inner: http.AsyncBaseTransport,
            vcr,
            *,
            adapter: str,
            op_from_url: Callable[[str], str],
        ):
            self._inner = inner
            self._vcr = vcr
            self._adapter = adapter
            self._op_from_url = op_from_url

        async def handle_async_request(self, request: http.Request) -> http.Response:
            return await _handle_async(
                http,
                self._inner,
                self._vcr,
                request,
                adapter=self._adapter,
                op_from_url=self._op_from_url,
            )

        async def aclose(self) -> None:
            await self._inner.aclose()

    return TapeTransport, AsyncTapeTransport


def op_and_body(request, op_from_url: Callable[[str], str]) -> tuple[str, dict]:
    op = op_from_url(request.url.path)
    raw = request.content
    try:
        parsed = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        parsed = {"$raw": raw.decode("utf-8", "replace")} if raw else {}
    if not isinstance(parsed, dict):
        parsed = {"value": parsed}
    return op, parsed


def _serialize_error(e: Exception) -> dict:
    t = type(e)
    return {"type": f"{t.__module__}.{t.__qualname__}", "message": str(e)}


def _rebuild_request(http, request, new_body: dict):
    headers = [
        (k, v)
        for k, v in request.headers.multi_items()
        if k.lower() not in ("content-length", "host")
    ]
    return http.Request(
        request.method,
        request.url,
        content=json.dumps(new_body).encode("utf-8"),
        headers=headers,
    )


def _stored_stream_bytes(stored: dict) -> bytes | None:
    body = stored.get("body")
    if not isinstance(body, dict):
        return None
    key = "$sse_base64" if "$sse_base64" in body else ("$base64" if "$base64" in body else None)
    if key is None:
        return None
    return base64.b64decode(body[key])


def _response_has_body(resp) -> bool:
    try:
        _ = resp.content
        return True
    except Exception:
        return False


def _read_response_bytes(resp) -> bytes:
    if hasattr(resp, "_content"):
        return resp._content
    try:
        return resp.read()
    except Exception:
        return b"".join(resp.iter_bytes())


def stored_sse_response(resp, raw: bytes) -> dict:
    return {
        "status": resp.status_code,
        "headers": dict(resp.headers.items()),
        "body": {"$sse_base64": base64.b64encode(raw).decode("ascii")},
    }


def _capture_response(resp, *, streaming: bool) -> dict:
    headers = dict(resp.headers.items())
    raw = _read_response_bytes(resp)
    if streaming or "text/event-stream" in headers.get("content-type", "").lower():
        body: Any = {"$sse_base64": base64.b64encode(raw).decode("ascii")}
    else:
        try:
            body = json.loads(raw) if raw else None
        except (ValueError, TypeError):
            body = {"$base64": base64.b64encode(raw).decode("ascii")}
    return {"status": resp.status_code, "headers": headers, "body": body}


def _build_response(http, stored: dict, request, *, stream_out: bool):
    stream_bytes = _stored_stream_bytes(stored) if stream_out else None
    if stream_bytes is not None:
        headers = dict(stored.get("headers") or {})
        headers.setdefault("content-type", "text/event-stream")
        stream = http.ByteStream(stream_bytes)
        return http.Response(
            stored.get("status", 200),
            headers=headers,
            stream=stream,
            request=request,
        )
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
    headers = dict(stored.get("headers") or {})
    if http.__name__ == "httpx2":
        return http.Response(
            stored.get("status", 200),
            headers=headers,
            stream=http.ByteStream(content),
            request=request,
        )
    return http.Response(
        stored.get("status", 200),
        headers=headers,
        content=content,
        request=request,
    )


def _recording_stream(http, inner, on_complete: Callable[[bytes], None]):
    class _Rec(http.SyncByteStream):
        def __iter__(self):
            buf = bytearray()
            try:
                for chunk in inner:
                    buf.extend(chunk)
                    yield chunk
            finally:
                on_complete(bytes(buf))

        def close(self) -> None:
            inner.close()

    return _Rec()


def _recording_async_stream(http, inner, on_complete: Callable[[bytes], None]):
    class _Rec(http.AsyncByteStream):
        async def __aiter__(self):
            buf = bytearray()
            try:
                async for chunk in inner:
                    buf.extend(chunk)
                    yield chunk
            finally:
                on_complete(bytes(buf))

        async def aclose(self) -> None:
            await inner.aclose()

    return _Rec()


def _attach_recording_stream(http, resp, on_complete: Callable[[bytes], None]):
    inner = resp.stream
    resp.stream = _recording_stream(http, inner, on_complete)
    return resp


def _attach_recording_async_stream(http, resp, on_complete: Callable[[bytes], None]):
    inner = resp.stream
    resp.stream = _recording_async_stream(http, inner, on_complete)
    return resp


def _handle_sync(http, inner, vcr, request, *, adapter: str, op_from_url: Callable[[str], str]):
    rt = current.get()
    if rt is None:
        return inner.handle_request(request)
    rt._note_adapter(adapter)
    op, input_body = op_and_body(request, op_from_url)
    wants_stream = bool(input_body.get("stream"))
    d = rt.decision(Kind.LLM, op, input_body)
    if d.mode == "replay":
        return _build_response(http, d.output, request, stream_out=wants_stream)
    if d.mode == "record_given":
        sid = rt.begin_span(Kind.LLM, op, input_body)
        rt.end_span(sid, output=d.output)
        return _build_response(http, d.output, request, stream_out=wants_stream)
    live_request = (
        _rebuild_request(http, request, d.request) if d.mode == "live_modified" else request
    )
    live_input = d.request if d.mode == "live_modified" else input_body
    sid = rt.begin_span(Kind.LLM, op, live_input)
    t0 = time.perf_counter()

    def finish(stored: dict) -> None:
        rt.end_span(
            sid,
            output=stored,
            duration_ms=(time.perf_counter() - t0) * 1000,
            state=rt._capture_state(),
        )

    try:
        resp = inner.handle_request(live_request)
    except Exception as e:
        rt.end_span(sid, error=_serialize_error(e), duration_ms=(time.perf_counter() - t0) * 1000)
        raise
    if wants_stream and not _response_has_body(resp):
        _attach_recording_stream(http, resp, lambda raw: finish(stored_sse_response(resp, raw)))
        return resp
    stored = _capture_response(resp, streaming=wants_stream)
    finish(stored)
    return resp


async def _handle_async(
    http, inner, vcr, request, *, adapter: str, op_from_url: Callable[[str], str]
):
    rt = current.get()
    if rt is None:
        return await inner.handle_async_request(request)
    rt._note_adapter(adapter)
    op, input_body = op_and_body(request, op_from_url)
    wants_stream = bool(input_body.get("stream"))
    d = rt.decision(Kind.LLM, op, input_body)
    if d.mode == "replay":
        return _build_response(http, d.output, request, stream_out=wants_stream)
    if d.mode == "record_given":
        sid = rt.begin_span(Kind.LLM, op, input_body)
        rt.end_span(sid, output=d.output)
        return _build_response(http, d.output, request, stream_out=wants_stream)
    live_request = (
        _rebuild_request(http, request, d.request) if d.mode == "live_modified" else request
    )
    live_input = d.request if d.mode == "live_modified" else input_body
    sid = rt.begin_span(Kind.LLM, op, live_input)
    t0 = time.perf_counter()

    def finish(stored: dict) -> None:
        rt.end_span(
            sid,
            output=stored,
            duration_ms=(time.perf_counter() - t0) * 1000,
            state=rt._capture_state(),
        )

    try:
        resp = await inner.handle_async_request(live_request)
    except Exception as e:
        rt.end_span(sid, error=_serialize_error(e), duration_ms=(time.perf_counter() - t0) * 1000)
        raise
    if wants_stream and not _response_has_body(resp):
        _attach_recording_async_stream(
            http, resp, lambda raw: finish(stored_sse_response(resp, raw))
        )
        return resp
    stored = _capture_response(resp, streaming=wants_stream)
    finish(stored)
    return resp

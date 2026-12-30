"""OpenAI adapter via the HTTP transport layer.

``vcr.openai(client)`` returns a client whose HTTP transport is TraceTape-aware.
Because we intercept at the transport layer, *both* ``client.responses.create``
and ``client.chat.completions.create`` flow through one code path with no
per-method logic, and replay short-circuits before any network/socket use -- so
a recorded run replays with zero upstream calls (the API key can even be a dummy
string; it is never used during replay).

Supports ``stream=True`` (Chat Completions and Responses API) in sync and async
modes, and works with ``openai`` 1.x/2.x (``httpx``) and ``openai`` 3.x (``httpx2``).
"""

from __future__ import annotations

from typing import Any

from ._http_tape import (
    default_inner_transport,
    http_module_for_wrapped_client,
    transport_classes,
)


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


def _make_http_client(http, *, transport, async_: bool):
    """Build an HTTP client carrying our transport, preserving SDK defaults."""
    if http.__name__ == "httpx2":
        try:
            if async_:
                from openai._httpx2 import DefaultAsyncHttpx2Client

                return DefaultAsyncHttpx2Client(transport=transport)
            from openai._httpx2 import DefaultHttpx2Client

            return DefaultHttpx2Client(transport=transport)
        except Exception:
            kw = {"transport": transport, "timeout": http.Timeout(600.0, connect=5.0)}
            return http.AsyncClient(**kw) if async_ else http.Client(**kw)
    try:
        if async_:
            from openai import DefaultAsyncHttpxClient

            return DefaultAsyncHttpxClient(transport=transport)
        from openai import DefaultHttpxClient

        return DefaultHttpxClient(transport=transport)
    except Exception:
        kw = {"transport": transport, "timeout": http.Timeout(600.0, connect=5.0)}
        return http.AsyncClient(**kw) if async_ else http.Client(**kw)


def wrap_openai(vcr, client, *, inner=None):
    """Return a copy of ``client`` whose HTTP transport records/replays via ``vcr``.

    ``inner`` overrides the underlying live transport (useful for tests; defaults
    to a real ``HTTPTransport`` so RECORD hits the network).
    """
    try:
        from openai import AsyncOpenAI

        is_async = isinstance(client, AsyncOpenAI)
    except Exception:  # pragma: no cover - openai optional
        is_async = client.__class__.__name__.startswith("Async")

    http = http_module_for_wrapped_client(client)
    TapeTransport, AsyncTapeTransport = transport_classes(http)
    if is_async:
        real_inner = inner if inner is not None else default_inner_transport(http, async_=True)
        transport = AsyncTapeTransport(real_inner, vcr, adapter="openai", op_from_url=_op_from_url)
        http_client = _make_http_client(http, transport=transport, async_=True)
    else:
        real_inner = inner if inner is not None else default_inner_transport(http, async_=False)
        transport = TapeTransport(real_inner, vcr, adapter="openai", op_from_url=_op_from_url)
        http_client = _make_http_client(http, transport=transport, async_=False)

    try:
        return client.with_options(http_client=http_client)
    except Exception:
        try:
            client._client = http_client
        except Exception:  # pragma: no cover
            pass
        return client


# Back-compat for tests that import transport classes directly (httpx layer).
try:
    import httpx

    _TapeTransport, _AsyncTapeTransport = transport_classes(httpx)

    class TapeTransport(_TapeTransport):
        def __init__(self, inner, vcr):
            super().__init__(inner, vcr, adapter="openai", op_from_url=_op_from_url)

    class AsyncTapeTransport(_AsyncTapeTransport):
        def __init__(self, inner, vcr):
            super().__init__(inner, vcr, adapter="openai", op_from_url=_op_from_url)

except Exception:  # pragma: no cover
    TapeTransport = AsyncTapeTransport = Any  # type: ignore[misc, assignment]

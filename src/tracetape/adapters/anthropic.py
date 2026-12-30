"""Anthropic adapter via the HTTP transport layer."""

from __future__ import annotations

from ._http_tape import (
    default_inner_transport,
    http_module_for_wrapped_client,
    transport_classes,
)


def _op_from_url(path: str) -> str:
    p = path.rstrip("/")
    if p.endswith("/messages") and "/batches" not in p:
        return "messages.create"
    return p.rsplit("/", 1)[-1] or "request"


def _make_http_client(http, *, transport, async_: bool):
    if http.__name__ == "httpx2":
        kw = {"transport": transport, "timeout": http.Timeout(600.0, connect=5.0)}
        return http.AsyncClient(**kw) if async_ else http.Client(**kw)
    try:
        if async_:
            from anthropic import DefaultAsyncHttpxClient

            return DefaultAsyncHttpxClient(transport=transport)
        from anthropic import DefaultHttpxClient

        return DefaultHttpxClient(transport=transport)
    except Exception:
        kw = {"transport": transport, "timeout": http.Timeout(600.0, connect=5.0)}
        return http.AsyncClient(**kw) if async_ else http.Client(**kw)


def wrap_anthropic(vcr, client, *, inner=None):
    """Return a copy of ``client`` whose HTTP transport records/replays via ``vcr``."""
    try:
        from anthropic import AsyncAnthropic

        is_async = isinstance(client, AsyncAnthropic)
    except Exception:  # pragma: no cover
        is_async = client.__class__.__name__.startswith("Async")

    http = http_module_for_wrapped_client(client)
    TapeTransport, AsyncTapeTransport = transport_classes(http)
    if is_async:
        real_inner = inner if inner is not None else default_inner_transport(http, async_=True)
        transport = AsyncTapeTransport(
            real_inner, vcr, adapter="anthropic", op_from_url=_op_from_url
        )
        http_client = _make_http_client(http, transport=transport, async_=True)
    else:
        real_inner = inner if inner is not None else default_inner_transport(http, async_=False)
        transport = TapeTransport(real_inner, vcr, adapter="anthropic", op_from_url=_op_from_url)
        http_client = _make_http_client(http, transport=transport, async_=False)

    try:
        return client.with_options(http_client=http_client)
    except Exception:
        try:
            client._client = http_client
        except Exception:  # pragma: no cover
            pass
        return client

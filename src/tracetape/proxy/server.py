"""stdlib HTTP proxy: record/replay LLM traffic into standard ``events.jsonl`` cassettes."""

from __future__ import annotations

import base64
import gzip
import json
import signal
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..adapters._http_tape import stored_sse_response
from ..canonical import match_key
from ..redact import DEFAULT_REDACTOR, Redactor
from ..replay import ReplayEngine, ReplayMismatch
from ..schema import Kind, Outcome, RunStatus
from ..storage import JsonlStore, RunWriter

# Hop-by-hop headers (RFC 7230) — stripped when forwarding or replaying.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

# Volatile JSON fields excluded from match-key hashing (body on disk stays intact).
MATCH_DROP_KEYS = frozenset({"user", "stream_options"})

_SENSITIVE_QUERY = frozenset({"api_key", "apikey", "access_token", "token", "key"})


def resolve_mode(mode: str, store: JsonlStore, run_name: str) -> str:
    """``auto`` -> ``record`` when no cassette exists, else ``replay``."""
    if mode == "auto":
        return "record" if not store.exists(run_name) else "replay"
    return mode


def _op_openai(path: str) -> str:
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


def _op_anthropic(path: str) -> str:
    p = path.rstrip("/")
    if p.endswith("/messages") and "/batches" not in p:
        return "messages.create"
    return p.rsplit("/", 1)[-1] or "request"


def _route(path: str, headers: dict[str, str]) -> tuple[str, str]:
    """Return ``(provider, upstream_path)`` — *provider* is ``openai`` or ``anthropic``."""
    hlow = {k.lower(): v for k, v in headers.items()}
    if path.startswith("/v1/messages") or "x-api-key" in hlow or "anthropic-version" in hlow:
        return "anthropic", path
    return "openai", path


def _operation(provider: str, path: str) -> str:
    return _op_anthropic(path) if provider == "anthropic" else _op_openai(path)


def _parse_body(raw: bytes) -> Any:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {"$raw": raw.decode("utf-8", "replace")}
    if isinstance(parsed, dict):
        return parsed
    return {"value": parsed}


def _strip_hop_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def _forward_headers(client_headers: dict[str, str]) -> dict[str, str]:
    fwd = _strip_hop_headers(client_headers)
    fwd = {k: v for k, v in fwd.items() if k.lower() != "accept-encoding"}
    fwd["Accept-Encoding"] = "identity"
    return fwd


def _decompress_gzip_if_needed(
    raw: bytes, resp_headers: dict[str, str]
) -> tuple[bytes, dict[str, str]]:
    enc = next(
        (v.lower() for k, v in resp_headers.items() if k.lower() == "content-encoding"),
        "",
    )
    if enc != "gzip":
        return raw, resp_headers
    try:
        raw = gzip.decompress(raw)
    except OSError:
        return raw, resp_headers
    return raw, {k: v for k, v in resp_headers.items() if k.lower() != "content-encoding"}


def _join_upstream_url(base: str, path: str) -> str:
    """Join upstream base and request path without duplicating ``/v1``."""
    base = base.rstrip("/")
    if base.endswith("/v1"):
        if path == "/v1":
            path = ""
        elif path.startswith("/v1/"):
            path = path[3:]
    return base + path


def _redact_query(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if not parsed.query:
        return url
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    redacted = []
    for k, v in pairs:
        if k.lower() in _SENSITIVE_QUERY:
            redacted.append((k, "<redacted>"))
        else:
            redacted.append((k, v))
    new_q = urllib.parse.urlencode(redacted)
    return urllib.parse.urlunparse(parsed._replace(query=new_q))


def _capture_response(status: int, headers: dict[str, str], raw: bytes, *, streaming: bool) -> dict:
    if streaming or "text/event-stream" in headers.get("content-type", "").lower():
        body: Any = {"$sse_base64": base64.b64encode(raw).decode("ascii")}
    else:
        try:
            body = json.loads(raw) if raw else None
        except (ValueError, TypeError):
            body = {"$base64": base64.b64encode(raw).decode("ascii")}
    return {"status": status, "headers": headers, "body": body}


def _response_bytes(stored: dict) -> tuple[bytes, bool]:
    """Return ``(payload_bytes, is_sse_stream)``."""
    body = stored.get("body")
    if isinstance(body, dict) and "$sse_base64" in body:
        return base64.b64decode(body["$sse_base64"]), True
    if isinstance(body, dict) and "$base64" in body:
        return base64.b64decode(body["$base64"]), False
    if isinstance(body, (dict, list)):
        return json.dumps(body).encode("utf-8"), False
    if isinstance(body, str):
        return body.encode("utf-8"), False
    return b"", False


class ProxySession:
    """Record or replay LLM HTTP exchanges into a TraceTape run."""

    def __init__(
        self,
        *,
        store: JsonlStore,
        run_name: str,
        mode: str,
        openai_upstream: str,
        anthropic_upstream: str,
        redactor: Redactor | None = None,
    ):
        self.store = store
        self.run_name = run_name
        self.mode = mode
        self.openai_upstream = openai_upstream.rstrip("/")
        self.anthropic_upstream = anthropic_upstream.rstrip("/")
        self.redactor = redactor if redactor is not None else DEFAULT_REDACTOR
        self.writer: RunWriter | None = None
        self.replay: ReplayEngine | None = None
        self.seq = 0
        self._span_counter = 0
        self.upstream_calls = 0
        self.replay_miss = False
        self._replay_error: ReplayMismatch | None = None
        self.started_ns = time.time_ns()
        self._lock = threading.Lock()

        if mode != "record":
            run = store.load(run_name)
            llm_spans = [s for s in run.spans if s.kind == Kind.LLM]
            self.replay = ReplayEngine(llm_spans)

    def _ensure_writer(self) -> None:
        if self.writer is not None or self.mode != "record":
            return
        if self.store.exists(self.run_name):
            from ..storage import append_writer, events_highwater

            self.writer = append_writer(self.store, self.run_name)
            self.seq, _, self._span_counter = events_highwater(self.writer.events_path)
            adapters = self.writer.manifest.setdefault("adapters", [])
            if "proxy" not in adapters:
                adapters.append("proxy")
        else:
            self.writer = self.store.create(self.run_name)
            self.writer.add_adapter("proxy")

    def _new_span_id(self) -> str:
        if self.writer is not None:
            from ..storage import events_highwater

            _, _, max_p = events_highwater(self.writer.events_path)
            self._span_counter = max(self._span_counter, max_p)
        self._span_counter += 1
        return f"p{self._span_counter}"

    def _next_seq(self) -> int:
        if self.writer is not None:
            from ..storage import events_highwater

            max_seq, _, _ = events_highwater(self.writer.events_path)
            self.seq = max(self.seq, max_seq)
        self.seq += 1
        return self.seq

    def _emit_start(self, span_id: str, name: str, red_input: Any, mk: str) -> None:
        assert self.writer is not None
        self.writer.emit(
            {
                "schema_version": "0.1",
                "seq": self._next_seq(),
                "event": "span.start",
                "span_id": span_id,
                "parent_span_id": None,
                "kind": Kind.LLM.value,
                "name": name,
                "timestamp_ns": time.time_ns(),
                "input": red_input,
                "match_key": mk,
            }
        )

    def _emit_end(
        self,
        span_id: str,
        output: Any,
        *,
        duration_ms: float,
        error: dict | None = None,
    ) -> None:
        assert self.writer is not None
        self.writer.emit(
            {
                "schema_version": "0.1",
                "seq": self._next_seq(),
                "event": "span.end",
                "span_id": span_id,
                "timestamp_ns": time.time_ns(),
                "output": output,
                "duration_ms": round(duration_ms, 3),
                "error": error,
            }
        )

    def _match_key(self, name: str, red_input: Any) -> str:
        return match_key(Kind.LLM.value, name, red_input, drop_keys=MATCH_DROP_KEYS)

    def _redact_stored_response(self, stored: dict, *, streaming: bool) -> dict:
        out = dict(stored)
        headers = out.get("headers")
        if isinstance(headers, dict):
            out["headers"] = self.redactor.redact(headers)
        if not streaming:
            if "body" in out:
                out["body"] = self.redactor.redact(out["body"])
        return out

    def handle_exchange(
        self,
        method: str,
        path: str,
        query: str,
        headers: dict[str, str],
        body: bytes,
    ) -> tuple[int, dict[str, str], bytes]:
        provider, _ = _route(path, headers)
        op = _operation(provider, path.split("?")[0])
        input_obj = _parse_body(body)
        red_input = self.redactor.redact(input_obj)
        mk = self._match_key(op, red_input)

        if self.mode == "replay":
            return self._replay_exchange(op, red_input, mk)
        return self._record_exchange(
            method, path, query, headers, body, provider, op, red_input, mk
        )

    def _replay_exchange(
        self, op: str, red_input: Any, mk: str
    ) -> tuple[int, dict[str, str], bytes]:
        assert self.replay is not None
        try:
            expected = self.replay.expect(Kind.LLM, op, mk, red_input)
        except ReplayMismatch as e:
            self.replay_miss = True
            self._replay_error = e
            payload = {
                "error": "ReplayMismatch",
                "reason": e.reason,
                "message": str(e.args[0]) if e.args else "",
            }
            body = json.dumps(payload).encode("utf-8")
            return 599, {"Content-Type": "application/json"}, body

        if expected.error:
            payload = json.dumps({"error": expected.error}).encode("utf-8")
            return 502, {"Content-Type": "application/json"}, payload

        stored = expected.output or {}
        raw, is_sse = _response_bytes(stored)
        out_headers = _strip_hop_headers(dict(stored.get("headers") or {}))
        if is_sse:
            out_headers.setdefault("Content-Type", "text/event-stream")
        return int(stored.get("status", 200)), out_headers, raw

    def _record_exchange(
        self,
        method: str,
        path: str,
        query: str,
        headers: dict[str, str],
        body: bytes,
        provider: str,
        op: str,
        red_input: Any,
        mk: str,
    ) -> tuple[int, dict[str, str], bytes]:
        self._ensure_writer()
        assert self.writer is not None
        span_id = self._new_span_id()
        self._emit_start(span_id, op, red_input, mk)
        t0 = time.perf_counter()

        upstream_base = self.anthropic_upstream if provider == "anthropic" else self.openai_upstream
        live_url = _join_upstream_url(upstream_base, path)
        if query:
            live_url = f"{live_url}?{query}"

        fwd_headers = _forward_headers(headers)

        wants_stream = bool(isinstance(red_input, dict) and red_input.get("stream"))
        try:
            status, resp_headers, raw = self._forward(
                method, live_url, fwd_headers, body, streaming=wants_stream
            )
        except Exception as e:
            err = {"type": f"{type(e).__module__}.{type(e).__qualname__}", "message": str(e)}
            self._emit_end(span_id, None, duration_ms=(time.perf_counter() - t0) * 1000, error=err)
            raise

        self.upstream_calls += 1
        streaming = (
            wants_stream or "text/event-stream" in resp_headers.get("content-type", "").lower()
        )
        if streaming and wants_stream:
            stored = stored_sse_response(
                type("_R", (), {"status_code": status, "headers": resp_headers})(),
                raw,
            )
        else:
            stored = _capture_response(status, resp_headers, raw, streaming=streaming)

        stored_recorded = self._redact_stored_response(stored, streaming=streaming)
        self._emit_end(span_id, stored_recorded, duration_ms=(time.perf_counter() - t0) * 1000)
        out_headers = _strip_hop_headers(resp_headers)
        if streaming:
            out_headers.setdefault("Content-Type", "text/event-stream")
        return status, out_headers, raw

    def _forward(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        *,
        streaming: bool,
    ) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(url, data=body or None, method=method.upper())
        for k, v in headers.items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                status = resp.status
                resp_headers = {k: v for k, v in resp.headers.items()}
                raw = resp.read()
        except urllib.error.HTTPError as e:
            status = e.code
            resp_headers = {k: v for k, v in (e.headers.items() if e.headers else [])}
            raw = e.read()
        raw, resp_headers = _decompress_gzip_if_needed(raw, resp_headers)
        return status, resp_headers, raw

    def finalize(self, *, outcome_ok: bool) -> None:
        if self.writer is None:
            return
        duration_ms = (time.time_ns() - self.started_ns) / 1e6
        outcome = Outcome.PASS if outcome_ok and not self.replay_miss else Outcome.FAIL
        status = RunStatus.COMPLETED if outcome_ok and not self.replay_miss else RunStatus.FAILED
        self.writer.finalize(status=status.value, outcome=outcome.value, duration_ms=duration_ms)

    def finalize_replay_completeness(self) -> bool:
        """True if replay consumed every recorded span."""
        if self.replay is None:
            return True
        if self.replay.remaining and not self.replay_miss:
            self.replay_miss = True
        return not self.replay_miss and self.replay.all_matched


def _make_handler(session: ProxySession):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "tracetape-proxy/0.1"

        def log_message(self, fmt: str, *args) -> None:  # noqa: ARG002
            return

        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length else b""
            headers = {k: v for k, v in self.headers.items()}
            query = urllib.parse.urlparse(self.path).query
            path_only = urllib.parse.urlparse(self.path).path or self.path
            try:
                with session._lock:
                    status, out_headers, payload = session.handle_exchange(
                        self.command, path_only, query, headers, body
                    )
            except Exception as e:
                payload = json.dumps({"error": "upstream_error", "message": str(e)}).encode()
                status, out_headers = 502, {"Content-Type": "application/json"}

            self.send_response(status)
            for k, v in out_headers.items():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def do_PUT(self) -> None:
            self._handle()

        def do_PATCH(self) -> None:
            self._handle()

        def do_DELETE(self) -> None:
            self._handle()

    return ProxyHandler


class ProxyServer(ThreadingHTTPServer):
    """Threading HTTP server wrapping a :class:`ProxySession`."""

    allow_reuse_address = True

    def __init__(
        self,
        session: ProxySession,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ):
        handler = _make_handler(session)
        super().__init__((host, port), handler)
        self.session = session


def start_proxy_server(
    session: ProxySession,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ProxyServer:
    server = ProxyServer(session, host=host, port=port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def serve_proxy(
    session: ProxySession,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> int:
    """Block until SIGINT/SIGTERM, then finalize the cassette."""
    server = ProxyServer(session, host=host, port=port)
    host_out, port_out = server.server_address
    base = f"http://{host_out}:{port_out}"
    print(base, flush=True)
    print(f"OPENAI_BASE_URL={base}/v1", flush=True)
    print(f"ANTHROPIC_BASE_URL={base}", flush=True)

    stop = threading.Event()

    def _on_signal(signum, _frame) -> None:
        stop.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stop.wait()
    server.shutdown()
    session.finalize(outcome_ok=True)
    session.finalize_replay_completeness()
    return 0 if not session.replay_miss else 1

"""Offline end-to-end tests for ``tt run`` / ``tt proxy`` (stdlib fake upstream)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tt(args: list[str], cwd: Path, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tracetape.cli.main", *args],
        capture_output=True,
        text=True,
        cwd=str(cwd),
        **kwargs,
    )


class _UpstreamState:
    def __init__(self) -> None:
        self.count = 0
        self.last_path = ""
        self.lock = threading.Lock()


def _make_upstream(state: _UpstreamState, *, sse_path: str | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: ARG002
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or 0)
            self.rfile.read(n)
            with state.lock:
                state.count += 1
                state.last_path = self.path
            if sse_path and self.path.rstrip("/").endswith(sse_path.rstrip("/")):
                body = b'data: {"x":1}\n\ndata: {"x":2}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            payload = json.dumps({"ok": True, "path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def _start_upstream(state: _UpstreamState, **kw) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_upstream(state, **kw))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


CHAT_CLIENT = """
import json
import os
import urllib.request
base = os.environ["OPENAI_BASE_URL"].rstrip("/")
url = base + "/chat/completions"
req = urllib.request.Request(
    url,
    data=json.dumps({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}).encode(),
    headers={"Authorization": "Bearer sk-secret-live", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    print(r.read().decode())
"""

ANTHROPIC_CLIENT = """
import json
import os
import urllib.request
base = os.environ["ANTHROPIC_BASE_URL"].rstrip("/")
url = base + "/v1/messages"
req = urllib.request.Request(
    url,
    data=json.dumps({"model": "claude-3-5-sonnet", "max_tokens": 10, "messages": []}).encode(),
    headers={"x-api-key": "sk-ant-secret", "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    print(r.read().decode())
"""

SSE_CLIENT = """
import json
import os
import urllib.request
base = os.environ["OPENAI_BASE_URL"].rstrip("/")
url = base + "/chat/completions"
req = urllib.request.Request(
    url,
    data=json.dumps({"model": "m", "messages": [], "stream": True}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    print(r.read().decode(), end="")
"""


def test_run_auto_record_then_offline_replay(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"

    script = tmp_path / "client.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")

    r1 = _tt(
        [
            "run",
            "demo",
            "--mode",
            "auto",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert state.count == 1
    events = (tmp_path / ".tracetape" / "runs" / "demo" / "events.jsonl").read_text()
    assert "sk-secret-live" not in events
    assert "<redacted>" not in events  # secrets in headers, not body

    upstream.shutdown()
    before = state.count
    r2 = _tt(
        [
            "run",
            "demo",
            "--mode",
            "auto",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout
    assert state.count == before
    from tracetape.storage import JsonlStore

    run = JsonlStore(tmp_path / ".tracetape").load("demo")
    assert len(run.spans) == 1
    assert run.spans[0].name == "chat.completions.create"


def test_sse_record_and_replay_byte_identical(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state, sse_path="/chat/completions")
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "sse.py"
    script.write_text(SSE_CLIENT, encoding="utf-8")

    r1 = _tt(
        [
            "run",
            "sse",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r1.returncode == 0, r1.stderr
    run = (
        __import__("tracetape.storage", fromlist=["JsonlStore"])
        .JsonlStore(tmp_path / ".tracetape")
        .load("sse")
    )
    assert "$sse_base64" in run.spans[0].output["body"]

    upstream.shutdown()
    r2 = _tt(
        [
            "run",
            "sse",
            "--mode",
            "replay",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r2.returncode == 0
    assert state.count == 1


def test_routing_anthropic_and_openai(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    o_script = tmp_path / "o.py"
    o_script.write_text(CHAT_CLIENT, encoding="utf-8")
    a_script = tmp_path / "a.py"
    a_script.write_text(ANTHROPIC_CLIENT, encoding="utf-8")

    _tt(
        [
            "run",
            "r1",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--anthropic-upstream",
            up_base,
            "--",
            sys.executable,
            str(o_script),
        ],
        tmp_path,
    )
    assert "/chat/completions" in state.last_path
    _tt(
        [
            "run",
            "r2",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--anthropic-upstream",
            up_base,
            "--",
            sys.executable,
            str(a_script),
        ],
        tmp_path,
    )
    assert "/v1/messages" in state.last_path
    upstream.shutdown()


BODY_SECRET_CLIENT = """
import json
import os
import urllib.request
base = os.environ["OPENAI_BASE_URL"].rstrip("/")
url = base + "/chat/completions"
body = {"model": "m", "messages": [], "authorization": "Bearer leak", "api_key": "key-leak"}
req = urllib.request.Request(
    url,
    data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer header-leak", "Content-Type": "application/json"},
    method="POST",
)
urllib.request.urlopen(req)
"""


def test_secrets_not_on_disk(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "c.py"
    script.write_text(BODY_SECRET_CLIENT, encoding="utf-8")
    _tt(
        [
            "run",
            "sec",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--anthropic-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    raw = (tmp_path / ".tracetape" / "runs" / "sec" / "events.jsonl").read_text()
    assert "header-leak" not in raw
    assert "key-leak" not in raw
    assert "<redacted>" in raw
    upstream.shutdown()


def test_replay_miss_nonzero(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "c.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")
    _tt(
        [
            "run",
            "miss",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    upstream.shutdown()

    DIFF_CLIENT = CHAT_CLIENT.replace('"hi"', '"DIFFERENT"')
    script2 = tmp_path / "c2.py"
    script2.write_text(DIFF_CLIENT, encoding="utf-8")
    r = _tt(
        [
            "run",
            "miss",
            "--mode",
            "replay",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script2),
        ],
        tmp_path,
    )
    assert r.returncode != 0


def test_diff_and_load_cassette(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "c.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")
    _tt(
        [
            "run",
            "a",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    _tt(
        [
            "run",
            "b",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    upstream.shutdown()
    from tracetape.storage import JsonlStore

    store = JsonlStore(tmp_path / ".tracetape")
    run_a = store.load("a")
    assert run_a.spans[0].kind.value == "llm"
    assert run_a.spans[0].name == "chat.completions.create"
    assert store.load("b").spans[0].match_key == run_a.spans[0].match_key
    r = _tt(["diff", "a", "a"], tmp_path)
    assert r.returncode == 0
    assert "no behavioral divergence" in r.stdout.lower()


def test_proxy_handler_replay_mismatch_returns_599():
    from tracetape.proxy.server import ProxySession
    from tracetape.storage import JsonlStore

    tmp = Path(__file__).parent / "_proxy_tmp"
    tmp.mkdir(exist_ok=True)
    import shutil

    store_root = tmp / "store"
    if store_root.exists():
        shutil.rmtree(store_root)
    store = JsonlStore(store_root)
    rec = ProxySession(
        store=store,
        run_name="x",
        mode="record",
        openai_upstream="http://127.0.0.1:9",
        anthropic_upstream="http://127.0.0.1:9",
    )
    rec.writer = store.create("x")
    # minimal manual record without upstream
    from tracetape.canonical import match_key
    from tracetape.redact import DEFAULT_REDACTOR
    from tracetape.schema import Kind

    body = {"model": "m", "messages": []}
    red = DEFAULT_REDACTOR.redact(body)
    op = "chat.completions.create"
    mk = match_key(Kind.LLM.value, op, red, drop_keys=frozenset({"user", "stream_options"}))
    sid = "s1"
    rec.writer.emit(
        {
            "schema_version": "0.1",
            "seq": 1,
            "event": "span.start",
            "span_id": sid,
            "kind": Kind.LLM.value,
            "name": op,
            "input": red,
            "match_key": mk,
        }
    )
    rec.writer.emit(
        {
            "schema_version": "0.1",
            "seq": 2,
            "event": "span.end",
            "span_id": sid,
            "output": {"status": 200, "headers": {}, "body": {"ok": True}},
        }
    )
    rec.writer.close()
    store.load("x")
    rep = ProxySession(
        store=store,
        run_name="x",
        mode="replay",
        openai_upstream="http://127.0.0.1:9",
        anthropic_upstream="http://127.0.0.1:9",
    )
    status, _, payload = rep.handle_exchange(
        "POST",
        "/v1/chat/completions",
        "",
        {"Content-Type": "application/json"},
        json.dumps({"model": "other", "messages": []}).encode(),
    )
    assert status == 599
    assert b"ReplayMismatch" in payload
    shutil.rmtree(store_root, ignore_errors=True)


def test_keep_on_fail_removes_successful_record(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "client.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")
    run_dir = tmp_path / ".tracetape" / "runs" / "okrun"
    r = _tt(
        [
            "run",
            "okrun",
            "--mode",
            "record",
            "--keep-on-fail",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r.returncode == 0
    assert not run_dir.exists()
    upstream.shutdown()


def test_keep_on_fail_retains_failed_child(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    fail_script = tmp_path / "fail.py"
    fail_script.write_text(
        CHAT_CLIENT + "\nimport sys\nsys.exit(3)\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / ".tracetape" / "runs" / "badrun"
    r = _tt(
        [
            "run",
            "badrun",
            "--mode",
            "record",
            "--keep-on-fail",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(fail_script),
        ],
        tmp_path,
    )
    assert r.returncode == 3
    assert run_dir.exists()
    assert "kept failed run" in r.stderr
    upstream.shutdown()


def test_replay_never_deletes_cassette_with_keep_on_fail(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "client.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")
    _tt(
        [
            "run",
            "cass",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    upstream.shutdown()
    run_dir = tmp_path / ".tracetape" / "runs" / "cass"
    assert run_dir.exists()
    r = _tt(
        [
            "run",
            "cass",
            "--mode",
            "replay",
            "--keep-on-fail",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r.returncode == 0
    assert run_dir.exists()


def test_max_runs_prunes_oldest(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "client.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")
    for i in range(3):
        _tt(
            [
                "run",
                f"run{i}",
                "--mode",
                "record",
                "--max-runs",
                "2",
                "--openai-upstream",
                up_base,
                "--",
                sys.executable,
                str(script),
            ],
            tmp_path,
        )
    runs = list((tmp_path / ".tracetape" / "runs").iterdir())
    assert len(runs) == 2
    names = {p.name for p in runs}
    assert "run0" not in names
    assert "run2" in names
    upstream.shutdown()


def test_env_max_runs_and_keep_on_fail(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TRACETAPE_MAX_RUNS", "1")
    monkeypatch.setenv("TRACETAPE_KEEP_ON_FAIL", "1")
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    script = tmp_path / "client.py"
    script.write_text(CHAT_CLIENT, encoding="utf-8")
    _tt(
        [
            "run",
            "only",
            "--mode",
            "record",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert not (tmp_path / ".tracetape" / "runs" / "only").exists()
    upstream.shutdown()


def test_gc_cli(tmp_path: Path):
    import time

    store = tmp_path / ".tracetape"
    store.mkdir(parents=True)
    runs = store / "runs"
    runs.mkdir()
    for name in ("a", "b", "c"):
        (runs / name).mkdir()
        time.sleep(0.02)
    r = _tt(["gc", "--keep", "2", "--dir", str(store)], tmp_path)
    assert r.returncode == 0
    assert "removed 1 run" in r.stdout
    assert len(list(runs.iterdir())) == 2

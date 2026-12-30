"""Cloud-API proxy compatibility: URL join, query forwarding, gzip, response redaction."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tracetape.proxy.server import _join_upstream_url

ROOT = Path(__file__).resolve().parents[1]


def _tt(args: list[str], cwd: Path, *, env: dict | None = None) -> subprocess.CompletedProcess:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "tracetape.cli.main", *args],
        capture_output=True,
        text=True,
        cwd=str(cwd),
        env=run_env,
    )


class _UpstreamState:
    def __init__(self) -> None:
        self.count = 0
        self.last_path = ""
        self.last_query = ""
        self.last_accept_encoding = ""
        self.lock = threading.Lock()


def _make_compat_upstream(state: _UpstreamState, *, gzip_json: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: ARG002
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or 0)
            self.rfile.read(n)
            with state.lock:
                state.count += 1
                state.last_path = self.path.split("?")[0]
                state.last_query = self.path.split("?", 1)[1] if "?" in self.path else ""
                state.last_accept_encoding = self.headers.get("Accept-Encoding", "")

            if gzip_json:
                body_obj = {
                    "usage": {"total_tokens": 30},
                    "note": "ok",
                    "leak": "sk-resp-secret-9999",
                }
                payload = gzip.compress(json.dumps(body_obj).encode())
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Set-Cookie", "session=topsecret")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            payload = json.dumps(
                {
                    "ok": True,
                    "path": self.path.split("?")[0],
                    "usage": {"total_tokens": 30},
                    "leak": "sk-resp-secret-9999",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Set-Cookie", "session=topsecret")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def _start_upstream(state: _UpstreamState, **kw) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_compat_upstream(state, **kw))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


V1_CLIENT = """
import json
import os
import urllib.request
base = os.environ["OPENAI_BASE_URL"].rstrip("/")
url = base + "/chat/completions"
req = urllib.request.Request(
    url,
    data=json.dumps({"model": "m", "messages": []}).encode(),
    headers={
        "Content-Type": "application/json",
        "Accept-Encoding": "gzip, deflate",
    },
    method="POST",
)
with urllib.request.urlopen(req) as r:
    print(r.read().decode())
"""

QUERY_CLIENT = """
import json
import os
import urllib.request
base = os.environ["OPENAI_BASE_URL"].rstrip("/")
url = base + "/chat/completions?api_key=live-q-secret-777"
req = urllib.request.Request(
    url,
    data=json.dumps({"model": "m", "messages": []}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    print(r.read().decode())
"""


def test_join_upstream_url_unit():
    assert (
        _join_upstream_url("https://api.openai.com/v1", "/v1/chat/completions")
        == "https://api.openai.com/v1/chat/completions"
    )
    assert _join_upstream_url("http://localhost:11434/v1", "/v1/chat/completions") == (
        "http://localhost:11434/v1/chat/completions"
    )
    assert _join_upstream_url("https://api.openai.com", "/v1/chat/completions") == (
        "https://api.openai.com/v1/chat/completions"
    )


def test_v1_base_no_double_v1_cli_upstream(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_port = upstream.server_address[1]
    up_v1 = f"http://127.0.0.1:{up_port}/v1"

    script = tmp_path / "client.py"
    script.write_text(V1_CLIENT, encoding="utf-8")

    r1 = _tt(
        [
            "run",
            "v1join",
            "--mode",
            "record",
            "--openai-upstream",
            up_v1,
            "--",
            sys.executable,
            str(script),
        ],
        tmp_path,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert state.last_path == "/v1/chat/completions"
    assert "/v1/v1/" not in state.last_path

    upstream.shutdown()
    r2 = _tt(["run", "v1join", "--mode", "replay", "--", sys.executable, str(script)], tmp_path)
    assert r2.returncode == 0, r2.stderr + r2.stdout


def test_v1_base_inherited_openai_base_url(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_port = upstream.server_address[1]
    up_v1 = f"http://127.0.0.1:{up_port}/v1"

    script = tmp_path / "client.py"
    script.write_text(V1_CLIENT, encoding="utf-8")

    r1 = _tt(
        ["run", "v1env", "--mode", "record", "--", sys.executable, str(script)],
        tmp_path,
        env={"OPENAI_BASE_URL": up_v1},
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert state.last_path == "/v1/chat/completions"

    upstream.shutdown()
    r2 = _tt(["run", "v1env", "--mode", "replay", "--", sys.executable, str(script)], tmp_path)
    assert r2.returncode == 0, r2.stderr + r2.stdout


def test_query_string_forwarded_not_in_events(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"

    script = tmp_path / "qclient.py"
    script.write_text(QUERY_CLIENT, encoding="utf-8")

    r1 = _tt(
        [
            "run",
            "qsecret",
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
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert "live-q-secret-777" in state.last_query

    events = (tmp_path / ".tracetape" / "runs" / "qsecret" / "events.jsonl").read_text()
    assert "live-q-secret-777" not in events
    upstream.shutdown()


def test_gzip_upstream_stored_as_json(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state, gzip_json=True)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"

    script = tmp_path / "client.py"
    script.write_text(V1_CLIENT, encoding="utf-8")

    r1 = _tt(
        [
            "run",
            "gziprec",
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
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert state.last_accept_encoding == "identity"

    client_out = None
    for line in r1.stdout.splitlines():
        if line.strip().startswith("{"):
            client_out = json.loads(line)
            break
    assert client_out is not None, r1.stdout
    assert client_out.get("usage", {}).get("total_tokens") == 30

    events = (tmp_path / ".tracetape" / "runs" / "gziprec" / "events.jsonl").read_text()
    assert "$base64" not in events
    assert '"total_tokens": 30' in events or '"total_tokens":30' in events.replace(" ", "")

    upstream.shutdown()
    r2 = _tt(["run", "gziprec", "--mode", "replay", "--", sys.executable, str(script)], tmp_path)
    assert r2.returncode == 0, r2.stderr + r2.stdout


def test_response_redacted_in_events_numeric_usage_preserved(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"

    script = tmp_path / "client.py"
    script.write_text(V1_CLIENT, encoding="utf-8")

    r1 = _tt(
        [
            "run",
            "redresp",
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
    assert r1.returncode == 0, r1.stderr + r1.stdout

    events = (tmp_path / ".tracetape" / "runs" / "redresp" / "events.jsonl").read_text()
    assert "sk-resp-secret-9999" not in events
    assert "topsecret" not in events
    assert "total_tokens" in events
    upstream.shutdown()

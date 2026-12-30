"""End-to-end: real ``pydantic_ai.Agent`` + ``tt run`` (proxy LLM + VCR tools)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "pydantic_ai_agent.py"
FINAL_ANSWER = "Order 42 refunded successfully."

pytest.importorskip("pydantic_ai")


def _tt(args: list[str], cwd: Path, *, env: dict[str, str] | None = None, **kwargs):
    kw = dict(
        args=[sys.executable, "-m", "tracetape.cli.main", *args],
        capture_output=True,
        text=True,
        cwd=str(cwd),
        **kwargs,
    )
    if env is not None:
        kw["env"] = env
    return subprocess.run(**kw)


def _parse_agent_stdout(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("TT_"):
            key, _, val = line.partition("=")
            out[key] = val
    return out


class _UpstreamState:
    def __init__(self) -> None:
        self.count = 0
        self.authorizations: list[str] = []
        self.lock = threading.Lock()


def _stage_from_messages(messages: list[dict]) -> int:
    return sum(1 for m in messages if m.get("role") == "tool")


def _assistant_payload(stage: int) -> tuple[dict, str]:
    if stage == 0:
        msg = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_get",
                    "type": "function",
                    "function": {
                        "name": "get_order",
                        "arguments": json.dumps({"order_id": "42"}),
                    },
                }
            ],
        }
        return msg, "tool_calls"
    if stage == 1:
        msg = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_refund",
                    "type": "function",
                    "function": {
                        "name": "refund_order",
                        "arguments": json.dumps({"order_id": "42", "amount": 9.99}),
                    },
                }
            ],
        }
        return msg, "tool_calls"
    msg = {"role": "assistant", "content": FINAL_ANSWER}
    return msg, "stop"


def _completion_body(model: str, messages: list[dict]) -> dict:
    stage = _stage_from_messages(messages)
    msg, finish = _assistant_payload(stage)
    return {
        "id": "chatcmpl-tt",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30},
    }


def _sse_bytes(model: str, messages: list[dict]) -> bytes:
    msg, finish = _assistant_payload(_stage_from_messages(messages))
    lines: list[str] = []
    if msg.get("tool_calls"):
        tc = msg["tool_calls"][0]
        lines.append(
            json.dumps(
                {
                    "id": "chatcmpl-tt",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": {
                                            "name": tc["function"]["name"],
                                            "arguments": tc["function"]["arguments"],
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )
    else:
        lines.append(
            json.dumps(
                {
                    "id": "chatcmpl-tt",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": msg.get("content", "")},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "id": "chatcmpl-tt",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            }
        )
    )
    payload = "".join(f"data: {line}\n\n" for line in lines) + "data: [DONE]\n\n"
    return payload.encode()


def _make_upstream(state: _UpstreamState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: ARG002
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n)
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {}
            with state.lock:
                state.count += 1
                state.authorizations.append(self.headers.get("Authorization", ""))
            if "/chat/completions" not in self.path:
                self.send_error(404)
                return
            model = body.get("model", "gpt-4o-mini")
            messages = body.get("messages") or []
            if body.get("stream"):
                payload = _sse_bytes(model, messages)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            payload = json.dumps(_completion_body(model, messages)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def _start_upstream(state: _UpstreamState) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_upstream(state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run_agent(
    tmp_path: Path,
    run_name: str,
    up_base: str,
    *,
    stream: bool = False,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    env = {
        "TRACETAPE_AGENT_STREAM": "1" if stream else "0",
        "OPENAI_API_KEY": "sk-live-secret-e2e-9999",
    }
    if extra_env:
        env.update(extra_env)
    return _tt(
        [
            "run",
            run_name,
            "--mode",
            "auto",
            "--openai-upstream",
            up_base,
            "--",
            sys.executable,
            str(EXAMPLE),
        ],
        tmp_path,
        env={**os.environ, **env},
    )


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_pydantic_ai_tt_run_record_offline_replay(tmp_path: Path, stream: bool):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"
    run_name = "pai-stream" if stream else "pai-agent"

    # Pass 1 — record
    r1 = _run_agent(tmp_path, run_name, up_base, stream=stream)
    assert r1.returncode == 0, r1.stderr + r1.stdout
    parsed = _parse_agent_stdout(r1.stdout)
    assert parsed["TT_GET_ORDER_COUNT"] == "1"
    assert parsed["TT_REFUND_ORDER_COUNT"] == "0"
    assert parsed["TT_OUTPUT"] == FINAL_ANSWER
    assert state.count >= 3
    assert any(a.startswith("Bearer ") and len(a) > 7 for a in state.authorizations)

    events_path = tmp_path / ".tracetape" / "runs" / run_name / "events.jsonl"
    events_raw = events_path.read_text(encoding="utf-8")
    assert "sk-live-secret-e2e-9999" not in events_raw
    assert "Bearer sk-live-secret-e2e-9999" not in events_raw

    from tracetape.schema import Kind
    from tracetape.storage import JsonlStore

    run = JsonlStore(tmp_path / ".tracetape").load(run_name)
    llm_spans = [s for s in run.spans if s.kind == Kind.LLM]
    tool_spans = [s for s in run.spans if s.kind == Kind.TOOL]
    assert len(llm_spans) == 3
    assert len(tool_spans) == 2
    assert len({s.id for s in run.spans}) == len(run.spans)
    tool_names = {s.name for s in tool_spans}
    assert "get_order" in tool_names
    assert "refund_order" in tool_names
    if stream is False:
        assert "total_tokens" in events_raw
        body = llm_spans[0].output.get("body") if isinstance(llm_spans[0].output, dict) else None
        assert isinstance(body, dict)
        usage = body.get("usage") or {}
        assert usage.get("total_tokens") == 30

    upstream.shutdown()
    before = state.count

    # Pass 2 — offline replay (upstream down)
    r2 = _run_agent(tmp_path, run_name, up_base, stream=stream)
    assert r2.returncode == 0, r2.stderr + r2.stdout
    parsed2 = _parse_agent_stdout(r2.stdout)
    assert parsed2["TT_OUTPUT"] == FINAL_ANSWER
    assert parsed2["TT_GET_ORDER_COUNT"] == "0"
    assert parsed2["TT_REFUND_ORDER_COUNT"] == "0"
    assert state.count == before


def test_pydantic_ai_diff_and_diagnose(tmp_path: Path):
    state = _UpstreamState()
    upstream = _start_upstream(state)
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"

    r_good = _run_agent(tmp_path, "pai-good", up_base, stream=False)
    assert r_good.returncode == 0, r_good.stderr
    r_bad = _run_agent(
        tmp_path,
        "pai-bad",
        up_base,
        stream=False,
        extra_env={"TRACETAPE_AGENT_PROMPT": "Refund order 99 urgently."},
    )
    assert r_bad.returncode == 0, r_bad.stderr
    upstream.shutdown()

    diff = _tt(["diff", "pai-good", "pai-bad"], tmp_path)
    assert diff.returncode in (0, 1)
    combined = (diff.stdout + diff.stderr).lower()
    assert "diverg" in combined or "mismatch" in combined or "diff" in combined

    contracts = tmp_path / "contracts.py"
    contracts.write_text(
        """
from tracetape.invariant import MaxCallsInvariant
from tracetape.metric import BehavioralContract, InvariantMetric, MinRate

INVARIANTS = [MaxCallsInvariant("one_get_order", "get_order", max_calls=1)]
CONTRACTS = [
    BehavioralContract(
        "one_get_order",
        InvariantMetric(INVARIANTS[0]),
        MinRate(threshold=1.0, max_drop=0.0),
    ),
]
""".strip(),
        encoding="utf-8",
    )
    bl = _tt(
        ["baseline", "create", "pai-bl", "--contracts", str(contracts), "pai-good"],
        tmp_path,
    )
    assert bl.returncode == 0, bl.stderr
    reg = _tt(["regress", "pai-bl", "--contracts", str(contracts), "pai-good"], tmp_path)
    assert reg.returncode == 0, reg.stderr + reg.stdout
    assert "regress" in (reg.stdout + reg.stderr).lower() or "pass" in reg.stdout.lower()

    diag = _tt(
        ["diagnose", "pai-bad", "--reference", "pai-good", "--budget", "8", "--top-k", "2"],
        tmp_path,
    )
    assert diag.returncode in (0, 1)
    assert diag.stdout.strip() or diag.stderr.strip()


def test_wheel_metadata_zero_runtime_deps():
    import tempfile
    import zipfile

    import tracetape

    ver = tracetape.__version__

    try:
        from build.__main__ import main as build_main
    except ImportError:
        pytest.skip("build not installed")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        build_main(["--outdir", str(td_path), str(ROOT)])
        wheels = list(td_path.glob(f"tracetape-{ver}*.whl"))
        sdists = list(td_path.glob(f"tracetape-{ver}*.tar.gz"))
        assert wheels and sdists, list(td_path.iterdir())
        proc = subprocess.run(
            [sys.executable, "-m", "twine", "check", *(str(p) for p in wheels + sdists)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

        with zipfile.ZipFile(wheels[0]) as zf:
            meta = zf.read(f"tracetape-{ver}.dist-info/METADATA").decode()
        for line in meta.splitlines():
            if line.startswith("Requires-Dist:"):
                assert "; extra ==" in line, line

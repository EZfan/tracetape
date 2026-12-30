"""Offline multi-step agent workflow: ``tt run`` + ``VCR`` tools + diff/regress/diagnose."""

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


def _start_llm_upstream():
    calls: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: ARG002
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                req = {}
            calls.append(req)
            body = json.dumps(
                {
                    "id": "chatcmpl-e2e",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ack"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 3,
                        "total_tokens": 15,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls


def _run_agent(
    tmp_path: Path, name: str, script_body: str, up_base: str
) -> subprocess.CompletedProcess:
    script = tmp_path / f"{name}.py"
    script.write_text(script_body, encoding="utf-8")
    return _tt(
        [
            "run",
            name,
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


GOOD_AGENT = """
import json
import os
import urllib.request
from tracetape import VCR

vcr = VCR(os.environ["TRACETAPE_RUN"])


@vcr.tool
def lookup_order(order_id: str) -> str:
    return f"order:{order_id}"


@vcr.tool
def check_inventory(sku: str) -> str:
    return f"stock:{sku}:42"


def llm_round(tag: str) -> None:
    base = os.environ["OPENAI_BASE_URL"].rstrip("/")
    payload = {
        "model": "stub-model",
        "messages": [{"role": "user", "content": tag}],
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer sk-live-secret", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        json.loads(resp.read())


with vcr.run():
    llm_round("start")
    lookup_order("A1")
    check_inventory("widget")
    llm_round("finish")
    print("AGENT_OK")
"""

BAD_DIFF_AGENT = GOOD_AGENT.replace(
    '    check_inventory("widget")',
    '    cancel_order("oops")',
).replace(
    '@vcr.tool\ndef check_inventory(sku: str) -> str:\n    return f"stock:{sku}:42"',
    '@vcr.tool\ndef check_inventory(sku: str) -> str:\n    return f"stock:{sku}:42"\n\n\n'
    '@vcr.tool\ndef cancel_order(code: str) -> str:\n    return f"cancelled:{code}"',
)

LOOP_AGENT = """
import os
from tracetape import VCR

vcr = VCR(os.environ["TRACETAPE_RUN"])


@vcr.tool
def lookup_order(order_id: str) -> str:
    return order_id


with vcr.run():
    for i in range(4):
        lookup_order(f"x{i}")
    print("LOOP_DONE")
"""

CONTRACTS_FILE = """
from tracetape import (
    BehavioralContract,
    ForbiddenInvariant,
    InvariantMetric,
    MaxConsecutiveInvariant,
    MinRate,
)

CONTRACTS = [
    BehavioralContract(
        id="no_cancel",
        metric=InvariantMetric(ForbiddenInvariant("no_cancel", ("tool", "cancel_order"))),
        policy=MinRate(threshold=1.0, max_drop=0.0),
    ),
    BehavioralContract(
        id="bounded_lookup",
        metric=InvariantMetric(
            MaxConsecutiveInvariant("bounded", "lookup_order", 2)
        ),
        policy=MinRate(threshold=1.0, max_drop=0.0),
    ),
]
"""


def test_e2e_agent_record_replay_diff_regress_diagnose(tmp_path: Path):
    upstream, llm_calls = _start_llm_upstream()
    up_base = f"http://127.0.0.1:{upstream.server_address[1]}"

    # (a) Baseline record + token / secret checks + offline replay
    r_good = _run_agent(tmp_path, "good", GOOD_AGENT, up_base)
    assert r_good.returncode == 0, r_good.stderr + r_good.stdout
    assert "AGENT_OK" in r_good.stdout
    assert len(llm_calls) == 2

    events_path = tmp_path / ".tracetape" / "runs" / "good" / "events.jsonl"
    events_raw = events_path.read_text(encoding="utf-8")
    assert "max_tokens" in events_raw and "1024" in events_raw
    assert "prompt_tokens" in events_raw or "total_tokens" in events_raw
    assert "sk-live-secret" not in events_raw
    assert "Authorization" not in events_raw

    upstream.shutdown()
    llm_before = len(llm_calls)
    r_replay = _run_agent(tmp_path, "good", GOOD_AGENT, up_base)
    assert r_replay.returncode == 0, r_replay.stderr
    assert len(llm_calls) == llm_before

    from tracetape.invariant import MaxConsecutiveInvariant, check_all
    from tracetape.storage import JsonlStore

    store = JsonlStore(tmp_path / ".tracetape")
    good_run = store.load("good")
    assert [s.name for s in good_run.spans if s.kind.value == "tool"] == [
        "lookup_order",
        "check_inventory",
    ]

    # (b) Prompt / tool drift via tt diff
    upstream2, _ = _start_llm_upstream()
    up2 = f"http://127.0.0.1:{upstream2.server_address[1]}"
    r_bad = _run_agent(tmp_path, "bad_diff", BAD_DIFF_AGENT, up2)
    assert r_bad.returncode == 0, r_bad.stderr
    upstream2.shutdown()

    diff = _tt(["diff", "good", "bad_diff"], tmp_path)
    assert diff.returncode == 1
    assert "FIRST OBSERVED DIVERGENCE" in diff.stdout
    assert "cancel_order" in diff.stdout or "INPUT_DIVERGENCE" in diff.stdout

    # (c) Behavioral contracts on good vs looping run
    upstream3, _ = _start_llm_upstream()
    up3 = f"http://127.0.0.1:{upstream3.server_address[1]}"
    _run_agent(tmp_path, "loop", LOOP_AGENT, up3)
    upstream3.shutdown()

    loop_run = store.load("loop")
    bounded = MaxConsecutiveInvariant("bounded", "lookup_order", 2)
    assert check_all(good_run, [bounded])[0].passed
    assert not check_all(loop_run, [bounded])[0].passed

    contracts = tmp_path / "contracts.py"
    contracts.write_text(CONTRACTS_FILE, encoding="utf-8")
    bl = _tt(
        [
            "baseline",
            "create",
            "stable",
            "--contracts",
            str(contracts),
            "--force",
            "good",
        ],
        tmp_path,
    )
    assert bl.returncode == 0, bl.stderr
    reg_ok = _tt(
        [
            "regress",
            "stable",
            "--contracts",
            str(contracts),
            "good",
        ],
        tmp_path,
    )
    assert reg_ok.returncode == 0, reg_ok.stdout + reg_ok.stderr
    reg_bad = _tt(
        [
            "regress",
            "stable",
            "--contracts",
            str(contracts),
            "bad_diff",
        ],
        tmp_path,
    )
    assert reg_bad.returncode != 0

    # (d) Counterfactual diagnose — no crash, actionable output
    diag = _tt(
        [
            "diagnose",
            "bad_diff",
            "--reference",
            "good",
            "--budget",
            "12",
            "--top-k",
            "2",
        ],
        tmp_path,
    )
    assert diag.returncode == 0, diag.stderr
    lowered = diag.stdout.lower()
    assert "counterfactual" in lowered or "candidate" in lowered or "sensitivity" in lowered

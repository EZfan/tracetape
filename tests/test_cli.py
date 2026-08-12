"""CLI smoke tests via subprocess (no real network, no API key)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "simple_agent.py"
EXAMPLE_V2 = ROOT / "examples" / "simple_agent_v2.py"


def _tt(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tracetape.cli.main", *args],
        capture_output=True,
        text=True,
        cwd=str(cwd),
    )


def test_record_then_replay_then_inspect(tmp_path):
    r = _tt(["record", "demo", "--", sys.executable, str(EXAMPLE)], tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / ".tracetape" / "runs" / "demo").exists()
    assert "recorded 2 span" in r.stdout
    assert "LIVE" in r.stderr  # per-span reporter streamed to stderr

    r2 = _tt(["replay", "demo", "--", sys.executable, str(EXAMPLE)], tmp_path)
    assert r2.returncode == 0, r2.stderr
    assert "2/2 interactions matched" in r2.stdout
    assert "upstream calls: 0" in r2.stdout
    assert "PASS" in r2.stdout
    assert "REPLAY" in r2.stderr

    r3 = _tt(["inspect", "demo"], tmp_path)
    assert r3.returncode == 0
    assert "search" in r3.stdout and "read_file" in r3.stdout
    assert "Tool calls:      2" in r3.stdout


def test_list_shows_run(tmp_path):
    _tt(["record", "demo", "--", sys.executable, str(EXAMPLE)], tmp_path)
    r = _tt(["list"], tmp_path)
    assert r.returncode == 0
    assert "demo" in r.stdout


def test_replay_mismatch_reports_fail(tmp_path):
    _tt(["record", "demo", "--", sys.executable, str(EXAMPLE)], tmp_path)
    r = _tt(["replay", "demo", "--", sys.executable, str(EXAMPLE_V2)], tmp_path)
    assert r.returncode != 0
    assert "FAIL" in r.stdout
    # The first call matched, the second diverged.
    assert "1/2" in r.stdout


def test_diff_cli_text_and_json(tmp_path):
    import json

    _tt(["record", "v1", "--", sys.executable, str(EXAMPLE)], tmp_path)
    _tt(["record", "v2", "--", sys.executable, str(EXAMPLE_V2)], tmp_path)

    r = _tt(["diff", "v1", "v2"], tmp_path)
    assert r.returncode == 1  # divergent runs -> exit 1
    assert "INPUT_DIVERGENCE" in r.stdout
    assert "read_file" in r.stdout
    assert "src/cache_utils.py" in r.stdout
    assert "FIRST OBSERVED DIVERGENCE" in r.stdout

    rj = _tt(["diff", "v1", "v2", "--format", "json"], tmp_path)
    data = json.loads(rj.stdout)
    assert data["clean"] is False
    assert data["first_divergence"]["type"] == "INPUT_DIVERGENCE"
    assert data["first_divergence"]["name"] == "read_file"


def test_diff_cli_identical_is_clean(tmp_path):
    _tt(["record", "a", "--", sys.executable, str(EXAMPLE)], tmp_path)
    _tt(["record", "b", "--", sys.executable, str(EXAMPLE)], tmp_path)
    r = _tt(["diff", "a", "b"], tmp_path)
    assert r.returncode == 0
    assert "No behavioral divergence detected" in r.stdout

"""CLI smoke tests via subprocess (no real network, no API key)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "simple_agent.py"
EXAMPLE_V2 = ROOT / "examples" / "simple_agent_v2.py"
EXAMPLE_STATEFUL = ROOT / "examples" / "stateful_agent.py"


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


def test_diff_cli_outcome_axis(tmp_path):
    _tt(["record", "a", "--", sys.executable, str(EXAMPLE)], tmp_path)
    _tt(["record", "b", "--", sys.executable, str(EXAMPLE)], tmp_path)
    r = _tt(["diff", "a", "b", "--outcome"], tmp_path)
    assert "Structural change" in r.stdout
    assert "Outcome regression" in r.stdout


def test_fork_cli_observation_replace(tmp_path):
    _tt(["record", "demo", "--", sys.executable, str(EXAMPLE)], tmp_path)
    fix = tmp_path / "fix.json"
    fix.write_text('"contents of src/cache_FIXED.py"', encoding="utf-8")

    r = _tt(
        [
            "fork",
            "demo",
            "--at",
            "2",
            "--replace-output",
            str(fix),
            "--",
            sys.executable,
            str(EXAMPLE),
        ],
        tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert "fork created" in r.stdout
    assert "demo_fork1" in r.stdout
    # the fork-point read_file output was replaced; the agent printed it
    assert "contents of src/cache_FIXED.py" in r.stdout
    # REPLAY prefix + FORK point streamed to stderr
    assert "REPLAY" in r.stderr and "FORK" in r.stderr

    g = _tt(["log", "--graph"], tmp_path)
    assert "demo" in g.stdout and "demo_fork1" in g.stdout
    assert "observation_replace" in g.stdout


def test_help_lists_v06_commands(tmp_path):
    r = _tt(["--help"], tmp_path)
    assert r.returncode == 0
    for token in ("baseline", "regress", "diagnose", "import"):
        assert token in r.stdout


def test_diagnose_cli_missing_run(tmp_path):
    r = _tt(["diagnose", "missing", "--reference", "also-missing"], tmp_path)
    assert r.returncode == 2
    assert "diagnose" in r.stderr.lower() or "No TraceTape" in r.stderr


def test_diagnose_cli_with_imported_runs(tmp_path):
    fix = Path(__file__).resolve().parent / "fixtures"
    store = tmp_path / ".tracetape"
    _tt(
        ["import", "fail", "--from", "atif", str(fix / "sample.atif.json"), "--store", str(store)],
        tmp_path,
    )
    _tt(
        [
            "import",
            "ref",
            "--from",
            "atif",
            str(fix / "sample_ref.atif.json"),
            "--store",
            str(store),
        ],
        tmp_path,
    )
    r = _tt(["diagnose", "fail", "--reference", "ref", "--budget", "6", "--top-k", "1"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Counterfactual" in r.stdout or "candidates" in r.stdout.lower()


def test_import_cli(tmp_path):
    fix = Path(__file__).resolve().parent / "fixtures" / "compact.jsonl"
    r = _tt(["import", "fromjsonl", "--from", "jsonl", str(fix)], tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / ".tracetape" / "runs" / "fromjsonl").exists()


def test_stateful_fork_isolated(tmp_path):
    """A fork of a workspace-recorded run restores boundary state into a temp
    workspace and never touches the user's checkout."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bug.txt").write_text("original bug")

    # record the agent in its workspace (workspace = cwd)
    r = _tt(
        ["record", "src", "--workspace", ".", "--", sys.executable, str(EXAMPLE_STATEFUL)],
        ws,
    )
    assert r.returncode == 1  # the source agent fails (NOT_FIXED) — that's the point
    assert "NOT_FIXED" in r.stderr
    recorded = (ws / "bug.txt").read_text()
    assert "patched but not fixed" in recorded  # record's write_file mutated it

    # fork at span 1 (read_file) replacing the observation with FIXED content
    fix = ws / "fix.json"
    fix.write_text('"a bug that is FIXED now"', encoding="utf-8")
    r2 = _tt(
        [
            "fork",
            "src",
            "--at",
            "1",
            "--replace-output",
            str(fix),
            "--",
            sys.executable,
            str(EXAMPLE_STATEFUL),
        ],
        ws,
    )
    assert r2.returncode == 0, r2.stderr
    assert "isolated workspace" in r2.stdout
    assert "FIXED:" in r2.stdout  # fork saw FIXED -> wrote FIXED -> check passed

    # ISOLATION: the user's bug.txt is untouched by the fork (it ran in a temp dir)
    assert (ws / "bug.txt").read_text() == recorded

    # the fork run is in the real store
    assert "src_fork1" in _tt(["log"], ws).stdout

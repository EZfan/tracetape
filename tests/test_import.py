"""External trajectory import (ATIF + JSONL) and downstream CLI integration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tracetape.canonical import match_key
from tracetape.diagnose import extract_candidates
from tracetape.importers import import_atif, import_jsonl
from tracetape.storage import JsonlStore

ROOT = Path(__file__).resolve().parent
FIX = ROOT / "fixtures"


def _tt(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tracetape.cli.main", *args],
        capture_output=True,
        text=True,
        cwd=str(cwd),
    )


def test_import_atif_roundtrip(store_root):
    events, outcome, duration_ms, prov = import_atif(FIX / "sample.atif.json")
    assert outcome == "pass"
    assert len(events) == 4  # two tool spans
    assert prov["source"] == "atif"
    store = JsonlStore(store_root)
    store.import_run(
        "fail", events=events, provenance=prov, outcome=outcome, duration_ms=duration_ms
    )
    run = store.load("fail")
    assert len(run.spans) == 2
    assert run.spans[0].name == "search"
    assert run.manifest.get("imported") is True


def test_import_jsonl_compact(store_root):
    events, outcome, _, prov = import_jsonl(FIX / "compact.jsonl")
    store = JsonlStore(store_root)
    store.import_run("j", events=events, provenance=prov, outcome=outcome, duration_ms=10.0)
    run = store.load("j")
    assert [s.name for s in run.spans] == ["search", "read"]


def test_import_cli_diff_check_baseline(tmp_path):
    store = tmp_path / ".tracetape"
    r = _tt(
        ["import", "fail", "--from", "atif", str(FIX / "sample.atif.json"), "--store", str(store)],
        tmp_path,
    )
    assert r.returncode == 0, r.stderr
    r2 = _tt(
        [
            "import",
            "ref",
            "--from",
            "atif",
            str(FIX / "sample_ref.atif.json"),
            "--store",
            str(store),
        ],
        tmp_path,
    )
    assert r2.returncode == 0, r2.stderr

    d = _tt(["diff", "fail", "ref"], tmp_path)
    assert d.returncode == 1
    assert "search" in d.stdout

    contracts = tmp_path / "contracts.py"
    contracts.write_text(
        """
from tracetape import BehavioralContract, InvariantMetric, MinRate, PrecedenceInvariant

INVARIANTS = [PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read"))]
CONTRACTS = [
    BehavioralContract("sbr", InvariantMetric(INVARIANTS[0]), MinRate(threshold=0.8, max_drop=0.2)),
]
""",
        encoding="utf-8",
    )
    c = _tt(["check", "fail", "--invariants", str(contracts)], tmp_path)
    assert c.returncode == 0

    _tt(
        ["import", "pass0", "--from", "jsonl", str(FIX / "compact.jsonl"), "--store", str(store)],
        tmp_path,
    )
    _tt(
        ["import", "pass1", "--from", "jsonl", str(FIX / "compact.jsonl"), "--store", str(store)],
        tmp_path,
    )
    _tt(
        [
            "baseline",
            "create",
            "stable",
            "--contracts",
            str(contracts),
            "pass0",
            "pass1",
        ],
        tmp_path,
    )
    reg = _tt(["regress", "stable", "--contracts", str(contracts), "pass0"], tmp_path)
    assert reg.returncode == 0


def test_imported_runs_support_diagnose_candidates(tmp_path):
    store_path = tmp_path / ".tracetape"
    _tt(
        [
            "import",
            "fail",
            "--from",
            "atif",
            str(FIX / "sample.atif.json"),
            "--store",
            str(store_path),
        ],
        tmp_path,
    )
    _tt(
        [
            "import",
            "ref",
            "--from",
            "atif",
            str(FIX / "sample_ref.atif.json"),
            "--store",
            str(store_path),
        ],
        tmp_path,
    )
    store = JsonlStore(store_path)
    cands, _ = extract_candidates(store.load("fail"), store.load("ref"))
    assert len(cands) == 1
    assert cands[0].tool_name == "search"


def test_golden_atif_events_match_key():
    events, _, _, _ = import_atif(FIX / "sample.atif.json")
    starts = [e for e in events if e["event"] == "span.start"]
    mk = match_key("tool", "search", {"q": "bug"})
    assert all(s["match_key"] == mk for s in starts)

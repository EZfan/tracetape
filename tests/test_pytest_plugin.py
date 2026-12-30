"""pytest11 plugin: options, fixture, and per-test markers."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def test_pytest_help_shows_tracetape_flags():
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "--tracetape-run" in proc.stdout
    assert "--tracetape-mode" in proc.stdout
    assert "--tracetape-store" in proc.stdout


def test_tracetape_fixture_record_and_env_restore(tmp_path):
    combined = tmp_path / "test_plugin_inline.py"
    combined.write_text(
        """
def test_with_fixture(tracetape):
    @tracetape.tool
    def add_one(x):
        return x + 1
    with tracetape.run():
        assert add_one(2) == 3
""",
        encoding="utf-8",
    )
    store = tmp_path / ".tracetape"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(combined),
            "-q",
            "--tracetape-run",
            "ci-run",
            "--tracetape-mode",
            "record",
            "--tracetape-store",
            str(store),
        ],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (store / "runs" / "ci-run").exists()
    assert os.environ.get("TRACETAPE_RUN") != "ci-run"


@pytest.mark.tracetape(name="marked-run", mode="record")
def test_marker_override(tracetape, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert tracetape.name == "marked-run"
    assert tracetape.mode.value == "record"

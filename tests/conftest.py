"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from tracetape import VCR


@pytest.fixture
def store_root(tmp_path) -> Path:
    return tmp_path / ".tracetape"


def make_vcr(store_root: Path, name: str = "test", mode: str | None = None) -> VCR:
    """A quiet VCR writing into an isolated tmp store."""
    return VCR(name, mode=mode, store_root=store_root, report=False)

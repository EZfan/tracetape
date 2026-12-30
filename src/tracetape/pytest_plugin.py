"""Pytest integration: ``tracetape`` fixture + ``@pytest.mark.tracetape`` overrides."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from .schema import Mode
from .session import VCR

_ENV_KEYS = ("TRACETAPE_MODE", "TRACETAPE_RUN", "TRACETAPE_STORE_ROOT", "TRACETAPE_WORKSPACE")


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("tracetape")
    group.addoption("--tracetape-run", action="store", default=None, help="TraceTape run name")
    group.addoption(
        "--tracetape-mode",
        action="store",
        default=None,
        choices=["replay", "record", "auto"],
        help="TraceTape mode (default: auto)",
    )
    group.addoption(
        "--tracetape-store",
        action="store",
        default=".tracetape",
        help="TraceTape store root (default: .tracetape)",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "tracetape(name, mode): per-test TraceTape run name / mode override",
    )


@pytest.fixture
def tracetape(request: pytest.FixtureRequest) -> Iterator[VCR]:
    mark = request.node.get_closest_marker("tracetape")
    mark_kw = mark.kwargs if mark else {}

    name = mark_kw.get("name") or request.config.getoption("--tracetape-run") or "pytest"
    mode = mark_kw.get("mode") or request.config.getoption("--tracetape-mode") or Mode.AUTO.value
    store = request.config.getoption("--tracetape-store")

    saved = {k: os.environ.get(k) for k in _ENV_KEYS}
    os.environ["TRACETAPE_RUN"] = str(name)
    os.environ["TRACETAPE_MODE"] = str(mode)
    os.environ["TRACETAPE_STORE_ROOT"] = str(store)
    vcr = VCR(str(name), mode=str(mode), store_root=store, report=False)
    try:
        yield vcr
    finally:
        for key, val in saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

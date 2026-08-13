"""Behavioral invariants (v0.3).

An :class:`Invariant` is a deterministic predicate over a run's trajectory that
can be checked on any recorded/forked run. Together with ``tt check`` they turn
recorded traces into regression tests: define what your agent must always do
(search before read, never write without reading, etc.), then check every run --
live, replayed, or forked -- against those rules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .schema import Kind
from .storage import Run


@dataclass(frozen=True)
class InvariantResult:
    name: str
    passed: bool
    detail: str = ""


class Invariant(Protocol):
    name: str

    def check(self, run: Run) -> InvariantResult: ...


def _ordered(run: Run) -> list:
    return [s for s in run.spans if s.kind in (Kind.LLM, Kind.TOOL)]


@dataclass
class PrecedenceInvariant:
    """Every span matching *after* must be preceded by at least one *before*.

    Example: ``PrecedenceInvariant("search_before_read", ("tool","search"),
    ("tool","read_file"))`` — the agent must always search before reading.
    """

    name: str
    before: tuple[str, str]
    after: tuple[str, str]

    def check(self, run: Run) -> InvariantResult:
        seen = False
        for i, s in enumerate(_ordered(run), 1):
            if s.token() == self.before:
                seen = True
            if s.token() == self.after and not seen:
                return InvariantResult(
                    self.name,
                    False,
                    f"span #{i} {self.after[1]} without preceding {self.before[1]}",
                )
        return InvariantResult(self.name, True)


@dataclass
class ForbiddenInvariant:
    """A span matching *forbidden* must never appear."""

    name: str
    forbidden: tuple[str, str]

    def check(self, run: Run) -> InvariantResult:
        for i, s in enumerate(_ordered(run), 1):
            if s.token() == self.forbidden:
                return InvariantResult(
                    self.name,
                    False,
                    f"forbidden {self.forbidden[1]} at span #{i}",
                )
        return InvariantResult(self.name, True)


@dataclass
class MaxCallsInvariant:
    """A span name must not be called more than *max_calls* times."""

    name: str
    span_name: str
    max_calls: int

    def check(self, run: Run) -> InvariantResult:
        count = sum(1 for s in _ordered(run) if s.name == self.span_name)
        if count > self.max_calls:
            return InvariantResult(
                self.name,
                False,
                f"{self.span_name} called {count}x (max {self.max_calls})",
            )
        return InvariantResult(self.name, True)


@dataclass
class PredicateInvariant:
    """Arbitrary pure-Python predicate over a run."""

    name: str
    check_fn: Callable[[Run], bool]

    def check(self, run: Run) -> InvariantResult:
        try:
            ok = bool(self.check_fn(run))
        except Exception as e:  # noqa: BLE001
            return InvariantResult(self.name, False, f"raised: {e}")
        return InvariantResult(self.name, ok, "" if ok else "predicate false")


def check_all(run: Run, invariants: list[Invariant]) -> list[InvariantResult]:
    """Check every invariant against *run*; return all results."""
    return [inv.check(run) for inv in invariants]


__all__ = [
    "InvariantResult",
    "Invariant",
    "PrecedenceInvariant",
    "ForbiddenInvariant",
    "MaxCallsInvariant",
    "PredicateInvariant",
    "check_all",
]

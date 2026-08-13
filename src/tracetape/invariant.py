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


# ------------------------------------------------------------------ scoped v0.4
@dataclass
class KeyPrecedenceInvariant:
    """Key-correlated precedence: every *after*(key=v) must be preceded by
    *before*(key=v). Example: read(path=x) must precede write(path=x) for the
    SAME x — a global read("a") does NOT satisfy write("b")."""

    name: str
    before: tuple[str, str]
    after: tuple[str, str]
    key: str

    def check(self, run: Run) -> InvariantResult:
        seen_keys: set = set()
        for i, s in enumerate(_ordered(run), 1):
            token = s.token()
            val = (s.input or {}).get(self.key) if isinstance(s.input, dict) else None
            if token == self.before and val is not None:
                seen_keys.add(val)
            if token == self.after and val is not None and val not in seen_keys:
                return InvariantResult(
                    self.name,
                    False,
                    f"span #{i} {self.after[1]}({self.key}={val}) without preceding {self.before[1]}({self.key}={val})",
                )
        return InvariantResult(self.name, True)


@dataclass
class MaxConsecutiveInvariant:
    """No more than *max_consecutive* consecutive calls to a span name."""

    name: str
    span_name: str
    max_consecutive: int

    def check(self, run: Run) -> InvariantResult:
        streak = 0
        for i, s in enumerate(_ordered(run), 1):
            if s.name == self.span_name:
                streak += 1
                if streak > self.max_consecutive:
                    return InvariantResult(
                        self.name,
                        False,
                        f"{self.span_name} called {streak}x consecutively ending at span #{i} (max {self.max_consecutive})",
                    )
            else:
                streak = 0
        return InvariantResult(self.name, True)


# ------------------------------------------------------------------ to_spec (v0.4.2)
class SpecSerializable:
    """Mixin: provides to_spec() for semantic fingerprinting."""

    def to_spec(self) -> dict:
        d = {"type": type(self).__name__}
        for k, v in vars(self).items():
            if not k.startswith("_"):
                d[k] = list(v) if isinstance(v, tuple) else v
        return d


def _patch_to_spec():
    """Add to_spec to all invariant classes."""
    import dataclasses

    for cls in [
        PrecedenceInvariant,
        ForbiddenInvariant,
        MaxCallsInvariant,
        PredicateInvariant,
        KeyPrecedenceInvariant,
        MaxConsecutiveInvariant,
    ]:
        if not hasattr(cls, "to_spec"):

            def make_to_spec(cls):
                def to_spec(self):
                    d = {"type": cls.__name__}
                    for f in dataclasses.fields(self):
                        v = getattr(self, f.name)
                        d[f.name] = list(v) if isinstance(v, tuple) else v
                    return d

                return to_spec

            cls.to_spec = make_to_spec(cls)


_patch_to_spec()

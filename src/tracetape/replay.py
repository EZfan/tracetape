"""Replay engine: strict global-sequential matcher + mismatch diagnostics.

The matcher is deliberately simple to make correctness easy to argue: recorded
spans (llm/tool) form a single ordered sequence; each replayed call must consume
the *next* expected span in order, matching kind, name, and match-key exactly.
Any deviation raises :class:`ReplayMismatch` with a rendered expected-vs-actual
diagnostic. There is intentionally no fuzzy/percentage matching.
"""

from __future__ import annotations

import importlib
from typing import Any

from . import jsondiff
from .schema import Kind, Span


class ReplayMismatch(Exception):
    """Raised when replayed behavior diverges from the cassette."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "mismatch",
        expected: Any = None,
        actual: Any = None,
        expected_span: Span | None = None,
        kind: str | None = None,
        name: str | None = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.expected = expected
        self.actual = actual
        self.expected_span = expected_span
        self.kind = kind
        self.name = name

    def render(self) -> str:
        lines = [f"ReplayMismatch [{self.reason}]: {self.args[0] if self.args else ''}"]
        if self.expected_span is not None:
            lines.append(f"  expected: {self.expected_span.kind.value} {self.expected_span.name}")
        if self.kind or self.name:
            lines.append(f"  actual:   {self.kind or '?'} {self.name or '?'}")
        if self.expected is not None and self.actual is not None:
            for d in jsondiff.diff_values(self.expected, self.actual, path="input")[:20]:
                lines.append("    " + d.render())
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()


class ReplayEngine:
    """Strict sequential matcher over recorded spans (llm/tool only).

    ``expect`` validates the next call against the next recorded span and only
    advances the cursor on a successful match, so ``matched`` always reflects
    fully-replayed spans (not merely consumed ones).
    """

    def __init__(self, spans: list[Span]):
        self._spans = [s for s in spans if s.kind in (Kind.LLM, Kind.TOOL)]
        self._i = 0
        self.matched = 0

    @property
    def total(self) -> int:
        return len(self._spans)

    @property
    def consumed(self) -> int:
        return self._i

    @property
    def remaining(self) -> int:
        return len(self._spans) - self._i

    @property
    def all_matched(self) -> bool:
        return self._i == len(self._spans)

    def expect(self, kind: Kind, name: str, actual_mk: str, actual_input: Any) -> Span:
        if self._i >= len(self._spans):
            raise ReplayMismatch(
                f"cassette exhausted; unexpected extra {kind.value} call: {name}",
                reason="extra_call",
                actual=actual_input,
                kind=kind.value,
                name=name,
            )
        expected = self._spans[self._i]
        if expected.kind != kind or expected.name != name:
            raise ReplayMismatch(
                f"expected {expected.kind.value}/{expected.name} but got {kind.value}/{name}",
                reason="control_flow",
                expected_span=expected,
                kind=kind.value,
                name=name,
            )
        if expected.match_key != actual_mk:
            raise ReplayMismatch(
                f"input divergence on {kind.value}/{name}",
                reason="input_divergence",
                expected=expected.input,
                actual=actual_input,
                expected_span=expected,
                kind=kind.value,
                name=name,
            )
        self._i += 1
        self.matched += 1
        return expected


def reconstruct_error(error: dict) -> Exception:
    """Best-effort re-raise of a recorded exception by qualified type name."""
    qualified = error.get("type", "Exception")
    message = error.get("message", "")
    cls = _resolve_exception(qualified)
    if cls is None:
        return RuntimeError(f"{qualified}: {message}")
    try:
        return cls(message)
    except Exception:
        return RuntimeError(f"{qualified}: {message}")


def _resolve_exception(qualified: str):
    import builtins

    if "." in qualified:
        mod, _, name = qualified.rpartition(".")
        if mod == "builtins":
            return getattr(builtins, name, None)
        try:
            return getattr(importlib.import_module(mod), name, None)
        except Exception:
            return None
    return getattr(builtins, qualified, None)


# re-exported under a private alias for session.py (keeps the underscore convention)
_reconstruct_error = reconstruct_error

"""Deterministic verifiers (no LLM judge).

A verifier reduces a run to a boolean pass/fail. ``VerificationContext`` carries
the run plus the isolated workspace it ran in (for stateful forks / experiments),
so a ``CommandVerifier`` like ``["pytest", "-q"]`` runs against the fork's
workspace, not the user's real checkout.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .storage import Run


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class VerificationContext:
    run: Run
    workspace: Path | None = None


class Verifier(Protocol):
    def evaluate(self, ctx: VerificationContext) -> VerificationResult: ...


@dataclass
class OutcomeVerifier:
    """Default: a run passed iff its manifest outcome is ``pass``."""

    def evaluate(self, ctx: VerificationContext) -> VerificationResult:
        ok = ctx.run.outcome == "pass"
        return VerificationResult(ok, ctx.run.outcome)


@dataclass
class CommandVerifier:
    """Run a command in the run's workspace; exit 0 => pass."""

    command: list[str]

    def evaluate(self, ctx: VerificationContext) -> VerificationResult:
        cwd = str(ctx.workspace) if ctx.workspace else None
        try:
            rc = subprocess.run(self.command, cwd=cwd, capture_output=True, text=True).returncode
        except OSError as e:
            return VerificationResult(False, f"command failed: {e}")
        return VerificationResult(rc == 0, f"exit {rc}")


@dataclass
class PredicateVerifier:
    """Arbitrary pure-Python predicate over a verification context."""

    check: Callable[[VerificationContext], bool]
    name: str = "predicate"

    def evaluate(self, ctx: VerificationContext) -> VerificationResult:
        try:
            ok = bool(self.check(ctx))
        except Exception as e:  # noqa: BLE001 - a verifier must not crash its caller
            return VerificationResult(False, f"{self.name} raised: {e}")
        return VerificationResult(ok, "" if ok else f"{self.name} false")

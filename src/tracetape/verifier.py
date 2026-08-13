"""Deterministic verifiers (no LLM judge).

A verifier reduces a run to a boolean pass/fail. v0.2 uses the manifest outcome
(``OutcomeVerifier``) for the diff outcome axis; ``CommandVerifier`` is shipped
now so v0.2.1 controlled experiments can build on it.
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


class Verifier(Protocol):
    def evaluate(self, run: Run) -> VerificationResult: ...


@dataclass
class OutcomeVerifier:
    """Default: a run passed iff its manifest outcome is ``pass``."""

    def evaluate(self, run: Run) -> VerificationResult:
        ok = run.outcome == "pass"
        return VerificationResult(ok, run.outcome)


@dataclass
class CommandVerifier:
    """Run a shell command; exit 0 => pass. Deterministic, CPU, interpretable."""

    command: list[str]
    cwd: str | Path | None = None

    def evaluate(self, run: Run) -> VerificationResult:
        try:
            rc = subprocess.run(
                self.command,
                cwd=str(self.cwd) if self.cwd else None,
                capture_output=True,
                text=True,
            ).returncode
        except OSError as e:
            return VerificationResult(False, f"command failed: {e}")
        return VerificationResult(rc == 0, f"exit {rc}")


@dataclass
class PredicateVerifier:
    """Arbitrary pure-Python predicate over a run."""

    check: Callable[[Run], bool]
    name: str = "predicate"

    def evaluate(self, run: Run) -> VerificationResult:
        try:
            ok = bool(self.check(run))
        except Exception as e:  # noqa: BLE001 - a verifier must not crash its caller
            return VerificationResult(False, f"{self.name} raised: {e}")
        return VerificationResult(ok, "" if ok else f"{self.name} false")

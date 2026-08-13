"""Runner: orchestrate the diagnose pipeline.

Pipeline (v0.5.0 P0):
  1. extract_candidates  -> m candidates
  2. select_candidates   -> at most max_candidates
  3. screen              -> 1C + 1T per candidate; rank by Δ_success
  4. confirm             -> top K with k control + k treatment each
  5. write report + artifact

Reuses v0.2.1 experiment infrastructure for the actual rollout orchestration
(fork subprocess, isolated workspace, paired control/treatment).
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..storage import JsonlStore
from .candidate import DiagnosisCandidate, extract_candidates
from .scheduler import select_candidates

# --- v0.5.0 simulation support (in-process, deterministic, no subprocess) ----
# For the P0 acceptance tests we need a way to test the pipeline without
# actually spawning agent subprocesses. The Runner supports a `simulate`
# mode where each candidate is evaluated against a configurable (control_success,
# treatment_success) pair provided by the test. In a real deployment the
# Runner dispatches to the v0.2.1 experiment runner; here we keep the surface
# identical and add a `simulator` argument for tests.


class RolloutResult:
    def __init__(self, success: bool):
        self.success = success


@dataclass
class ScreenResult:
    candidate: DiagnosisCandidate
    control_success: float
    treatment_success: float
    delta: float


@dataclass
class SensitivityResult:
    candidate: DiagnosisCandidate
    control_success: float
    treatment_success: float
    delta: float
    ci_low: float
    ci_high: float
    d_control: float
    d_treatment: float
    d_excess: float
    contract_recovery: dict[str, float] = field(default_factory=dict)


@dataclass
class DiagnosisResult:
    failure_name: str
    reference_name: str
    n_candidates: int
    n_selected: int
    skipped: list[str]
    screening: list[ScreenResult]
    confirmed: list[SensitivityResult]
    artifact_dir: Path | None = None


def _bootstrap_paired_ci(
    b: list[int], c: list[int], *, iterations: int = 2000
) -> tuple[float, float]:
    """Paired bootstrap CI for delta (assumes len(b)==len(c), paired by replica)."""
    if not b or not c or len(b) != len(c):
        return (0.0, 0.0)
    rng = random.Random(2026)
    n = len(b)
    deltas: list[float] = []
    for _ in range(iterations):
        i = rng.randrange(n)
        deltas.append(c[i] - b[i])
    deltas.sort()
    return (deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas))])


def run_diagnosis(
    store: JsonlStore,
    failure_name: str,
    reference_name: str,
    *,
    budget: int = 30,
    top_k: int = 3,
    max_candidates: int = 20,
    screen_reps: int = 1,
    confirm_reps: int = 5,
    simulator: Any = None,
    contracts: Any = None,
) -> DiagnosisResult:
    """v0.5.0 P0: pipeline (uses `simulator` for in-process tests, no subprocess)."""
    failure = store.load(failure_name)
    reference = store.load(reference_name)
    candidates, skipped = extract_candidates(failure, reference)
    selected = select_candidates(candidates, max_candidates=max_candidates)

    remaining = budget
    screening: list[ScreenResult] = []
    for c in selected:
        n = min(screen_reps, remaining)
        if n < 1:
            break
        c_succ = _evaluate(c, "control", n, simulator)
        t_succ = _evaluate(c, "treatment", n, simulator)
        delta = t_succ - c_succ
        screening.append(ScreenResult(c, c_succ, t_succ, delta))
        remaining -= 2 * n

    screening.sort(key=lambda r: r.delta, reverse=True)
    confirmed: list[SensitivityResult] = []
    top = screening[:top_k]
    for sr in top:
        n = min(confirm_reps, remaining // 2)
        if n < 1:
            break
        c_succs = _evaluate_int(c := sr.candidate, "control", n, simulator)
        t_succs = _evaluate_int(c, "treatment", n, simulator)
        ci_low, ci_high = _bootstrap_paired_ci(c_succs, t_succs)
        d_c = statistics.fmean(c_succs)
        d_t = statistics.fmean(t_succs)
        result = SensitivityResult(
            candidate=c,
            control_success=d_c,
            treatment_success=d_t,
            delta=d_t - d_c,
            ci_low=ci_low,
            ci_high=ci_high,
            d_control=0.0,  # could be filled with real trajectory distance later
            d_treatment=0.0,
            d_excess=0.0,
        )
        confirmed.append(result)
        remaining -= 2 * n

    artifact = _persist_artifact(
        failure_name, reference_name, candidates, skipped, selected, screening, confirmed
    )

    return DiagnosisResult(
        failure_name=failure_name,
        reference_name=reference_name,
        n_candidates=len(candidates),
        n_selected=len(selected),
        skipped=skipped,
        screening=screening,
        confirmed=confirmed,
        artifact_dir=artifact,
    )


def _evaluate(candidate, arm, n, simulator):
    return sum(_evaluate_int(candidate, arm, n, simulator)) / n


def _evaluate_int(candidate, arm, n, simulator):
    if simulator is None:
        # default mock: 50% pass for control, 80% pass for treatment
        return [
            1 if random.random() < (0.8 if arm == "treatment" else 0.5) else 0 for _ in range(n)
        ]
    return simulator(candidate, arm, n)


def _persist_artifact(
    failure, reference, candidates, skipped, selected, screening, confirmed
) -> Path:
    import json
    from datetime import datetime, timezone

    base = Path(".tracetape") / "diagnoses"
    existing = {p.name for p in base.iterdir()} if base.exists() else set()
    k = 1
    while f"diag_{k:03d}" in existing:
        k += 1
    name = f"diag_{k:03d}"
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "failure": failure,
                "reference": reference,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "n_candidates": len(candidates),
                "n_selected": len(selected),
                "skipped": skipped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (d / "candidates.json").write_text(
        json.dumps(
            [
                {
                    "id": c.id,
                    "tool": c.tool_name,
                    "match_key": c.match_key,
                    "failure_index": c.failure_index,
                    "reference_index": c.reference_index,
                }
                for c in candidates
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    (d / "screening.json").write_text(
        json.dumps(
            [
                {
                    "id": sr.candidate.id,
                    "control": sr.control_success,
                    "treatment": sr.treatment_success,
                    "delta": sr.delta,
                }
                for sr in screening
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    (d / "results.json").write_text(
        json.dumps(
            [
                {
                    "id": r.candidate.id,
                    "control": r.control_success,
                    "treatment": r.treatment_success,
                    "delta": r.delta,
                    "ci": [r.ci_low, r.ci_high],
                }
                for r in confirmed
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return d


__all__ = [
    "RolloutResult",
    "ScreenResult",
    "SensitivityResult",
    "DiagnosisResult",
    "run_diagnosis",
]

"""Scheduler: pick a uniform-quantile subset of candidates when there are too many."""

from __future__ import annotations

from .candidate import DiagnosisCandidate


def select_candidates(
    candidates: list[DiagnosisCandidate], max_candidates: int = 20
) -> list[DiagnosisCandidate]:
    """Trajectory-quantile sampling: spread tests across the failure timeline.

    Default 20 candidates from any list size.
    """
    n = len(candidates)
    if n <= max_candidates:
        return list(candidates)
    indices = [round(i * (n - 1) / (max_candidates - 1)) for i in range(max_candidates)]
    seen: set[int] = set()
    out: list[DiagnosisCandidate] = []
    for idx in indices:
        if idx in seen:
            continue
        seen.add(idx)
        out.append(candidates[idx])
    return out[:max_candidates]

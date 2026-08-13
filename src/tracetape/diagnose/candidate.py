"""Diagnosis candidate: a single tool boundary under observation transplant.

A candidate is the pair of (failure span, reference span) at the **same canonical
tool call** (same ``match_key``) whose observed outputs differ. Extracting these
requires the ``match_key`` computed at record time (which already excludes
volatile fields), so we never confuse ``search("PyTorch bug")`` with
``search("NumPy bug")``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..redact import contains_redaction
from ..schema import Kind
from ..storage import Run
from .align import aligned_pairs


@dataclass(frozen=True)
class DiagnosisCandidate:
    id: str
    failure_index: int
    reference_index: int
    failure_span_id: str
    reference_span_id: str
    tool_name: str
    match_key: str
    failure_output: Any
    reference_output: Any
    failure_error: dict | None = None
    reference_error: dict | None = None
    # distances, computed lazily
    prefix_distance: float = 0.0


def extract_candidates(failure: Run, reference: Run) -> tuple[list[DiagnosisCandidate], list[str]]:
    """Extract all compatible observation-transplant candidates from the
    aligned failure↔reference traces.

    Compatibility rule (v0.5.0 P0):
      - aligned pair
      - same kind (tool/tool)
      - same ``match_key`` (canonical tool call)
      - different observed output (or one errored, one didn't)
      - neither payload is redacted (refuses to transplant secrets)
    """
    skip: list[str] = []
    pairs = aligned_pairs(failure.spans, reference.spans)
    candidates: list[DiagnosisCandidate] = []
    seen_keys: set[tuple] = set()
    for f_idx, r_idx, f_span, r_span in pairs:
        if f_span.kind != Kind.TOOL or r_span.kind != Kind.TOOL:
            continue
        if f_span.token() != r_span.token():
            continue
        if f_span.match_key != r_span.match_key:
            continue
        if f_span.match_key in seen_keys:
            continue
        # detect identical observation
        if f_span.output == r_span.output and f_span.error == r_span.error:
            skip.append(f"span #{f_idx + 1} {f_span.name}: identical observation in both runs")
            continue
        # reject redacted payloads (cannot re-feed secrets to a live agent)
        if (
            contains_redaction(f_span.input)
            or contains_redaction(r_span.output)
            or contains_redaction(f_span.output)
        ):
            skip.append(
                f"span #{f_idx + 1} {f_span.name}: redacted payload in input or reference output"
            )
            continue
        seen_keys.add(f_span.match_key)
        candidates.append(
            DiagnosisCandidate(
                id=f"C{len(candidates) + 1:03d}",
                failure_index=f_idx,
                reference_index=r_idx,
                failure_span_id=f_span.id,
                reference_span_id=r_span.id,
                tool_name=f_span.name,
                match_key=f_span.match_key,
                failure_output=f_span.output,
                reference_output=r_span.output,
                failure_error=f_span.error,
                reference_error=r_span.error,
            )
        )
    return candidates, skip

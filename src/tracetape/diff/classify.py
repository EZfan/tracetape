"""Divergence classification over an alignment.

Given the aligned steps from :mod:`tracetape.diff.align`, walk them in order and
emit a :class:`Divergence` for the first behavioral change at each position:

* ``CONTROL_FLOW``      -- a span present in one run but not the other (INSERT/DELETE)
* ``INPUT_DIVERGENCE``  -- aligned pair whose ``input`` differs
* ``OBSERVATION_DIVERGENCE`` -- aligned TOOL, same input, different ``output``
* ``DECISION_DIVERGENCE``    -- aligned LLM,  same input, different ``output`` (the model decided differently)
* ``ERROR_DIVERGENCE``  -- aligned pair whose error state differs

Timing drift is deliberately NOT a behavioral divergence; see :func:`perf_drift`.

Only the *first* divergence at a given aligned position is reported (e.g. if
input differs, we don't also speculate about the output), which keeps the
classification structural and avoids causal claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import jsondiff
from ..jsondiff import FieldDelta
from ..schema import Kind, Span
from .align import AlignStep, Op

CONTROL_FLOW = "CONTROL_FLOW"
INPUT_DIVERGENCE = "INPUT_DIVERGENCE"
OBSERVATION_DIVERGENCE = "OBSERVATION_DIVERGENCE"
DECISION_DIVERGENCE = "DECISION_DIVERGENCE"
ERROR_DIVERGENCE = "ERROR_DIVERGENCE"


@dataclass
class Divergence:
    kind: str
    step_index: int  # position within the alignment
    a: Span | None
    b: Span | None
    deltas: list[FieldDelta] = field(default_factory=list)
    detail: str = ""


def classify(steps: list[AlignStep]) -> list[Divergence]:
    out: list[Divergence] = []
    for idx, step in enumerate(steps):
        if step.op == Op.INSERT:
            out.append(Divergence(CONTROL_FLOW, idx, None, step.b, detail="span added in B"))
            continue
        if step.op == Op.DELETE:
            out.append(Divergence(CONTROL_FLOW, idx, step.a, None, detail="span removed from A"))
            continue
        # MATCH
        a, b = step.a, step.b
        assert a is not None and b is not None
        if _error_diverged(a, b):
            out.append(Divergence(ERROR_DIVERGENCE, idx, a, b, detail=_error_detail(a, b)))
            continue
        d_in = jsondiff.diff_values(a.input, b.input, path="input")
        if d_in:
            out.append(Divergence(INPUT_DIVERGENCE, idx, a, b, deltas=d_in))
            continue
        d_out = jsondiff.diff_values(a.output, b.output, path="output")
        if d_out:
            kind = DECISION_DIVERGENCE if a.kind == Kind.LLM else OBSERVATION_DIVERGENCE
            out.append(Divergence(kind, idx, a, b, deltas=d_out))
    return out


def _error_diverged(a: Span, b: Span) -> bool:
    if (a.error is None) != (b.error is None):
        return True
    if a.error and b.error:
        return a.error.get("type") != b.error.get("type")
    return False


def _error_detail(a: Span, b: Span) -> str:
    ea = a.error.get("type") if a.error else "ok"
    eb = b.error.get("type") if b.error else "ok"
    return f"{ea} -> {eb}"


def perf_drift(
    steps: list[AlignStep], *, ratio: float = 2.0, abs_min_ms: float = 50.0
) -> list[tuple[int, Span, Span, float, float]]:
    """Timing drift on aligned MATCH pairs (reported separately, never behavioral)."""
    out: list[tuple[int, Span, Span, float, float]] = []
    for idx, step in enumerate(steps):
        if step.op != Op.MATCH or step.a is None or step.b is None:
            continue
        da = step.a.duration_ms or 0.0
        db = step.b.duration_ms or 0.0
        hi = max(da, db)
        if hi < abs_min_ms:
            continue
        lo = min(da, db)
        if lo <= 0 or (hi / lo) >= ratio:
            out.append((idx, step.a, step.b, da, db))
    return out

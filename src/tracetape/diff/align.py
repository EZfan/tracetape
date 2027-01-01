"""Structural alignment of two span sequences via LCS.

Each span maps to a token ``(kind, name)``; two tokens are equal iff both fields
match. We compute the longest common subsequence of tokens and backtrack it into
a list of ``MATCH`` / ``INSERT`` (in B only) / ``DELETE`` (in A only) steps. This
handles traces of unequal length and reordered steps without misaligning the
shared backbone.

Among equal-length LCS alignments we maximize, in order: aligned pairs with
identical ``input``, then aligned pairs with identical ``output`` and error state.
When backtracking, edits (INSERT/DELETE) win ties over MATCH so identical-token
appends and prepends stay at the correct alignment index.

Plain LCS is chosen over Needleman-Wunsch for the MVP: with binary token
equality and no substitution score, NW collapses to LCS, so the simpler
algorithm wins. ``align`` is shaped so a scored variant can drop in later (the
documented upgrade for "same kind, different name" mismatch handling).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .. import jsondiff
from ..schema import Span

# DP cell: (LCS length on tokens, matched identical inputs, matched identical output+error)
_Score = tuple[int, int, int]
_ZERO: _Score = (0, 0, 0)


class Op(str, Enum):
    MATCH = "match"  # aligned pair with equal (kind, name)
    INSERT = "insert"  # present in B only (added in B)
    DELETE = "delete"  # present in A only (removed from A)


@dataclass(frozen=True)
class AlignStep:
    op: Op
    a: Span | None
    b: Span | None

    @property
    def is_match(self) -> bool:
        return self.op == Op.MATCH


def _eq(a: Span, b: Span) -> bool:
    return a.token() == b.token()


def _input_eq(a: Span, b: Span) -> bool:
    return jsondiff.equal(a.input, b.input)


def _full_eq(a: Span, b: Span) -> bool:
    """Same output and error semantics as :mod:`tracetape.diff.classify`."""
    if (a.error is None) != (b.error is None):
        return False
    if a.error and b.error and a.error.get("type") != b.error.get("type"):
        return False
    return jsondiff.equal(a.output, b.output)


def _match_score(prev: _Score, a: Span, b: Span) -> _Score:
    in_eq = 1 if _input_eq(a, b) else 0
    full_eq = 1 if _full_eq(a, b) else 0
    return (prev[0] + 1, prev[1] + in_eq, prev[2] + full_eq)


def align(a: list[Span], b: list[Span]) -> list[AlignStep]:
    """Return the LCS alignment of ``a`` and ``b`` as ordered steps."""
    m, n = len(a), len(b)
    C: list[list[_Score]] = [[_ZERO] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = a[i - 1]
        row, prev = C[i], C[i - 1]
        for j in range(1, n + 1):
            best = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
            if _eq(ai, b[j - 1]):
                match = _match_score(prev[j - 1], ai, b[j - 1])
                if match > best:
                    best = match
            row[j] = best

    steps: list[AlignStep] = []
    i, j = m, n
    while i > 0 or j > 0:
        cur = C[i][j]
        # Prefer trailing edits over MATCH when scores tie (prefix aligns first).
        if j > 0 and C[i][j - 1] == cur:
            steps.append(AlignStep(Op.INSERT, None, b[j - 1]))
            j -= 1
        elif i > 0 and C[i - 1][j] == cur:
            steps.append(AlignStep(Op.DELETE, a[i - 1], None))
            i -= 1
        elif i > 0 and j > 0 and _eq(a[i - 1], b[j - 1]):
            steps.append(AlignStep(Op.MATCH, a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        else:
            raise RuntimeError("backtrack invariant violated")
    steps.reverse()
    return steps


def distance(a: list[Span], b: list[Span]) -> float:
    """Normalized trajectory distance in ``[0, 1]`` from the LCS alignment.

    0 = identical backbone, 1 = fully disjoint. Reused for the experiment's
    control/treatment noise-floor metric (``D_excess = D_treatment - D_control``).
    """
    if not a and not b:
        return 0.0
    steps = align(a, b)
    edits = sum(1 for s in steps if s.op in (Op.INSERT, Op.DELETE))
    return edits / max(len(a), len(b))

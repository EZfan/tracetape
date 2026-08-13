"""Structural alignment of two span sequences via LCS.

Each span maps to a token ``(kind, name)``; two tokens are equal iff both fields
match. We compute the longest common subsequence of tokens and backtrack it into
a list of ``MATCH`` / ``INSERT`` (in B only) / ``DELETE`` (in A only) steps. This
handles traces of unequal length and reordered steps without misaligning the
shared backbone.

Plain LCS is chosen over Needleman-Wunsch for the MVP: with binary token
equality and no substitution score, NW collapses to LCS, so the simpler
algorithm wins. ``align`` is shaped so a scored variant can drop in later (the
documented upgrade for "same kind, different name" mismatch handling).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..schema import Span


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


def align(a: list[Span], b: list[Span]) -> list[AlignStep]:
    """Return the LCS alignment of ``a`` and ``b`` as ordered steps."""
    m, n = len(a), len(b)
    # C[i][j] = length of LCS of a[:i] and b[:j]
    C = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = a[i - 1]
        row, prev = C[i], C[i - 1]
        for j in range(1, n + 1):
            if _eq(ai, b[j - 1]):
                row[j] = prev[j - 1] + 1
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]

    steps: list[AlignStep] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and _eq(a[i - 1], b[j - 1]):
            steps.append(AlignStep(Op.MATCH, a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif j > 0 and (i == 0 or C[i][j - 1] >= C[i - 1][j]):
            # Deterministic tie-break: prefer INSERT when scores tie.
            steps.append(AlignStep(Op.INSERT, None, b[j - 1]))
            j -= 1
        else:
            steps.append(AlignStep(Op.DELETE, a[i - 1], None))
            i -= 1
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

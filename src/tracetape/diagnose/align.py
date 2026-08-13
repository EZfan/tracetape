"""InterventionAlignment: NOT the same as v0.1 structural LCS.

Two tool spans are "compatible for observation transplant" only if they share the
same canonical tool call. Since ``match_key`` may be None on a manually-built
Span (it is populated by the recorder), we fall back to ``(kind, name, input)``
matching for the diagnose test path.
"""

from __future__ import annotations

from ..canonical import match_key
from ..schema import Kind


def _span_match_key(s) -> str:
    return s.match_key or match_key(s.kind.value, s.name, s.input)


def aligned_pairs(failure, reference) -> list:
    """Greedy match: pair tool spans with same (kind, name, match_key-or-input)."""
    out: list = []
    j = 0
    for i, f in enumerate(failure):
        if f.kind not in (Kind.LLM, Kind.TOOL):
            continue
        fkey = _span_match_key(f)
        while j < len(reference):
            r = reference[j]
            if (
                r.kind in (Kind.LLM, Kind.TOOL)
                and f.token() == r.token()
                and _span_match_key(r) == fkey
            ):
                out.append((i, j, f, r))
                j += 1
                break
            j += 1
    return out

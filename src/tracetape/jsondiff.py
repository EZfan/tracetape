"""Recursive structural diff of two JSON-like values.

Used both for replay-mismatch diagnostics and for the field-level stage of the
trace differ. Emits path-tagged deltas (``input.path``, ``output.0.id``) so the
terminal renderer can point exactly at what changed. Lists are compared by index
(agent payloads are ordered); dicts by key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FieldDelta:
    path: str
    old: Any
    new: Any
    op: str  # "change" | "add" | "remove"

    def render(self) -> str:
        if self.op == "add":
            return f"{self.path}:  + {self.new!r}"
        if self.op == "remove":
            return f"{self.path}:  - {self.old!r}"
        return f"{self.path}:  {self.old!r} -> {self.new!r}"


def diff_values(a: Any, b: Any, path: str = "") -> list[FieldDelta]:
    out: list[FieldDelta] = []
    _walk(a, b, path, out)
    return out


def equal(a: Any, b: Any) -> bool:
    return not diff_values(a, b)


def _join(path: str, key: Any) -> str:
    return f"{path}.{key}" if path else str(key)


def _walk(a: Any, b: Any, path: str, out: list[FieldDelta]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = _join(path, k)
            if k not in a:
                out.append(FieldDelta(p, None, b[k], "add"))
            elif k not in b:
                out.append(FieldDelta(p, a[k], None, "remove"))
            else:
                _walk(a[k], b[k], p, out)
    elif isinstance(a, list) and isinstance(b, list):
        for i in range(max(len(a), len(b))):
            p = _join(path, i)
            if i >= len(a):
                out.append(FieldDelta(p, None, b[i], "add"))
            elif i >= len(b):
                out.append(FieldDelta(p, a[i], None, "remove"))
            else:
                _walk(a[i], b[i], p, out)
    else:
        if a != b:
            out.append(FieldDelta(path or "<root>", a, b, "change"))

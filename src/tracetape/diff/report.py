"""DiffReport: the result of comparing two runs, with terminal + JSON rendering.

``compare(name_a, run_a, name_b, run_b)`` aligns the two span sequences, classifies
divergences, and returns a :class:`DiffReport`. ``render_text`` produces the
README-style "first observed divergence" output; ``to_dict`` is machine-readable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..storage import Run
from .align import AlignStep, Op, align
from .classify import Divergence, classify, perf_drift

_RULE = "\u2500" * 52


@dataclass
class DiffReport:
    name_a: str
    run_a: Run
    name_b: str
    run_b: Run
    steps: list[AlignStep] = field(default_factory=list)
    divergences: list[Divergence] = field(default_factory=list)
    perf: list[tuple[int, Any, Any, float, float]] = field(default_factory=list)

    @property
    def first_divergence(self) -> Divergence | None:
        return self.divergences[0] if self.divergences else None

    @property
    def aligned_matches(self) -> int:
        return sum(1 for s in self.steps if s.op == Op.MATCH)

    @property
    def max_spans(self) -> int:
        return max(len(self.run_a.spans), len(self.run_b.spans))

    @property
    def is_clean(self) -> bool:
        return not self.divergences

    @property
    def structural_change(self) -> bool:
        return not self.is_clean

    @property
    def outcome_regression(self) -> bool:
        """True only when A passed and B failed (a real regression, not just a
        different trajectory). different trajectory != regression."""
        return self.run_a.outcome == "pass" and self.run_b.outcome == "fail"

    def render_axes(self) -> str:
        return (
            f"Structural change: {'YES' if self.structural_change else 'no'}\n"
            f"Outcome regression: {'YES' if self.outcome_regression else 'no'}"
            f"  ({self.run_a.outcome.upper()} -> {self.run_b.outcome.upper()})\n"
            "Effect change:     n/a (v0.2.1)\n"
        )

    # --- terminal rendering ---
    def render_text(self) -> str:
        lines: list[str] = ["Agent behavior diff", _RULE, ""]
        lines.append(self._run_line(self.name_a, self.run_a, "A"))
        lines.append(self._run_line(self.name_b, self.run_b, "B"))
        lines.append("")
        lines.append(f"Aligned spans: {self.aligned_matches} / {self.max_spans}")
        lines.append(self.render_axes())
        lines.extend(self._aligned_table())
        lines.append("")

        div = self.first_divergence
        if div is None:
            lines.append("No behavioral divergence detected.")
        else:
            lines.extend(self._first_divergence_block(div))

        if self.perf:
            lines.append("")
            lines.append("PERFORMANCE DRIFT (timing only, not behavioral):")
            for idx, a, _b, da, db in self.perf:
                lines.append(
                    f"  span #{idx + 1} {a.kind.value}.{a.name}: {da:.0f} ms -> {db:.0f} ms"
                )
        return "\n".join(lines).rstrip() + "\n"

    def _run_line(self, name: str, run: Run, label: str) -> str:
        commit = run.commit[:7] if run.commit else "n/a"
        dirty = " (dirty)" if run.dirty else ""
        return f"{label} ({name})  commit {commit}{dirty}    {run.outcome.upper()}"

    def _aligned_table(self) -> list[str]:
        div_idxs = {d.step_index for d in self.divergences}
        out = []
        for i, step in enumerate(self.steps):
            span = step.a or step.b
            assert span is not None
            mark = _marker(step, i in div_idxs)
            out.append(f"  {i + 1:>2}  {span.kind.value:<5} {span.name[:24]:<24} {mark}")
        return out

    def _first_divergence_block(self, div: Divergence) -> list[str]:
        a, b = div.a, div.b
        span = a or b
        assert span is not None
        out = ["FIRST OBSERVED DIVERGENCE", _RULE, ""]
        out.append(f"span #{div.step_index + 1}")
        out.append(f"{span.kind.value}.{span.name}")
        out.append("")

        if div.deltas:
            out.append("A:")
            for d in div.deltas:
                out.append(f"  {d.path} = {_trim(d.old)}")
            out.append("")
            out.append("B:")
            for d in div.deltas:
                out.append(f"  {d.path} = {_trim(d.new)}")
            out.append("")
        else:
            out.append(div.detail or "(structural)")
            out.append("")

        out.append(f"type:       {div.kind}")
        out.append(f"downstream: {len(self.steps) - (div.step_index + 1)} spans affected")
        out.append(f"outcome:    {self.run_a.outcome.upper()} -> {self.run_b.outcome.upper()}")
        return out

    # --- JSON ---
    def to_dict(self) -> dict:
        return {
            "a": _run_meta(self.name_a, self.run_a),
            "b": _run_meta(self.name_b, self.run_b),
            "aligned": self.aligned_matches,
            "total": self.max_spans,
            "clean": self.is_clean,
            "first_divergence": _div_dict(self.first_divergence) if self.first_divergence else None,
            "divergences": [_div_dict(d) for d in self.divergences],
            "perf_drift": [
                {"span": idx + 1, "name": a.name, "a_ms": da, "b_ms": db}
                for idx, a, b, da, db in self.perf
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


def compare(name_a: str, run_a: Run, name_b: str, run_b: Run) -> DiffReport:
    steps = align(run_a.spans, run_b.spans)
    divergences = classify(steps)
    perf = perf_drift(steps)
    return DiffReport(
        name_a=name_a,
        run_a=run_a,
        name_b=name_b,
        run_b=run_b,
        steps=steps,
        divergences=divergences,
        perf=perf,
    )


def _marker(step: AlignStep, divergent: bool) -> str:
    if step.op == Op.MATCH:
        return "\u2260" if divergent else "="
    if step.op == Op.INSERT:
        return "+"
    return "-"


def _trim(v: Any, limit: int = 60) -> str:
    s = repr(v)
    return s if len(s) <= limit else s[: limit - 1] + "\u2026"


def _run_meta(name: str, run: Run) -> dict:
    return {
        "name": name,
        "commit": run.commit,
        "dirty": run.dirty,
        "outcome": run.outcome,
        "spans": len(run.spans),
    }


def _div_dict(d: Divergence) -> dict:
    span = d.a or d.b
    return {
        "span": d.step_index + 1,
        "kind": span.kind.value if span else None,
        "name": span.name if span else None,
        "type": d.kind,
        "detail": d.detail,
        "deltas": [{"path": dd.path, "old": dd.old, "new": dd.new, "op": dd.op} for dd in d.deltas],
    }

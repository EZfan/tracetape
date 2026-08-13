"""Diagnosis report rendering. Conservative wording: "interventional sensitivity",
never "root cause"."""

from __future__ import annotations

from .runner import DiagnosisResult

_RULE = "\u2500" * 44


def render(result: DiagnosisResult) -> str:
    lines = ["TraceTape Counterfactual Sensitivity", _RULE, ""]
    lines.append(f"failure      {result.failure_name}")
    lines.append(f"reference    {result.reference_name}")
    lines.append(f"candidates   {result.n_candidates}  selected {result.n_selected}")
    if result.artifact_dir:
        lines.append(f"artifact     {result.artifact_dir}")
    lines.append("")
    if result.skipped:
        lines.append("SKIPPED")
        lines.append(_RULE)
        for s in result.skipped:
            lines.append(f"  - {s}")
        lines.append("")
    if result.screening:
        lines.append("SCREENING")
        lines.append(_RULE)
        for i, sr in enumerate(result.screening, 1):
            ck = "\u2713" if sr.treatment_success >= 0.5 else "\u2717"
            cck = "\u2713" if sr.control_success >= 0.5 else "\u2717"
            lines.append(
                f"  {i:>2}. {sr.candidate.tool_name:<14}  "
                f"control {cck}  treatment {ck}  \u0394={sr.delta:+.2f}"
            )
        lines.append("")
    if result.confirmed:
        lines.append("CONFIRMED")
        lines.append(_RULE)
        for i, r in enumerate(result.confirmed, 1):
            ci = f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
            lines.append(f"  #{i}  {r.candidate.tool_name}")
            lines.append(f"      control     {r.control_success * 100:>5.1f}%")
            lines.append(f"      treatment   {r.treatment_success * 100:>5.1f}%")
            lines.append(f"      \u0394 success   {r.delta * 100:+.1f}%")
            lines.append(f"      95% CI      {ci}")
            lines.append("")
        lines.append("SUMMARY")
        lines.append(_RULE)
        best = max(result.confirmed, key=lambda r: r.delta)
        lines.append(
            f"  Highest-sensitivity tested boundary: #{best.candidate.id} {best.candidate.tool_name}"
        )
        lines.append("  Replacing its observation with the matched successful-reference")
        lines.append("  observation materially changed downstream task success under the")
        lines.append("  tested intervention.")
        lines.append("")
        lines.append("  This is NOT claimed to be:")
        lines.append("    - the unique underlying issue")
        lines.append("    - a necessary cause")
        lines.append("    - sufficient outside this intervention")
    return "\n".join(lines) + "\n"


__all__ = ["render"]

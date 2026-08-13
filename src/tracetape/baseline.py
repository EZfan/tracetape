"""Distributional behavioral baselines and regression detection (v0.4.1 hardened).

The baseline is an **immutable statistical snapshot** — all metric values
(including outcome) are frozen at creation time. ``regress()`` never reloads
baseline runs from the store, so overwriting a run name later cannot change the
historical baseline. Contract fingerprints detect semantic mismatches between
the baseline's contracts and the candidate's contracts.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .metric import BehavioralContract, OutcomeMetric, _bootstrap_delta_ci, contract_fingerprint
from .storage import JsonlStore

_RULE = "\u2500" * 48


@dataclass
class ContractReport:
    id: str
    kind: str
    baseline_summary: float
    candidate_summary: float
    delta: float
    ci_low: float
    ci_high: float
    status: str
    fingerprint_match: bool = True
    detail: str = ""


@dataclass
class RegressionReport:
    baseline_name: str
    n_baseline: int
    n_candidate: int
    contracts: list[ContractReport] = field(default_factory=list)
    outcome_delta: float = 0.0
    outcome_ci: tuple[float, float] = (0.0, 0.0)


def _validate_contracts(contracts: list[BehavioralContract]) -> None:
    if not contracts:
        raise ValueError("at least one contract is required")
    ids = [c.id for c in contracts]
    dupes = {x for x in ids if ids.count(x) > 1}
    if dupes:
        raise ValueError(f"duplicate contract IDs: {dupes}")


def create_baseline(
    store: JsonlStore,
    name: str,
    run_names: list[str],
    contracts: list[BehavioralContract],
    *,
    force: bool = False,
) -> Path:
    if not run_names:
        raise ValueError("at least one run is required")
    _validate_contracts(contracts)
    d = Path(store.root) / "baselines" / name
    if d.exists() and not force:
        raise FileExistsError(f"baseline {name!r} already exists (use force=True)")
    d.mkdir(parents=True, exist_ok=True)
    runs = [store.load(n) for n in run_names]
    contracts_data = []
    for c in contracts:
        values = [c.metric.measure(r) for r in runs]
        for v in values:
            if v != v:
                raise ValueError(f"metric {c.id} produced NaN")
        contracts_data.append(
            {
                "id": c.id,
                "kind": getattr(c.metric, "kind", "scalar"),
                "fingerprint": c.fingerprint,
                "values": values,
                "mean": statistics.fmean(values),
                "p95": _pct(values, 95),
            }
        )
    outcome = OutcomeMetric()
    ov = [outcome.measure(r) for r in runs]
    contracts_data.append(
        {
            "id": "__outcome__",
            "kind": "rate",
            "fingerprint": contract_fingerprint("__outcome__", outcome, type("P", (), {})()),
            "values": ov,
            "mean": statistics.fmean(ov),
            "p95": _pct(ov, 95),
        }
    )
    manifest = {
        "name": name,
        "runs": [
            {"name": n, "run_id": r.manifest.get("run_id", n)}
            for n, r in zip(run_names, runs, strict=False)
        ],
        "n": len(runs),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "contracts": contracts_data,
    }
    (d / "metrics.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return d


def regress(
    store: JsonlStore,
    baseline_name: str,
    candidate_names: list[str],
    contracts: list[BehavioralContract],
) -> RegressionReport:
    if not candidate_names:
        raise ValueError("at least one candidate run is required")
    _validate_contracts(contracts)
    bpath = Path(store.root) / "baselines" / baseline_name / "metrics.json"
    if not bpath.exists():
        raise FileNotFoundError(f"No baseline named {baseline_name!r}")
    bdata = json.loads(bpath.read_text(encoding="utf-8"))
    candidate_runs = [store.load(n) for n in candidate_names]
    report = RegressionReport(
        baseline_name=baseline_name,
        n_baseline=bdata["n"],
        n_candidate=len(candidate_runs),
    )
    b_outcome = next((m for m in bdata["contracts"] if m["id"] == "__outcome__"), None)
    for c in contracts:
        b_entry = next((m for m in bdata["contracts"] if m["id"] == c.id), None)
        if b_entry is None:
            continue
        fp_match = b_entry.get("fingerprint") == c.fingerprint
        if not fp_match:
            raise ContractMismatchError(
                f"contract {c.id!r} fingerprint mismatch: baseline spec differs from candidate"
            )
        c_values = [c.metric.measure(r) for r in candidate_runs]
        pr = c.policy.evaluate(b_entry["values"], c_values)
        report.contracts.append(
            ContractReport(
                id=c.id,
                kind=b_entry.get("kind", "scalar"),
                baseline_summary=pr.baseline_summary,
                candidate_summary=pr.candidate_summary,
                delta=pr.delta,
                ci_low=pr.ci_low,
                ci_high=pr.ci_high,
                status=pr.status,
                fingerprint_match=fp_match,
                detail=pr.detail,
            )
        )
    if b_outcome:
        c_outcome = [OutcomeMetric().measure(r) for r in candidate_runs]
        report.outcome_delta = (
            statistics.fmean(c_outcome) - statistics.fmean(b_outcome["values"])
            if c_outcome and b_outcome["values"]
            else 0.0
        )
        report.outcome_ci = _bootstrap_delta_ci(b_outcome["values"], c_outcome)
    return report


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(int(len(s) * p / 100), len(s) - 1)]


def _fmt(kind: str, v: float) -> str:
    if kind == "rate":
        return f"{v * 100:.1f}%"
    if kind == "duration":
        return f"{v / 1000:.2f}s" if v >= 1000 else f"{v:.0f}ms"
    if kind == "count":
        return f"{v:.0f}"
    return f"{v:.2f}"


def _fmt_delta(kind: str, v: float) -> str:
    if kind == "rate":
        return f"{v * 100:+.1f}%"
    if kind == "duration":
        return f"{v:+.0f}ms"
    if kind == "count":
        return f"{v:+.0f}"
    return f"{v:+.2f}"


class ContractMismatchError(ValueError):
    """Raised when a candidate contract's fingerprint doesn't match the baseline's."""


def render_text(r: RegressionReport) -> str:
    lines = ["TraceTape Behavioral Regression", _RULE, ""]
    lines.append(f"baseline     {r.n_baseline} runs")
    lines.append(f"candidate    {r.n_candidate} runs")
    lines.append("")
    delta_hdr = "\u0394"
    lines.append(f"{'CONTRACT':<28} {'BASE':>8} {'NEW':>8} {delta_hdr:>8}  {'95% CI':>16}  STATUS")
    lines.append("\u2500" * 82)
    for c in r.contracts:
        ci = (
            f"[{c.ci_low * 100:+.1f}%, {c.ci_high * 100:+.1f}%]"
            if c.kind == "rate"
            else f"[{c.ci_low:.2f}, {c.ci_high:.2f}]"
        )
        fp = "" if c.fingerprint_match else "  MISMATCH"
        lines.append(
            f"{c.id:<28} {_fmt(c.kind, c.baseline_summary):>8} {_fmt(c.kind, c.candidate_summary):>8} "
            f"{_fmt_delta(c.kind, c.delta):>8}  {ci:>16}  {c.status.upper()}{fp}"
        )
    lines.append("")
    lines.append("OUTCOME")
    lines.append(_RULE)
    lines.append(f"  delta success   {r.outcome_delta * 100:+.1f}%")
    lines.append(
        f"  95% CI          [{r.outcome_ci[0] * 100:+.1f}%, {r.outcome_ci[1] * 100:+.1f}%]"
    )
    lines.append("")
    n_reg = sum(1 for c in r.contracts if c.status == "regression")
    lines.append("REGRESSION" if n_reg else "STABLE")
    return "\n".join(lines) + "\n"


def exit_code(r: RegressionReport, *, fail_on: str = "regression") -> int:
    statuses = {c.status for c in r.contracts}
    if "regression" in statuses:
        return 1
    if fail_on == "uncertain" and "uncertain" in statuses:
        return 1
    return 0


__all__ = [
    "ContractReport",
    "RegressionReport",
    "create_baseline",
    "regress",
    "render_text",
    "exit_code",
]

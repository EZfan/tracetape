"""Distributional behavioral baselines and regression detection (v0.4).

``tt baseline create NAME runs...`` aggregates metrics over a set of known-good
runs to form a baseline distribution. ``tt regress BASELINE candidate...`` compares
a candidate distribution against the baseline using the contracts, producing
per-contract status (stable / regression / improvement / uncertain) plus a
bootstrap CI for the outcome delta.
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .metric import BehavioralContract, OutcomeMetric
from .storage import JsonlStore, Run

_RULE = "\u2500" * 48


@dataclass
class ContractReport:
    name: str
    baseline_summary: float
    candidate_summary: float
    delta: float
    status: str
    detail: str = ""


@dataclass
class RegressionReport:
    baseline_name: str
    n_baseline: int
    n_candidate: int
    contracts: list[ContractReport] = field(default_factory=list)
    outcome_delta: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0


def measure_runs(metric, runs: list[Run]) -> list[float]:
    return [metric.measure(r) for r in runs]


def create_baseline(
    store: JsonlStore, name: str, run_names: list[str], contracts: list[BehavioralContract]
) -> Path:
    """Aggregate metrics over the given runs; persist under baselines/<name>/."""
    runs = [store.load(n) for n in run_names]
    d = Path(store.root) / "baselines" / name
    d.mkdir(parents=True, exist_ok=True)

    metrics_data = []
    for c in contracts:
        values = measure_runs(c.metric, runs)
        entry = {
            "name": c.name,
            "values": values,
            "mean": statistics.fmean(values) if values else 0.0,
            "p95": _pct(values, 95),
        }
        if hasattr(c.metric, "invariant"):
            entry["type"] = "invariant"
        elif hasattr(c.metric, "span_name"):
            entry["type"] = "count"
        else:
            entry["type"] = "scalar"
        metrics_data.append(entry)

    manifest = {"name": name, "runs": run_names, "n": len(runs), "contracts": metrics_data}
    (d / "metrics.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return d


def regress(
    store: JsonlStore,
    baseline_name: str,
    candidate_names: list[str],
    contracts: list[BehavioralContract],
) -> RegressionReport:
    """Compare candidate distribution against baseline."""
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

    # per-contract
    for c in contracts:
        b_entry = next((m for m in bdata["contracts"] if m["name"] == c.name), None)
        if b_entry is None:
            continue
        c_values = measure_runs(c.metric, candidate_runs)
        pr = c.policy.evaluate(b_entry["values"], c_values)
        report.contracts.append(
            ContractReport(
                name=c.name,
                baseline_summary=pr.baseline_summary,
                candidate_summary=pr.candidate_summary,
                delta=pr.delta,
                status=pr.status,
                detail=pr.detail,
            )
        )

    # outcome delta + bootstrap CI
    outcome = OutcomeMetric()
    b_out = [outcome.measure(store.load(n)) for n in bdata["runs"]]
    c_out = [outcome.measure(r) for r in candidate_runs]
    report.outcome_delta = (
        statistics.fmean(c_out) - statistics.fmean(b_out) if c_out and b_out else 0.0
    )
    report.ci_low, report.ci_high = _bootstrap_ci(b_out, c_out)
    return report


def _bootstrap_ci(b: list[float], c: list[float], *, iterations: int = 2000) -> tuple[float, float]:
    if not b or not c:
        return (0.0, 0.0)
    rng = random.Random(2026)
    deltas = []
    for _ in range(iterations):
        db = statistics.fmean(rng.choice(b) for _ in b)
        dc = statistics.fmean(rng.choice(c) for _ in c)
        deltas.append(dc - db)
    deltas.sort()
    return (deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas))])


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(int(len(s) * p / 100), len(s) - 1)]


def render_text(r: RegressionReport) -> str:
    lines = ["TraceTape Behavioral Regression", _RULE, ""]
    lines.append(f"baseline     {r.n_baseline} runs")
    lines.append(f"candidate    {r.n_candidate} runs")
    lines.append("")
    lines.append(f"{'CONTRACT':<30} {'BASE':>8} {'NEW':>8} {'Δ':>8}  STATUS")
    lines.append("\u2500" * 72)
    for c in r.contracts:
        lines.append(
            f"{c.name:<30} {c.baseline_summary * 100:>7.1f}% {c.candidate_summary * 100:>7.1f}% "
            f"{c.delta * 100:>+7.1f}%  {c.status.upper()}"
        )
    lines.append("")
    lines.append("OUTCOME")
    lines.append(_RULE)
    lines.append(f"  delta success   {r.outcome_delta * 100:+.1f}%")
    lines.append(f"  95% CI          [{r.ci_low * 100:+.1f}%, {r.ci_high * 100:+.1f}%]")
    lines.append("")
    n_reg = sum(1 for c in r.contracts if c.status == "regression")
    lines.append("REGRESSION" if n_reg else "STABLE")
    return "\n".join(lines) + "\n"


__all__ = [
    "ContractReport",
    "RegressionReport",
    "create_baseline",
    "regress",
    "render_text",
]

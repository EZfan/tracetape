"""Behavior metrics and behavioral contracts (v0.4.1 hardened).

A :class:`BehaviorMetric` reduces a single run to a scalar. Each metric declares
its ``kind`` (rate/count/duration/scalar) so rendering and statistics are correct.
A :class:`BehavioralContract` pairs a metric with a :class:`RegressionPolicy` and
carries a ``fingerprint`` (SHA256 of its full spec) so baseline↔candidate semantic
mismatches are detected, not silently compared.

Key v0.4.1 fixes (per code review):
- ``MinRate`` regression = threshold violated **OR** relative drop exceeded (not AND).
- ``CallableMetric`` raises on error (no silent 0).
- Per-contract bootstrap CI.
- Contract fingerprint for integrity.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from .invariant import Invariant
from .storage import Run

MetricKind = Literal["rate", "count", "duration", "scalar"]


class BehaviorMetric(Protocol):
    name: str
    kind: MetricKind

    def measure(self, run: Run) -> float: ...


# ---------------------------------------------------------- metric built-ins
@dataclass(frozen=True)
class InvariantMetric:
    invariant: Invariant

    @property
    def name(self) -> str:
        return self.invariant.name

    @property
    def kind(self) -> MetricKind:
        return "rate"

    def measure(self, run: Run) -> float:
        return 1.0 if self.invariant.check(run).passed else 0.0


@dataclass(frozen=True)
class CountMetric:
    span_name: str
    metric_name: str = ""

    @property
    def name(self) -> str:
        return self.metric_name or f"{self.span_name}_count"

    @property
    def kind(self) -> MetricKind:
        return "count"

    def measure(self, run: Run) -> float:
        return float(sum(1 for s in run.spans if s.name == self.span_name))


@dataclass(frozen=True)
class OutcomeMetric:
    name: str = "outcome"

    @property
    def kind(self) -> MetricKind:
        return "rate"

    def measure(self, run: Run) -> float:
        return 1.0 if run.outcome == "pass" else 0.0


@dataclass(frozen=True)
class LatencyMetric:
    name: str = "latency_ms"

    @property
    def kind(self) -> MetricKind:
        return "duration"

    def measure(self, run: Run) -> float:
        return float(run.duration_ms or 0.0)


@dataclass(frozen=True)
class CallableMetric:
    """Arbitrary scalar measure. **Raises on error** — no silent 0."""

    metric_name: str
    fn: Callable[[Run], float]
    metric_kind: MetricKind = "scalar"

    @property
    def name(self) -> str:
        return self.metric_name

    @property
    def kind(self) -> MetricKind:
        return self.metric_kind

    def measure(self, run: Run) -> float:
        v = float(self.fn(run))
        if v != v or v in (float("inf"), float("-inf")):  # NaN / inf guard
            raise ValueError(f"metric {self.metric_name} returned {v}")
        return v


# --------------------------------------------------------------- policies
class RegressionPolicy(Protocol):
    def evaluate(self, b: list[float], c: list[float]) -> PolicyResult: ...


@dataclass(frozen=True)
class PolicyResult:
    status: str  # "stable" | "regression" | "improvement" | "uncertain"
    baseline_summary: float
    candidate_summary: float
    delta: float
    ci_low: float = 0.0
    ci_high: float = 0.0
    detail: str = ""


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


@dataclass
class MinRate:
    """Regression = candidate below *threshold* **OR** drop from baseline exceeds
    *max_drop*. Either condition triggers — the agent must stay above the absolute
    floor AND not degrade beyond the relative tolerance."""

    threshold: float = 0.95
    max_drop: float = 0.05

    def evaluate(self, b: list[float], c: list[float]) -> PolicyResult:
        bm = _mean(b)
        cm = _mean(c)
        delta = cm - bm
        ci_low, ci_high = _bootstrap_delta_ci(b, c)
        if cm < self.threshold or delta < -self.max_drop:
            status = "regression"
        elif delta > self.max_drop:
            status = "improvement"
        elif abs(delta) <= self.max_drop:
            status = "stable"
        else:
            status = "uncertain"
        return PolicyResult(status, bm, cm, delta, ci_low, ci_high)


@dataclass
class MaxValue:
    """A scalar/count/duration must not exceed baseline p95 + *tolerance*."""

    tolerance: float = 0.0

    def evaluate(self, b: list[float], c: list[float]) -> PolicyResult:
        b95 = _pct(b, 95)
        c95 = _pct(c, 95)
        delta = c95 - b95
        limit = b95 + self.tolerance
        ci_low, ci_high = _bootstrap_quantile_delta_ci(b, c, q=0.95)
        if c95 > limit and delta > 0:
            status = "regression"
        elif delta < -self.tolerance:
            status = "improvement"
        else:
            status = "stable"
        return PolicyResult(status, b95, c95, delta, ci_low, ci_high, f"p95 limit={limit:.1f}")


# ----------------------------------------------------------- bootstrap CI
def _bootstrap_delta_ci(
    b: list[float], c: list[float], *, iterations: int = 2000
) -> tuple[float, float]:
    import random

    if not b or not c:
        return (0.0, 0.0)
    rng = random.Random(2026)
    deltas = []
    for _ in range(iterations):
        db = _mean([rng.choice(b) for _ in b])
        dc = _mean([rng.choice(c) for _ in c])
        deltas.append(dc - db)
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas))]
    return (lo, hi)


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(int(len(s) * p / 100), len(s) - 1)]


# ----------------------------------------------------------- contract
def contract_fingerprint(contract_id: str, metric: BehaviorMetric, policy: RegressionPolicy) -> str:
    """SHA256 of the full contract spec (metric internals + policy params)."""
    spec = {
        "id": contract_id,
        "metric": _metric_spec(metric),
        "policy": _policy_spec(policy),
    }
    payload = json.dumps(spec, sort_keys=True, default=str)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class BehavioralContract:
    id: str
    metric: BehaviorMetric
    policy: RegressionPolicy

    @property
    def name(self) -> str:
        return self.id

    @property
    def fingerprint(self) -> str:
        return contract_fingerprint(self.id, self.metric, self.policy)


__all__ = [
    "BehaviorMetric",
    "MetricKind",
    "InvariantMetric",
    "CountMetric",
    "OutcomeMetric",
    "LatencyMetric",
    "CallableMetric",
    "RegressionPolicy",
    "PolicyResult",
    "MinRate",
    "MaxValue",
    "BehavioralContract",
    "contract_fingerprint",
]


# ------------------------------------------------------------------ to_spec (v0.4.2)
def _metric_spec(metric: BehaviorMetric) -> dict:
    """Full semantic spec of a metric for fingerprinting."""
    spec = {
        "type": type(metric).__name__,
        "name": metric.name,
        "kind": getattr(metric, "kind", "scalar"),
    }
    inv = getattr(metric, "invariant", None)
    if inv is not None and hasattr(inv, "to_spec"):
        spec["invariant"] = inv.to_spec()
    sn = getattr(metric, "span_name", None)
    if sn is not None:
        spec["span_name"] = sn
    return spec


def _policy_spec(policy: RegressionPolicy) -> dict:
    spec = {"type": type(policy).__name__}
    if hasattr(policy, "__dict__"):
        for k, v in vars(policy).items():
            if not k.startswith("_"):
                spec[k] = v
    return spec


def _bootstrap_quantile_delta_ci(
    b: list[float], c: list[float], *, q: float = 0.95, iterations: int = 2000
) -> tuple[float, float]:
    """Bootstrap CI for Δ_p95 = P95(C) - P95(B)."""
    import random

    if not b or not c:
        return (0.0, 0.0)
    rng = random.Random(2026)
    deltas = []
    for _ in range(iterations):
        db = [rng.choice(b) for _ in b]
        dc = [rng.choice(c) for _ in c]
        deltas.append(_pct(dc, q * 100) - _pct(db, q * 100))
    deltas.sort()
    return (deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas))])

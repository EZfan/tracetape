"""Behavior metrics and behavioral contracts (v0.4).

A :class:`BehaviorMetric` reduces a single run to a scalar (success rate, call
count, latency, invariant compliance, ...). A :class:`BehavioralContract` pairs a
metric with a :class:`RegressionPolicy` so you can compare a **distribution of
runs** (baseline vs candidate) and distinguish stochastic noise from real
regression — not by statistical significance worship, but by engineering
thresholds + uncertainty estimates.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .invariant import Invariant
from .storage import Run


# ------------------------------------------------------------------ metrics
class BehaviorMetric(Protocol):
    name: str

    def measure(self, run: Run) -> float: ...


@dataclass(frozen=True)
class InvariantMetric:
    """Fraction of runs where an invariant passes (boolean → 0/1)."""

    invariant: Invariant

    @property
    def name(self) -> str:
        return self.invariant.name

    def measure(self, run: Run) -> float:
        return 1.0 if self.invariant.check(run).passed else 0.0


@dataclass(frozen=True)
class CountMetric:
    """How many times a span name appears in a run."""

    span_name: str
    metric_name: str = ""

    @property
    def name(self) -> str:
        return self.metric_name or f"{self.span_name}_count"

    def measure(self, run: Run) -> float:
        return float(sum(1 for s in run.spans if s.name == self.span_name))


@dataclass(frozen=True)
class OutcomeMetric:
    """1.0 if the run passed, 0.0 if it failed."""

    name: str = "outcome"

    def measure(self, run: Run) -> float:
        return 1.0 if run.outcome == "pass" else 0.0


@dataclass(frozen=True)
class LatencyMetric:
    """Total run duration in milliseconds."""

    name: str = "latency_ms"

    def measure(self, run: Run) -> float:
        return float(run.duration_ms or 0.0)


@dataclass(frozen=True)
class CallableMetric:
    """Arbitrary scalar measure over a run."""

    metric_name: str
    fn: Callable[[Run], float]

    @property
    def name(self) -> str:
        return self.metric_name

    def measure(self, run: Run) -> float:
        try:
            return float(self.fn(run))
        except Exception:  # noqa: BLE001
            return 0.0


# --------------------------------------------------------------- policies
class RegressionPolicy(Protocol):
    def evaluate(
        self, baseline_values: list[float], candidate_values: list[float]
    ) -> PolicyResult: ...


@dataclass(frozen=True)
class PolicyResult:
    status: str  # "stable" | "regression" | "improvement" | "uncertain"
    baseline_summary: float
    candidate_summary: float
    delta: float
    detail: str = ""


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


@dataclass
class MinRate:
    """At least *threshold* of runs must comply; candidate must not drop more
    than *max_drop* from baseline."""

    threshold: float = 0.95
    max_drop: float = 0.05

    def evaluate(self, baseline_values: list[float], candidate_values: list[float]) -> PolicyResult:
        b = _mean(baseline_values)
        c = _mean(candidate_values)
        delta = c - b
        if c < self.threshold and delta < -self.max_drop:
            status = "regression"
        elif delta > self.max_drop:
            status = "improvement"
        elif abs(delta) <= self.max_drop:
            status = "stable"
        else:
            status = "uncertain"
        return PolicyResult(status, b, c, delta)


@dataclass
class MaxValue:
    """A scalar metric (e.g. latency, call count) must not exceed
    baseline p95 + *tolerance*."""

    tolerance: float = 0.0

    def evaluate(self, baseline_values: list[float], candidate_values: list[float]) -> PolicyResult:
        b_p95 = _percentile(baseline_values, 95)
        c_p95 = _percentile(candidate_values, 95)
        delta = c_p95 - b_p95
        limit = b_p95 + self.tolerance
        if c_p95 > limit and delta > 0:
            status = "regression"
        elif delta < -self.tolerance:
            status = "improvement"
        else:
            status = "stable"
        return PolicyResult(status, b_p95, c_p95, delta, f"p95 limit={limit:.1f}")


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = int(len(s) * p / 100)
    k = min(k, len(s) - 1)
    return s[k]


# ----------------------------------------------------------- contract
@dataclass
class BehavioralContract:
    metric: BehaviorMetric
    policy: RegressionPolicy

    @property
    def name(self) -> str:
        return self.metric.name


__all__ = [
    "BehaviorMetric",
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
]

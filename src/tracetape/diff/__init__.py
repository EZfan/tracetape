"""Structural trace diff: alignment + divergence classification + reporting."""

from .align import AlignStep, Op, align
from .classify import (
    CONTROL_FLOW,
    DECISION_DIVERGENCE,
    ERROR_DIVERGENCE,
    INPUT_DIVERGENCE,
    OBSERVATION_DIVERGENCE,
    Divergence,
    classify,
    perf_drift,
)
from .report import DiffReport, compare

__all__ = [
    "align",
    "AlignStep",
    "Op",
    "classify",
    "Divergence",
    "perf_drift",
    "DiffReport",
    "compare",
    "CONTROL_FLOW",
    "INPUT_DIVERGENCE",
    "OBSERVATION_DIVERGENCE",
    "DECISION_DIVERGENCE",
    "ERROR_DIVERGENCE",
]

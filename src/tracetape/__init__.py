"""TraceTape: record agent traces once, replay them offline, diff behavior.

Public surface:
    from tracetape import VCR, Span, Kind, Mode, ReplayMismatch
"""

from ._version import __version__
from .fork import HybridRuntime, InterventionResult, ModelSwap, ObservationReplace
from .invariant import (
    ForbiddenInvariant,
    InvariantResult,
    KeyPrecedenceInvariant,
    MaxCallsInvariant,
    MaxConsecutiveInvariant,
    PrecedenceInvariant,
    PredicateInvariant,
    check_all,
)
from .metric import (
    BehavioralContract,
    CallableMetric,
    CountMetric,
    InvariantMetric,
    LatencyMetric,
    MaxValue,
    MinRate,
    OutcomeMetric,
)
from .replay import ReplayMismatch
from .schema import SCHEMA_VERSION, Kind, Mode, Outcome, RunStatus, Span
from .session import VCR
from .storage import Run
from .verifier import (
    CommandVerifier,
    OutcomeVerifier,
    PredicateVerifier,
    VerificationContext,
    VerificationResult,
)

__all__ = [
    "VCR",
    "Run",
    "Span",
    "Kind",
    "Mode",
    "Outcome",
    "RunStatus",
    "ReplayMismatch",
    "SCHEMA_VERSION",
    "HybridRuntime",
    "InterventionResult",
    "ModelSwap",
    "ObservationReplace",
    "CommandVerifier",
    "OutcomeVerifier",
    "PredicateVerifier",
    "VerificationContext",
    "VerificationResult",
    "PrecedenceInvariant",
    "ForbiddenInvariant",
    "MaxCallsInvariant",
    "MaxConsecutiveInvariant",
    "KeyPrecedenceInvariant",
    "PredicateInvariant",
    "InvariantResult",
    "check_all",
    "BehavioralContract",
    "CountMetric",
    "InvariantMetric",
    "LatencyMetric",
    "MinRate",
    "MaxValue",
    "OutcomeMetric",
    "CallableMetric",
    "__version__",
]

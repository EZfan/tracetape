"""TraceTape: record agent traces once, replay them offline, diff behavior.

Public surface:
    from tracetape import VCR, Span, Kind, Mode, ReplayMismatch
"""

from .replay import ReplayMismatch
from .schema import SCHEMA_VERSION, Kind, Mode, Outcome, RunStatus, Span
from .session import VCR
from .storage import Run

__version__ = "0.1.0"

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
    "__version__",
]

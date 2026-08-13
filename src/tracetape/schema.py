"""Core data model: Span, Event records, and enums.

Everything recorded by TraceTape is a *Span*. A span is one observed
nondeterministic boundary (an LLM call or a tool call). Spans are written to
disk as an append-only event log (``span.start`` / ``span.end``) so a crash
always leaves the already-started spans on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

#: On-disk format version. Bump when the event/manifest schema changes.
SCHEMA_VERSION = "0.1"


class Kind(str, Enum):
    """What kind of nondeterministic boundary a span represents."""

    RUN = "run"
    LLM = "llm"
    TOOL = "tool"


class Mode(str, Enum):
    """Recording mode.

    * ``RECORD``: always call the live boundary, record every span.
    * ``REPLAY``: strict offline replay -- never call live; any divergence is
      an error. Ideal for keyless CI.
    * ``AUTO``: record if no cassette exists for the run, otherwise replay.
      (Equivalent to vcrpy's ``once``.)
    * ``FORK`` (v0.2): replay a source run's prefix, apply an intervention at a
      fork point, then continue live into a new run. See ``HybridRuntime``.
    """

    RECORD = "record"
    REPLAY = "replay"
    AUTO = "auto"
    FORK = "fork"


class RunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Outcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass
class Span:
    """A single observed boundary (LLM or tool call).

    Reconstructed from ``span.start`` + ``span.end`` events on load. ``input``
    and ``output`` are the *redacted, canonical* payloads (secrets stripped).
    """

    id: str
    kind: Kind
    name: str
    parent_id: str | None = None
    input: Any = None
    output: Any = None
    error: dict | None = None
    match_key: str | None = None
    started_at_ns: int = 0
    ended_at_ns: int | None = None
    duration_ms: float | None = None
    seq_start: int = 0
    seq_end: int | None = None
    state_after: str | None = None  # v0.2.1: workspace state ref after this span

    @property
    def is_complete(self) -> bool:
        return self.seq_end is not None

    def token(self) -> tuple[str, str]:
        """The structural token used for trace alignment: ``(kind, name)``."""
        return (self.kind.value, self.name)


@dataclass
class Event:
    """A single line in ``events.jsonl`` (typed view of the raw dict)."""

    seq: int
    event: str
    payload: dict = field(default_factory=dict)

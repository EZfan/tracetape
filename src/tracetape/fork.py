"""v0.2 forkable replay: HybridRuntime + interventions.

A fork re-runs the *same agent program* that produced a source run, with a
:class:`HybridRuntime` that strictly replays the source prefix, applies an
intervention at the fork point, then continues live into a new self-contained
run. See ``docs/v0.2-fork-spec.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .canonical import match_key
from .replay import ReplayEngine, ReplayMismatch, reconstruct_error
from .schema import Kind, Mode, Span
from .session import Decision, Runtime
from .storage import Run


def boundary_state(run: Run, at: int) -> str | None:
    """Workspace state ref at the fork boundary (after the last prefix span).

    Returns None if the source run was not recorded with workspace capture.
    """
    ordered = [s for s in run.spans if s.kind in (Kind.LLM, Kind.TOOL)]
    fork_index = at - 1
    if 0 < fork_index <= len(ordered) and ordered[fork_index - 1].state_after:
        return ordered[fork_index - 1].state_after
    return run.manifest.get("state_initial")


# ---------------------------------------------------------------- interventions
@dataclass
class InterventionResult:
    request: Any | None = None  # call LIVE with this modified request
    output: Any | None = None  # return this without calling live
    skip_live: bool = False


class Intervention(Protocol):
    def applies_to(self, span: Span | None, request: Any) -> bool: ...

    def apply(self, span: Span | None, request: Any) -> InterventionResult: ...


@dataclass
class ObservationReplace:
    """Replace a tool's observed output at the fork point (no live call).

    The research-relevant intervention: does correcting one observation let the
    agent recover? Needs no live LLM.
    """

    output: Any
    name: str | None = None

    def applies_to(self, span: Span | None, request: Any) -> bool:
        return (
            span is not None
            and span.kind == Kind.TOOL
            and (self.name is None or span.name == self.name)
        )

    def apply(self, span: Span | None, request: Any) -> InterventionResult:
        return InterventionResult(output=self.output, skip_live=True)


@dataclass
class ModelSwap:
    """Swap the model on the fork-point LLM call (call live with the new model)."""

    model: str

    def applies_to(self, span: Span | None, request: Any) -> bool:
        return span is not None and span.kind == Kind.LLM and isinstance(request, dict)

    def apply(self, span: Span | None, request: Any) -> InterventionResult:
        return InterventionResult(request={**request, "model": self.model})


def build_intervention(cfg: dict) -> tuple[Intervention | None, dict | None]:
    """Build the intervention from the fork config + a manifest description."""
    if cfg.get("intervention_obj") is not None:
        obj = cfg["intervention_obj"]
        return obj, {"type": getattr(obj, "_type", "custom")}
    if cfg.get("replace_output"):
        path = Path(cfg["replace_output"])
        try:
            output = json.loads(path.read_text(encoding="utf-8"))
        except OSError as e:
            raise SystemExit(f"tt fork: cannot read --replace-output {path}: {e}") from e
        except ValueError as e:
            raise SystemExit(f"tt fork: --replace-output is not valid JSON: {e}") from e
        return ObservationReplace(output=output), {
            "type": "observation_replace",
            "detail": {"file": str(path)},
        }
    if cfg.get("model"):
        return ModelSwap(model=cfg["model"]), {
            "type": "model_swap",
            "detail": {"model": cfg["model"]},
        }
    return None, None


# ---------------------------------------------------------------- hybrid runtime
class HybridRuntime(Runtime):
    """Replay prefix -> intervene -> live suffix.

    Prefix spans are copied into the child trace *on match* (not upfront), with
    fresh local span ids and remapped parent ids, so the child trace equals the
    actually-executed trace and span ids never collide.
    """

    def __init__(
        self,
        vcr,
        ordered_spans: list[Span],
        fork_index: int,
        intervention: Intervention | None = None,
    ):
        super().__init__(vcr, Mode.FORK)
        self.ordered = list(ordered_spans)
        self.F = fork_index
        self.intervention = intervention
        self.prefix = ReplayEngine(self.ordered[: self.F])
        self.forked = False
        self.is_fork = True
        self._id_map: dict[str, str] = {}  # source span id -> child-local span id

    @property
    def prefix_count(self) -> int:
        return self.F

    def decision(self, kind: Kind, name: str, input_obj: Any) -> Decision:
        if not self.forked:
            if not self.prefix.all_matched:
                # PREFIX: strict replay (raises ReplayMismatch on divergence);
                # copy the matched span into the child trace as we go.
                red = self.vcr.redactor.redact(input_obj)
                mk = match_key(kind.value, name, red)
                expected = self.prefix.expect(kind, name, mk, red)
                self.record_replayed_span(expected, self._id_map)
                self.vcr.reporter.replayed(kind, name)
                if expected.error:
                    raise reconstruct_error(expected.error)
                return Decision("replay", output=expected.output)
            # FORK POINT
            self.forked = True
            src = self.ordered[self.F] if self.F < len(self.ordered) else None
            if src is not None and (src.kind != kind or src.name != name):
                raise ReplayMismatch(
                    f"fork-point mismatch: expected {src.kind.value}/{src.name} "
                    f"but got {kind.value}/{name}",
                    reason="fork_point_mismatch",
                    expected_span=src,
                    kind=kind.value,
                    name=name,
                )
            if self.intervention is not None and self.intervention.applies_to(src, input_obj):
                res = self.intervention.apply(src, input_obj)
                self.vcr.reporter.fork(kind, name)
                if res.skip_live:
                    return Decision("record_given", output=res.output)
                return Decision("live_modified", request=res.request)
            self.vcr.reporter.live(kind, name)
            return Decision("live")
        # SUFFIX: fully live
        self.vcr.reporter.live(kind, name)
        return Decision("live")

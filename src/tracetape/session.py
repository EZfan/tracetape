"""The :class:`VCR` entry point + the per-run :class:`Runtime`.

Usage::

    from tracetape import VCR
    vcr = VCR("demo")                 # mode comes from TRACETAPE_MODE (default AUTO)

    @vcr.tool
    def search(query: str) -> str: ...

    with vcr.run():
        result = my_agent(search)

Mode resolution:
    * ``Mode.AUTO`` (default): record if no cassette exists, else replay.
    * ``Mode.RECORD``: always call live and record.
    * ``Mode.REPLAY``: strict offline replay; divergences raise ReplayMismatch.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _ctx
from .canonical import match_key
from .redact import Redactor
from .replay import ReplayEngine, ReplayMismatch, reconstruct_error
from .schema import Kind, Mode, Outcome, RunStatus, Span
from .storage import JsonlStore, RunWriter


def _env(key: str) -> str | None:
    v = os.environ.get(key)
    return v if v else None


def _proxy_child() -> bool:
    return bool(_env("TRACETAPE_PROXY_URL"))


def _replay_spans(spans: list[Span]) -> list[Span]:
    if _proxy_child():
        return [s for s in spans if s.kind == Kind.TOOL]
    return spans


@dataclass
class Decision:
    """Per-call routing decision returned by :meth:`Runtime.decision`.

    * ``replay``       -- return ``output`` (already recorded; no live call)
    * ``record_given`` -- record a span with ``output`` but skip the live call
    * ``live``         -- call the real boundary and record it
    * ``live_modified``-- call the real boundary with ``request`` and record it
    """

    mode: str
    output: Any = None
    request: Any = None


def _resolve_effective(mode: Mode, store: JsonlStore, name: str) -> Mode:
    if mode == Mode.AUTO:
        return Mode.RECORD if not store.exists(name) else Mode.REPLAY
    return mode


def _serialize_error(e: Exception) -> dict:
    t = type(e)
    return {"type": f"{t.__module__}.{t.__qualname__}", "message": str(e)}


class Reporter:
    """One line per span to stderr (the CLI surfaces subprocess stderr as-is)."""

    def __init__(self, *, enabled: bool = True, stream=None):
        self.enabled = enabled
        self.stream = stream if stream is not None else sys.stderr

    def _emit(self, sym: str, kind: Kind, name: str, tag: str) -> None:
        if not self.enabled:
            return
        print(f"{sym} {kind.value:<4} {name[:28]:<28} {tag}", file=self.stream)

    def live(self, kind: Kind, name: str) -> None:
        self._emit("\u25cf", kind, name, "LIVE")

    def replayed(self, kind: Kind, name: str) -> None:
        self._emit("\u21bb", kind, name, "REPLAY")

    def fork(self, kind: Kind, name: str) -> None:
        self._emit("\u21c4", kind, name, "FORK")


class Runtime:
    """Active state for one ``with vcr.run()`` block."""

    def __init__(self, vcr: VCR, effective: Mode):
        self.vcr = vcr
        self.effective = effective
        self.seq = 0  # event sequence (monotonic, for log ordering)
        self._span_counter = 0  # independent span-id space (decoupled from seq)
        self.span_count = 0
        self.stack: list[str] = []
        self.writer: RunWriter | None = None
        self.replay: ReplayEngine | None = None
        self.started_ns = time.time_ns()
        self._token = None
        self._adapters: set[str] = set()
        self.is_fork = False
        self.workspace_backend = None  # set when recording with workspace state capture

    def _sync_from_log(self) -> None:
        if not _env("TRACETAPE_PROXY_URL") or self.writer is None:
            return
        from .storage import events_highwater

        max_seq, max_s, _ = events_highwater(self.writer.events_path)
        self.seq = max(self.seq, max_seq)
        self._span_counter = max(self._span_counter, max_s)

    def next_seq(self) -> int:
        self._sync_from_log()
        self.seq += 1
        return self.seq

    def new_span_id(self) -> str:
        # span_id is independent of event seq so copied (fork prefix) and live
        # spans can never collide, and ids stay unique within a run.
        self._sync_from_log()
        self._span_counter += 1
        return f"s{self._span_counter}"

    @property
    def parent_id(self) -> str | None:
        return self.stack[-1] if self.stack else None

    def _note_adapter(self, name: str) -> None:
        if name not in self._adapters:
            self._adapters.add(name)
            if self.writer is not None:
                self.writer.add_adapter(name)

    def _emit_start(self, span_id, parent_id, kind, name, red_input, mk) -> None:
        assert self.writer is not None
        self.writer.emit(
            {
                "schema_version": "0.1",
                "seq": self.next_seq(),
                "event": "span.start",
                "span_id": span_id,
                "parent_span_id": parent_id,
                "kind": kind.value,
                "name": name,
                "timestamp_ns": time.time_ns(),
                "input": red_input,
                "match_key": mk,
            }
        )

    def _emit_end(self, span_id, red_output, error, duration_ms, state=None) -> None:
        assert self.writer is not None
        self.writer.emit(
            {
                "schema_version": "0.1",
                "seq": self.next_seq(),
                "event": "span.end",
                "span_id": span_id,
                "timestamp_ns": time.time_ns(),
                "output": red_output,
                "duration_ms": round(duration_ms, 3),
                "error": error,
                "state": state,
            }
        )

    # --- low-level span lifecycle (shared by tools + LLM adapter) ---
    def begin_span(self, kind: Kind, name: str, input_obj: Any) -> str:
        """Emit span.start, push onto the parent stack. Returns span id.

        Does not log -- ``decision()`` owns the per-call reporter line so the
        tag (REPLAY/FORK/LIVE) is correct for every mode.
        """
        red_input = self.vcr.redactor.redact(input_obj)
        mk = match_key(kind.value, name, red_input)
        span_id = self.new_span_id()
        self._emit_start(span_id, self.parent_id, kind, name, red_input, mk)
        self.stack.append(span_id)
        self.span_count += 1
        return span_id

    def record_replayed_span(self, span: Span, id_map: dict[str, str]) -> str:
        """Re-emit a previously-recorded span into this run (fork prefix, copy-on-match).

        Assigns a fresh local span id, remaps ``parent_id`` via ``id_map`` so the
        child trace's parent links stay valid, and records source->local in
        ``id_map``. Only called after a prefix span has actually matched, so the
        child trace equals the actually-executed trace.
        """
        assert self.writer is not None
        local_id = self.new_span_id()
        parent = span.parent_id
        remapped_parent = id_map.get(parent) if parent else None
        self._emit_start(
            local_id, remapped_parent, span.kind, span.name, span.input, span.match_key
        )
        self._emit_end(local_id, span.output, span.error, span.duration_ms or 0.0, span.state_after)
        id_map[span.id] = local_id
        return local_id

    def end_span(
        self,
        span_id: str,
        *,
        output: Any = None,
        error: dict | None = None,
        duration_ms: float = 0.0,
        state: str | None = None,
    ) -> None:
        red_out = self.vcr.redactor.redact(output) if output is not None else None
        self._emit_end(span_id, red_out, error, duration_ms, state)
        self.stack.pop()

    def _capture_state(self) -> str | None:
        if self.workspace_backend is None:
            return None
        try:
            return self.workspace_backend.capture()
        except Exception:
            return None

    # --- RECORD path (sync) ---
    def record_call(self, kind: Kind, name: str, input_obj: Any, live_fn: Callable[[], Any]) -> Any:
        span_id = self.begin_span(kind, name, input_obj)
        t0 = time.perf_counter()
        try:
            output = live_fn()
        except Exception as e:
            self.end_span(
                span_id, error=_serialize_error(e), duration_ms=(time.perf_counter() - t0) * 1000
            )
            raise
        self.end_span(
            span_id,
            output=output,
            duration_ms=(time.perf_counter() - t0) * 1000,
            state=self._capture_state(),
        )
        return output

    # --- RECORD path (async) ---
    async def record_call_async(
        self, kind: Kind, name: str, input_obj: Any, live_async_fn: Callable[[], Any]
    ) -> Any:
        span_id = self.begin_span(kind, name, input_obj)
        t0 = time.perf_counter()
        try:
            output = await live_async_fn()
        except Exception as e:
            self.end_span(
                span_id, error=_serialize_error(e), duration_ms=(time.perf_counter() - t0) * 1000
            )
            raise
        self.end_span(
            span_id,
            output=output,
            duration_ms=(time.perf_counter() - t0) * 1000,
            state=self._capture_state(),
        )
        return output

    # --- REPLAY path ---
    def replay_call(self, kind: Kind, name: str, input_obj: Any) -> Any:
        assert self.replay is not None
        red_input = self.vcr.redactor.redact(input_obj)
        actual_mk = match_key(kind.value, name, red_input)
        expected = self.replay.expect(kind, name, actual_mk, red_input)
        self.vcr.reporter.replayed(kind, name)
        if expected.error:
            raise reconstruct_error(expected.error)
        return expected.output

    # --- unified per-call routing (used by every adapter) ---
    def decision(self, kind: Kind, name: str, input_obj: Any) -> Decision:
        """Return what an adapter should do for this call. Fork overrides this.

        Owns the per-call reporter line so each mode logs exactly once with the
        right tag.
        """
        if self.effective == Mode.REPLAY:
            return Decision("replay", output=self.replay_call(kind, name, input_obj))
        self.vcr.reporter.live(kind, name)
        return Decision("live")


class _RunContext:
    def __init__(self, vcr: VCR):
        self.vcr = vcr
        self.runtime: Runtime | None = None

    def __enter__(self) -> Runtime:
        vcr = self.vcr
        if vcr.mode == Mode.FORK:
            return self._enter_fork()
        effective = _resolve_effective(vcr.mode, vcr.store, vcr.name)
        rt = Runtime(vcr, effective)
        if effective == Mode.RECORD:
            if _proxy_child() and vcr.store.exists(vcr.name):
                rt.writer, ckpt = vcr.store.attach(vcr.name)
                rt.seq = ckpt["max_seq"]
                rt._span_counter = ckpt["max_s_span_counter"]
            else:
                rt.writer = vcr.store.create(vcr.name)
            if vcr.workspace and not _proxy_child():
                from .state import WorkspaceBackend

                rt.workspace_backend = WorkspaceBackend(vcr.workspace, rt.writer.blobs)
                rt.writer.manifest["state_initial"] = rt.workspace_backend.capture()
        else:
            run = vcr.store.load(vcr.name)
            rt.replay = ReplayEngine(_replay_spans(run.spans))
        rt._token = _ctx.current.set(rt)
        self.runtime = rt
        return rt

    def _enter_fork(self) -> Runtime:
        from .fork import HybridRuntime, build_intervention

        vcr = self.vcr
        cfg = vcr._fork_config  # type: ignore[attr-defined]
        source = vcr.store.load(cfg["source"])
        ordered = [s for s in source.spans if s.kind in (Kind.LLM, Kind.TOOL)]
        n = cfg["at"]
        if not (1 <= n <= len(ordered)):
            raise SystemExit(f"tt fork: --at {n} is out of range [1, {len(ordered)}]")
        fork_index = n - 1
        intervention, interv_desc = build_intervention(cfg)
        rt = HybridRuntime(vcr, ordered, fork_index, intervention=intervention)
        fork_span = ordered[fork_index]
        lineage = {
            "parent_run_id": source.manifest.get("run_id") or cfg["source"],
            "parent_name": cfg["source"],
            "fork_span_id": fork_span.id,
            "fork_index": n,
        }
        rt.writer = vcr.store.create(
            vcr.name,
            lineage=lineage,
            intervention=interv_desc,
            execution={"prefix": "replayed", "suffix": "live"},
        )
        # NOTE: prefix spans are copied on-match inside HybridRuntime.decision,
        # not upfront -- so the child trace equals the actually-executed trace.
        rt._token = _ctx.current.set(rt)
        self.runtime = rt
        return rt

    def __exit__(self, et, ev, tb) -> bool:
        rt = self.runtime
        if rt is None:
            return False
        _ctx.current.reset(rt._token)
        duration_ms = (time.time_ns() - rt.started_ns) / 1e6
        block_ok = et is None
        outcome = Outcome.PASS if block_ok else Outcome.FAIL
        status = RunStatus.COMPLETED if block_ok else RunStatus.FAILED
        if rt.writer is not None:
            if _proxy_child():
                rt.writer.close()
            else:
                rt.writer.finalize(
                    status=status.value, outcome=outcome.value, duration_ms=duration_ms
                )

        # Completeness invariants on a clean block:
        #   replay: every recorded span must have been consumed
        #   fork:   the full prefix must have replayed AND the fork point reached
        missing = 0
        fork_incomplete = False
        if block_ok:
            if rt.is_fork and (not rt.forked or rt.prefix.remaining):
                fork_incomplete = True
                missing = rt.prefix.remaining
            elif rt.replay is not None:
                missing = rt.replay.remaining
        _write_summary(
            rt,
            outcome=outcome,
            ok=block_ok and missing == 0 and not fork_incomplete,
            missing=missing,
        )
        if fork_incomplete:
            raise ReplayMismatch(
                f"fork did not reach the fork point "
                f"(replayed {rt.prefix.matched}/{rt.F} prefix spans)",
                reason="fork_prefix_incomplete",
            )
        if missing:
            raise ReplayMismatch(
                f"replay finished but {missing} recorded span(s) were not called",
                reason="missing_calls",
            )
        return False


def _write_summary(rt: Runtime, *, outcome: Outcome, ok: bool, missing: int) -> None:
    """Write a JSON sidecar the CLI reads to print its summary (if requested)."""
    path = _env("TRACETAPE_SUMMARY_FILE")
    if not path:
        return
    try:
        import json

        if rt.is_fork:
            matched = rt.prefix.matched  # actually replayed (not the total F)
            total = rt.F + rt.span_count
            upstream = rt.span_count
        elif rt.replay is not None:
            matched, total, upstream = rt.replay.matched, rt.replay.total, 0
        else:
            matched = total = upstream = rt.span_count
        summary = {
            "mode": rt.effective.value,
            "outcome": outcome.value,
            "ok": ok,
            "missing": missing,
            "matched": matched,
            "total": total,
            "upstream_calls": upstream,
            "span_count": rt.span_count,
            "adapters": sorted(rt._adapters),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f)
    except Exception:
        pass


class VCR:
    """The user-facing record/replay controller."""

    def __init__(
        self,
        name: str = "default",
        *,
        mode: str | Mode | None = None,
        store_root: str | Path = ".tracetape",
        # v0.2.1: workspace root for stateful (checkpoint) recording. May be
        redact: Iterable[str] | None = None,
        reporter: Reporter | None = None,
        report: bool = True,
        workspace: str | Path | None = None,
    ):
        env_mode = _env("TRACETAPE_MODE")
        env_run = _env("TRACETAPE_RUN")
        self.name = env_run or name
        chosen = mode if mode is not None else (env_mode or Mode.AUTO)
        self.mode = chosen if isinstance(chosen, Mode) else Mode(chosen)
        store_root = _env("TRACETAPE_STORE_ROOT") or store_root
        self.store = JsonlStore(store_root)
        # redact=None -> default patterns; redact=[] -> disabled.
        self.redactor = Redactor(redact)
        # v0.2.1: workspace root for stateful (checkpoint) recording. May be
        # overridden by TRACETAPE_WORKSPACE (set by `tt record --workspace ...`).
        self.workspace = _env("TRACETAPE_WORKSPACE") or workspace
        self.reporter = reporter if reporter is not None else Reporter(enabled=report)
        # v0.2 fork config (set by the `tt fork` CLI via env).
        self._fork_config = None
        if self.mode == Mode.FORK:
            self._fork_config = {
                "source": _env("TRACETAPE_FORK_SOURCE"),
                "at": int(_env("TRACETAPE_FORK_AT") or "1"),
                "model": _env("TRACETAPE_FORK_MODEL"),
                "replace_output": _env("TRACETAPE_FORK_REPLACE_OUTPUT"),
                "intervention": _env("TRACETAPE_FORK_INTERVENTION"),
            }

    @property
    def effective_mode(self) -> Mode:
        return _resolve_effective(self.mode, self.store, self.name)

    def run(self) -> _RunContext:
        return _RunContext(self)

    def fork(
        self,
        source: str,
        at: int,
        *,
        intervention: Any = None,
        name: str | None = None,
    ) -> _RunContext:
        """Configure this VCR for a fork run and return a ``with``-context.

        Replays ``source``'s prefix up to span ``at`` (1-based), applies
        ``intervention`` at the fork point, then continues live into a new run
        named ``name`` (default ``<source>_fork<n>``).
        """
        self.mode = Mode.FORK
        if name:
            self.name = name
        self._fork_config = {
            "source": source,
            "at": at,
            "model": None,
            "replace_output": None,
            "intervention": None,
            "intervention_obj": intervention,
        }
        return _RunContext(self)

    def tool(self, fn):
        from .adapters.tool import tool as _tool

        return _tool(self, fn)

    def openai(self, client):
        from .adapters.openai import wrap_openai

        return wrap_openai(self, client)

    def anthropic(self, client):
        from .adapters.anthropic import wrap_anthropic

        return wrap_anthropic(self, client)

    def pydantic_ai(self, **kwargs):
        from .vcr import pydantic_ai as _pydantic_ai

        return _pydantic_ai(self, **kwargs)

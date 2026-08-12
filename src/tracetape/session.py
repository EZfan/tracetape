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
from pathlib import Path
from typing import Any

from . import _ctx
from .canonical import match_key
from .redact import Redactor
from .replay import ReplayEngine, ReplayMismatch, reconstruct_error
from .schema import Kind, Mode, Outcome, RunStatus
from .storage import JsonlStore, RunWriter


def _env(key: str) -> str | None:
    v = os.environ.get(key)
    return v if v else None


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


class Runtime:
    """Active state for one ``with vcr.run()`` block."""

    def __init__(self, vcr: VCR, effective: Mode):
        self.vcr = vcr
        self.effective = effective
        self.seq = 0
        self.span_count = 0
        self.stack: list[str] = []
        self.writer: RunWriter | None = None
        self.replay: ReplayEngine | None = None
        self.started_ns = time.time_ns()
        self._token = None
        self._adapters: set[str] = set()

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def new_span_id(self) -> str:
        return f"s{self.next_seq()}"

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

    def _emit_end(self, span_id, red_output, error, duration_ms) -> None:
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
            }
        )

    # --- low-level span lifecycle (shared by tools + LLM adapter) ---
    def begin_span(self, kind: Kind, name: str, input_obj: Any) -> str:
        """Emit span.start, push onto the parent stack, log LIVE. Returns span id."""
        red_input = self.vcr.redactor.redact(input_obj)
        mk = match_key(kind.value, name, red_input)
        span_id = self.new_span_id()
        self._emit_start(span_id, self.parent_id, kind, name, red_input, mk)
        self.stack.append(span_id)
        self.span_count += 1
        self.vcr.reporter.live(kind, name)
        return span_id

    def end_span(
        self,
        span_id: str,
        *,
        output: Any = None,
        error: dict | None = None,
        duration_ms: float = 0.0,
    ) -> None:
        red_out = self.vcr.redactor.redact(output) if output is not None else None
        self._emit_end(span_id, red_out, error, duration_ms)
        self.stack.pop()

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
        self.end_span(span_id, output=output, duration_ms=(time.perf_counter() - t0) * 1000)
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
        self.end_span(span_id, output=output, duration_ms=(time.perf_counter() - t0) * 1000)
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


class _RunContext:
    def __init__(self, vcr: VCR):
        self.vcr = vcr
        self.runtime: Runtime | None = None

    def __enter__(self) -> Runtime:
        vcr = self.vcr
        effective = _resolve_effective(vcr.mode, vcr.store, vcr.name)
        rt = Runtime(vcr, effective)
        if effective == Mode.RECORD:
            rt.writer = vcr.store.create(vcr.name)
        else:
            run = vcr.store.load(vcr.name)
            rt.replay = ReplayEngine(run.spans)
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
            rt.writer.finalize(status=status.value, outcome=outcome.value, duration_ms=duration_ms)
        # A clean block must also have consumed every recorded span during replay.
        missing = rt.replay.remaining if (block_ok and rt.replay is not None) else 0
        _write_summary(rt, outcome=outcome, ok=block_ok and missing == 0, missing=missing)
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

        if rt.replay is not None:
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
        redact: Iterable[str] | None = None,
        reporter: Reporter | None = None,
        report: bool = True,
    ):
        env_mode = _env("TRACETAPE_MODE")
        env_run = _env("TRACETAPE_RUN")
        self.name = env_run or name
        chosen = mode if mode is not None else (env_mode or Mode.AUTO)
        self.mode = chosen if isinstance(chosen, Mode) else Mode(chosen)
        self.store = JsonlStore(store_root)
        # redact=None -> default patterns; redact=[] -> disabled.
        self.redactor = Redactor(redact)
        self.reporter = reporter if reporter is not None else Reporter(enabled=report)

    @property
    def effective_mode(self) -> Mode:
        return _resolve_effective(self.mode, self.store, self.name)

    def run(self) -> _RunContext:
        return _RunContext(self)

    def tool(self, fn):
        from .adapters.tool import tool as _tool

        return _tool(self, fn)

    def openai(self, client):
        from .adapters.openai import wrap_openai

        return wrap_openai(self, client)

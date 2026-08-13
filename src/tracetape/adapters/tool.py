"""The ``@vcr.tool`` decorator (sync + async).

Wraps a plain Python function so that, *inside* a ``with vcr.run()`` block, each
call is recorded (RECORD) or replayed (REPLAY). Outside a run block the function
is called live with zero overhead -- so decorating a function is always safe.

The call's input is the argument dict bound by signature, so ``add(1, 2)`` and
``add(a=1, b=2)`` produce the same match key.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

from .._ctx import current
from ..schema import Kind


def _bind_input(fn: Callable, args: tuple, kwargs: dict) -> dict:
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        d = dict(bound.arguments)
        d.pop("self", None)
        d.pop("cls", None)
        return d
    except TypeError:
        return {"args": list(args), "kwargs": dict(kwargs)}


def _run_sync(rt, kind, name, input_obj, live_fn):
    d = rt.decision(kind, name, input_obj)
    if d.mode == "replay":
        return d.output
    if d.mode == "record_given":  # fork-point observation replace
        sid = rt.begin_span(kind, name, input_obj)
        rt.end_span(sid, output=d.output)
        return d.output
    # live / live_modified (tools ignore a modified request)
    return rt.record_call(kind, name, input_obj, live_fn)


async def _run_async(rt, kind, name, input_obj, live_async_fn):
    d = rt.decision(kind, name, input_obj)
    if d.mode == "replay":
        return d.output
    if d.mode == "record_given":
        sid = rt.begin_span(kind, name, input_obj)
        rt.end_span(sid, output=d.output)
        return d.output
    return await rt.record_call_async(kind, name, input_obj, live_async_fn)


def tool(vcr, fn):
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def aw(*args, **kwargs):
            rt = current.get()
            if rt is None:
                return await fn(*args, **kwargs)
            rt._note_adapter("tool")
            input_obj = _bind_input(fn, args, kwargs)
            return await _run_async(
                rt, Kind.TOOL, fn.__name__, input_obj, lambda: fn(*args, **kwargs)
            )

        return aw

    @functools.wraps(fn)
    def w(*args, **kwargs):
        rt = current.get()
        if rt is None:
            return fn(*args, **kwargs)
        rt._note_adapter("tool")
        input_obj = _bind_input(fn, args, kwargs)
        return _run_sync(rt, Kind.TOOL, fn.__name__, input_obj, lambda: fn(*args, **kwargs))

    return w

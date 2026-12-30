"""Pydantic AI capability: record/replay tool calls with optional side-effect blocking.

Install the optional extra ``tracetape[pydantic-ai]`` (``pydantic-ai-slim``) to use
``vcr.pydantic_ai(...)`` as an :class:`~pydantic_ai.capabilities.AbstractCapability`
on a :class:`~pydantic_ai.agent.Agent`.

During ``Mode.RECORD``, tools not listed in ``read_only_tools`` can be blocked so their
real implementations never run (useful for capturing LLM trajectories without live writes).
During ``Mode.REPLAY``, every tool call is served from the cassette — no live execution.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any, Literal

from .._ctx import current
from ..schema import Kind
from ..session import _serialize_error

try:
    from pydantic_ai.capabilities import AbstractCapability
except ImportError:  # pragma: no cover - exercised via ImportError tests / skip
    AbstractCapability = None  # type: ignore[assignment,misc]


_PAI_INSTALL_MSG = (
    'pydantic-ai is required for TraceTape Pydantic AI support. '
    'Install with: pip install "tracetape[pydantic-ai]"'
)


class SideEffectBlockedError(RuntimeError):
    """Raised when a side-effecting tool is blocked during record (``on_blocked="error"``)."""

    def __init__(self, tool_name: str, args: dict[str, Any]) -> None:
        self.tool_name = tool_name
        self.args = args
        super().__init__(f"Side-effecting tool {tool_name!r} blocked during record")


def _require_pydantic_ai() -> None:
    if AbstractCapability is None:
        raise ImportError(_PAI_INSTALL_MSG)


def _normalize_read_only(read_only_tools: Iterable[str] | None) -> frozenset[str]:
    if read_only_tools is None:
        return frozenset()
    return frozenset(read_only_tools)


def _tool_input(
    args: dict[str, Any], *, read_only: bool, blocked: bool
) -> dict[str, Any]:
    return {"args": args, "blocked": blocked, "read_only": read_only}


def _recording_flags(
    tool_name: str,
    *,
    read_only_tools: frozenset[str],
    block_side_effects: bool,
) -> tuple[bool, bool]:
    read_only = tool_name in read_only_tools
    blocked = block_side_effects and not read_only
    return read_only, blocked


def pydantic_ai_capability(
    vcr,
    *,
    read_only_tools: Iterable[str] | None = None,
    block_side_effects: bool = True,
    on_blocked: Literal["stub", "error"] | Callable[[str, dict[str, Any]], Any] = "stub",
):
    """Build a :class:`TraceTapeCapability` for ``Agent(..., capabilities=[...])``."""
    _require_pydantic_ai()
    return TraceTapeCapability(
        vcr,
        read_only_tools=read_only_tools,
        block_side_effects=block_side_effects,
        on_blocked=on_blocked,
    )


if AbstractCapability is not None:

    class TraceTapeCapability(AbstractCapability):
        """Record/replay Pydantic AI tool executions through an active ``VCR`` run."""

        def __init__(
            self,
            vcr,
            *,
            read_only_tools: Iterable[str] | None = None,
            block_side_effects: bool = True,
            on_blocked: Literal["stub", "error"] | Callable[[str, dict[str, Any]], Any] = "stub",
        ) -> None:
            super().__init__()
            self._vcr = vcr
            self._read_only = _normalize_read_only(read_only_tools)
            self._block_side_effects = block_side_effects
            self._on_blocked = on_blocked

        def _blocked_output(self, tool_name: str, args: dict[str, Any]) -> Any:
            mode = self._on_blocked
            if mode == "stub":
                return {"blocked": True, "tool": tool_name, "args": args}
            if mode == "error":
                raise SideEffectBlockedError(tool_name, args)
            return mode(tool_name, args)

        async def wrap_tool_execute(
            self,
            ctx,
            *,
            call,
            tool_def,
            args,
            handler,
        ) -> Any:
            rt = current.get()
            if rt is None:
                return await handler(args)

            rt._note_adapter("pydantic_ai")
            tool_name = call.tool_name
            args_dict = dict(args)
            read_only, blocked = _recording_flags(
                tool_name,
                read_only_tools=self._read_only,
                block_side_effects=self._block_side_effects,
            )
            input_obj = _tool_input(args_dict, read_only=read_only, blocked=blocked)

            d = rt.decision(Kind.TOOL, tool_name, input_obj)
            if d.mode == "replay":
                return d.output
            if d.mode == "record_given":
                sid = rt.begin_span(Kind.TOOL, tool_name, input_obj)
                rt.end_span(sid, output=d.output)
                return d.output

            if blocked:
                return await self._record_without_execute(rt, tool_name, input_obj, args_dict)
            return await rt.record_call_async(
                Kind.TOOL, tool_name, input_obj, lambda: handler(args)
            )

        async def _record_without_execute(
            self,
            rt,
            tool_name: str,
            input_obj: dict[str, Any],
            args_dict: dict[str, Any],
        ) -> Any:
            span_id = rt.begin_span(Kind.TOOL, tool_name, input_obj)
            t0 = time.perf_counter()
            try:
                output = self._blocked_output(tool_name, args_dict)
            except Exception as e:
                rt.end_span(
                    span_id,
                    error=_serialize_error(e),
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )
                raise
            rt.end_span(
                span_id,
                output=output,
                duration_ms=(time.perf_counter() - t0) * 1000,
                state=rt._capture_state(),
            )
            return output

else:

    class TraceTapeCapability:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_pydantic_ai()

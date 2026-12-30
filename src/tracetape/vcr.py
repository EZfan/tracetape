"""Thin VCR extension factories (optional adapters)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session import VCR


def pydantic_ai(
    vcr: VCR,
    *,
    read_only_tools=None,
    block_side_effects: bool = True,
    on_blocked="stub",
):
    """Return a Pydantic AI capability wired to this ``VCR`` (requires ``tracetape[pydantic-ai]``)."""
    from .adapters.pydantic_ai import pydantic_ai_capability

    return pydantic_ai_capability(
        vcr,
        read_only_tools=read_only_tools,
        block_side_effects=block_side_effects,
        on_blocked=on_blocked,
    )

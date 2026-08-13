"""Secret redaction.

Done once, at record time, *before* canonicalization and storage, so secrets
never reach disk, the match-key hash, or the diff output. Values under a
sensitive key are replaced wholesale with ``"<redacted>"`` (never hashed --
hashing is reversible-by-search and gives a false sense of safety).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any


def _normalize(s: str) -> str:
    """Lowercase and strip non-alphanumerics so ``api_key``/``api-key``/``apikey`` collide."""
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


#: Default sensitive key substrings (matched case-insensitively as substrings).
DEFAULT_PATTERNS: tuple[str, ...] = (
    "authorization",
    "api_key",
    "apikey",
    "secret",
    "token",
    "cookie",
    "password",
    "passwd",
    "credential",
)

_REDACTED = "<redacted>"


class Redactor:
    """Recursive key-based secret redactor."""

    def __init__(self, patterns: Iterable[str] | None = None):
        self._pats = tuple(
            p.lower() for p in (patterns if patterns is not None else DEFAULT_PATTERNS)
        )

    @property
    def patterns(self) -> tuple[str, ...]:
        return self._pats

    @property
    def active(self) -> bool:
        return bool(self._pats)

    def is_sensitive(self, key: Any) -> bool:
        k = _normalize(key)
        return any(p and _normalize(p) in k for p in self._pats)

    def redact(self, obj: Any) -> Any:
        """Return a redacted copy of ``obj`` (dicts/lists recursed; scalars kept)."""
        if not self._pats:
            return obj
        return self._walk(obj)

    def _walk(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            out: dict[Any, Any] = {}
            for k, v in obj.items():
                out[k] = _REDACTED if self.is_sensitive(k) else self._walk(v)
            return out
        if isinstance(obj, list):
            return [self._walk(v) for v in obj]
        return obj


#: A process-wide default redactor (sensitive keys stripped everywhere).
DEFAULT_REDACTOR = Redactor()


def contains_redaction(obj: Any) -> bool:
    """True if ``obj`` (after redaction) contains ``"<redacted>"`` -- i.e. a secret
    key in dicts/lists would be redacted away, meaning the payload is not safe to
    re-feed to a live agent."""
    if obj is None:
        return False
    if isinstance(obj, str):
        return False  # output is a string (search result text), not a struct
    redacted = DEFAULT_REDACTOR.redact(obj)
    if isinstance(redacted, dict):
        return any(_value_is_redacted(v) for v in redacted.values())
    if isinstance(redacted, list):
        return any(contains_redaction(x) for x in redacted)
    return False


def _value_is_redacted(v: Any) -> bool:
    if v == "<redacted>":
        return True
    if isinstance(v, dict):
        return contains_redaction(v)
    if isinstance(v, list):
        return any(_value_is_redacted(x) for x in v)
    return False

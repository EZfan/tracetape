"""Secret redaction.

Done once, at record time, *before* canonicalization and storage, so secrets
never reach disk, the match-key hash, or the diff output. Values under a
sensitive key are replaced wholesale with ``"<redacted>"`` (never hashed --
hashing is reversible-by-search and gives a false sense of safety).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from re import Pattern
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

# Standard LLM usage / limit fields (never credentials).
_TOKEN_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "max_tokens",
        "max_completion_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    }
)

_REDACTED = "<redacted>"

# High-confidence secret shapes embedded in free text (order: more specific first).
_SECRET_STRING_PATTERNS: tuple[Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"sk-ant-[A-Za-z0-9_-]{16,}",
        r"sk-[A-Za-z0-9_-]{16,}",
        r"gh[pousr]_[A-Za-z0-9]{20,}",
        r"AIza[0-9A-Za-z_-]{30,}",
        r"Bearer\s+\S{12,}",
    )
)


def _numeric_scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_numeric_tree(v: Any) -> bool:
    """True for numeric scalars or dicts whose values are numeric trees."""
    if _numeric_scalar(v):
        return True
    if not isinstance(v, dict) or not v:
        return False
    return all(_is_numeric_tree(x) for x in v.values())


def is_token_count_field(key: Any, value: Any = None) -> bool:
    """True when *key* names an LLM token budget/usage counter with a safe *value*."""
    if not isinstance(key, str) or value is None:
        return False
    k = key.lower()
    if k == "usage":
        return _is_numeric_tree(value)
    if k in _TOKEN_COUNT_KEYS or k.endswith("_tokens"):
        return _numeric_scalar(value) or _is_numeric_tree(value)
    if k == "tokens":
        return _numeric_scalar(value)
    return False


def _redact_string_secrets(s: str) -> str:
    out = s
    for pat in _SECRET_STRING_PATTERNS:
        out = pat.sub(_REDACTED, out)
    return out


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

    def is_sensitive(self, key: Any, value: Any = None) -> bool:
        if is_token_count_field(key, value):
            return False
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
                out[k] = _REDACTED if self.is_sensitive(k, v) else self._walk(v)
            return out
        if isinstance(obj, list):
            return [self._walk(v) for v in obj]
        if isinstance(obj, str):
            return _redact_string_secrets(obj)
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
    if isinstance(v, str):
        return _REDACTED in v
    return False

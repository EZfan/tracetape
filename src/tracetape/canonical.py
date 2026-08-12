"""Canonical serialization + match keys.

A *match key* is a content hash of the canonical form of a request, so that two
calls that behave identically hash identically even if their dict key order or
irrelevant metadata differs. Canonicalization is intentionally conservative:
it only sorts keys and normalizes containers; it does **not** drop fields by
default (callers pass ``drop_keys`` for provider-specific volatile fields).
Secrets are handled separately by :mod:`tracetape.redact` *before* hashing.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any


def json_default(o: Any) -> Any:
    """Best-effort fallback so *any* Python object can be stored/hashed.

    Objects with ``__dict__`` are flattened; everything else falls back to
    ``repr``. This guarantees record never crashes on an exotic argument.
    """
    if hasattr(o, "__dict__") and vars(o):
        return {k: v for k, v in vars(o).items() if not str(k).startswith("_")}
    if isinstance(o, set):
        return sorted(o, key=repr)
    return repr(o)


def _canonicalize(obj: Any, drop_keys: frozenset[str]) -> Any:
    if isinstance(obj, dict):
        return {k: _canonicalize(v, drop_keys) for k, v in obj.items() if k not in drop_keys}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v, drop_keys) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return {"$bytes_b64": base64.b64encode(bytes(obj)).decode("ascii")}
    return obj


def canonical_json(obj: Any, *, drop_keys: frozenset[str] | None = None) -> str:
    """Stable JSON: sorted keys, minimal separators, survives key reorder."""
    norm = _canonicalize(obj, drop_keys or frozenset())
    return json.dumps(
        norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=json_default
    )


def match_key(
    kind: str, name: str, input_obj: Any, *, drop_keys: frozenset[str] | None = None
) -> str:
    """``sha256:<hex>`` of the canonical request. Two equivalent calls collide."""
    payload = canonical_json(
        {"kind": str(kind), "name": name, "input": input_obj}, drop_keys=drop_keys
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

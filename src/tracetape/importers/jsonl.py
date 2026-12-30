"""Generic JSONL trajectories → TraceTape span events."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..canonical import match_key
from ..schema import SCHEMA_VERSION, Kind


def _compact_span(record: dict, seq: int) -> list[dict]:
    kind = str(record.get("kind", Kind.TOOL.value))
    name = str(record.get("name") or "span")
    inp = record.get("input")
    out = record.get("output")
    err = record.get("error")
    mk = record.get("match_key") or match_key(kind, name, inp)
    sid = f"s{seq}"
    start = {
        "schema_version": SCHEMA_VERSION,
        "seq": seq,
        "event": "span.start",
        "span_id": sid,
        "parent_span_id": record.get("parent_span_id"),
        "kind": kind,
        "name": name,
        "timestamp_ns": record.get("timestamp_ns", seq),
        "input": inp,
        "match_key": mk,
    }
    end = {
        "schema_version": SCHEMA_VERSION,
        "seq": seq + 1,
        "event": "span.end",
        "span_id": sid,
        "timestamp_ns": record.get("timestamp_ns", seq + 1),
        "output": out,
        "duration_ms": record.get("duration_ms", 1.0),
        "error": err,
    }
    return [start, end]


def jsonl_to_events(lines: list[str]) -> tuple[list[dict], str, float]:
    events: list[dict] = []
    seq = 0
    duration_ms = 0.0
    outcome = "unknown"
    pending: dict[str, dict] = {}

    for line in lines:
        line = line.strip()
        if not line:
            continue
        record: dict[str, Any] = json.loads(line)
        ev = record.get("event")
        if ev in ("span.start", "span.end", "run.end"):
            if "schema_version" not in record:
                record = {**record, "schema_version": SCHEMA_VERSION}
            events.append(record)
            if ev == "span.end":
                dur = record.get("duration_ms")
                if isinstance(dur, (int, float)):
                    duration_ms += float(dur)
            if ev == "run.end":
                oc = (record.get("outcome") or {}).get("status")
                if oc:
                    outcome = str(oc)
            continue

        if "kind" in record and "name" in record and ev is None:
            seq += 1
            pair = _compact_span(record, seq)
            seq += 1
            events.extend(pair)
            dur = record.get("duration_ms", 1.0)
            if isinstance(dur, (int, float)):
                duration_ms += float(dur)
            continue

        if ev == "span.start":
            pending[record["span_id"]] = record
        elif ev == "span.end" and record.get("span_id") in pending:
            sid = record.get("span_id")
            start = pending.pop(sid, None)
            if start:
                events.extend([start, record])
                dur = record.get("duration_ms")
                if isinstance(dur, (int, float)):
                    duration_ms += float(dur)

    if outcome == "unknown" and events:
        outcome = "pass"
    return events, outcome, duration_ms or float(len(events))


def import_jsonl(path: str | Path) -> tuple[list[dict], str, float, dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    events, outcome, duration_ms = jsonl_to_events(lines)
    provenance = {"source": "jsonl", "path": str(Path(path).resolve())}
    return events, outcome, duration_ms, provenance

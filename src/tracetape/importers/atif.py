"""ATIF v1.x JSON → TraceTape span events (Inspect AI / Harbor trajectories)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..canonical import match_key
from ..schema import SCHEMA_VERSION, Kind


def _observation_map(step: dict) -> dict[str, Any]:
    obs = step.get("observation") or {}
    out: dict[str, Any] = {}
    for item in obs.get("results") or []:
        cid = item.get("source_call_id") or item.get("tool_call_id")
        if cid:
            out[str(cid)] = item.get("content", item)
    return out


def atif_to_events(doc: dict) -> tuple[list[dict], str, float]:
    """Convert a parsed ATIF v1 document to TraceTape event dicts."""
    events: list[dict] = []
    seq = 0
    duration_ms = 0.0
    agent = doc.get("agent") or {}
    default_model = agent.get("model_name") or agent.get("name") or "llm"

    for step in doc.get("steps") or []:
        source = step.get("source")
        if source != "agent":
            continue
        tool_calls = step.get("tool_calls") or []
        obs_by_id = _observation_map(step)

        if tool_calls:
            for tc in tool_calls:
                cid = str(tc.get("tool_call_id") or tc.get("id") or seq)
                fname = tc.get("function_name") or tc.get("name") or "tool"
                args = tc.get("arguments") or tc.get("args") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                mk = match_key(Kind.TOOL.value, fname, args)
                seq += 1
                sid = f"s{seq}"
                events.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "seq": seq,
                        "event": "span.start",
                        "span_id": sid,
                        "parent_span_id": None,
                        "kind": Kind.TOOL.value,
                        "name": fname,
                        "timestamp_ns": seq,
                        "input": args,
                        "match_key": mk,
                    }
                )
                seq += 1
                out = obs_by_id.get(cid)
                dur = float(step.get("duration_ms") or 1.0)
                duration_ms += dur
                events.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "seq": seq,
                        "event": "span.end",
                        "span_id": sid,
                        "timestamp_ns": seq,
                        "output": out,
                        "duration_ms": dur,
                        "error": None,
                    }
                )
        else:
            model = step.get("model_name") or default_model
            msg = step.get("message")
            inp = {"message": msg, "step_id": step.get("step_id")}
            mk = match_key(Kind.LLM.value, model, inp)
            seq += 1
            sid = f"s{seq}"
            events.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "seq": seq,
                    "event": "span.start",
                    "span_id": sid,
                    "parent_span_id": None,
                    "kind": Kind.LLM.value,
                    "name": model,
                    "timestamp_ns": seq,
                    "input": inp,
                    "match_key": mk,
                }
            )
            seq += 1
            dur = float(step.get("duration_ms") or 1.0)
            duration_ms += dur
            events.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "seq": seq,
                    "event": "span.end",
                    "span_id": sid,
                    "timestamp_ns": seq,
                    "output": msg,
                    "duration_ms": dur,
                    "error": None,
                }
            )

    outcome = "unknown"
    fm = doc.get("final_metrics") or {}
    status = str(fm.get("status") or doc.get("status") or "").lower()
    if status in ("success", "pass", "completed", "ok"):
        outcome = "pass"
    elif status in ("fail", "failed", "error"):
        outcome = "fail"

    return events, outcome, duration_ms or float(len(events))


def import_atif(path: str | Path) -> tuple[list[dict], str, float, dict]:
    """Read an ATIF v1 JSON file and return events, outcome, duration, provenance."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    doc = json.loads(raw)
    if not str(doc.get("schema_version", "")).startswith("ATIF"):
        raise ValueError(f"not an ATIF v1 document (schema_version={doc.get('schema_version')!r})")
    events, outcome, duration_ms = atif_to_events(doc)
    provenance = {
        "source": "atif",
        "path": str(Path(path).resolve()),
        "schema_version": doc.get("schema_version"),
        "session_id": doc.get("session_id"),
        "trajectory_id": doc.get("trajectory_id"),
    }
    return events, outcome, duration_ms, provenance

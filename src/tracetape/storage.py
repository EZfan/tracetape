"""On-disk trace storage: JSONL event log + content-addressed blobs + manifest.

Layout::

    .tracetape/runs/<name>/
        manifest.json      # run metadata (git commit, env, outcome, ...)
        events.jsonl       # append-only span.start / span.end / run.end
        blobs/sha256:...   # large payloads (>32KB) live here, referenced by hash

JSONL is chosen over SQLite for the MVP because it is git-diff friendly, human
readable, streamable, crash-safe (already-flushed lines survive), and trivial to
import into anything later.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canonical import json_default
from .schema import SCHEMA_VERSION, Kind, Span

#: Payloads larger than this (serialized bytes) are offloaded to a blob.
DEFAULT_BLOB_THRESHOLD = 32 * 1024


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return safe or "run"


def _pkg_version() -> str:
    try:
        from importlib.metadata import version

        return version("tracetape")
    except Exception:
        return "0.1.0"


def _ulid() -> str:
    """A compact, time-prefixed, sortable id (ULID-like, 26 chars)."""
    t = int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000)
    rand = os.urandom(10).hex()
    return f"{t:013x}{rand}"[:26]


def git_info(cwd: str | Path = ".") -> dict | None:
    """Return ``{"commit", "dirty"}`` or ``None`` if not a git repo / git missing."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(cwd), capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if not commit:
            return None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return None


class BlobStore:
    """Content-addressed store for large payloads."""

    def __init__(self, blobs_dir: Path, *, threshold: int = DEFAULT_BLOB_THRESHOLD):
        self.dir = Path(blobs_dir)
        self.threshold = threshold
        self.dir.mkdir(parents=True, exist_ok=True)

    def maybe_offload(self, value: Any) -> Any:
        if value is None:
            return value
        try:
            data = json.dumps(
                value, ensure_ascii=False, sort_keys=True, default=json_default
            ).encode("utf-8")
        except (TypeError, ValueError):
            return value
        if len(data) <= self.threshold:
            return value
        ref = "sha256:" + hashlib.sha256(data).hexdigest()
        path = self.dir / ref
        if not path.exists():
            path.write_bytes(data)
        return {"$blob": ref, "size": len(data)}

    def resolve(self, value: Any) -> Any:
        """Inverse of offload: dereference a ``{"$blob": ...}`` marker."""
        if isinstance(value, dict) and set(value.keys()) == {"$blob", "size"}:
            path = self.dir / value["$blob"]
            if path.exists():
                try:
                    return json.loads(path.read_bytes())
                except (TypeError, ValueError, OSError):
                    return value
        return value

    # --- direct content-addressed put/get (used by the workspace state backend) ---
    def put_bytes(self, data: bytes) -> str:
        ref = "sha256:" + hashlib.sha256(data).hexdigest()
        path = self.dir / ref
        if not path.exists():
            path.write_bytes(data)
        return ref

    def get_bytes(self, ref: str) -> bytes:
        return (self.dir / ref).read_bytes()

    def put_json(self, value: Any) -> str:
        return self.put_bytes(
            json.dumps(value, ensure_ascii=False, sort_keys=True, default=json_default).encode(
                "utf-8"
            )
        )

    def get_json(self, ref: str) -> Any:
        return json.loads((self.dir / ref).read_bytes())


@dataclass
class Run:
    """An loaded cassette: manifest + reconstructed spans."""

    name: str
    manifest: dict
    spans: list[Span] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        return self.manifest.get("outcome", {}).get("status", "unknown")

    @property
    def status(self) -> str:
        return self.manifest.get("status", "unknown")

    @property
    def commit(self) -> str | None:
        git = self.manifest.get("git") or {}
        return git.get("commit")

    @property
    def dirty(self) -> bool:
        git = self.manifest.get("git") or {}
        return bool(git.get("dirty"))

    @property
    def duration_ms(self) -> float | None:
        return self.manifest.get("duration_ms")

    @property
    def command(self) -> list[str]:
        return list(self.manifest.get("command", []))

    @property
    def lineage(self) -> dict:
        return self.manifest.get("lineage") or {}

    @property
    def parent_name(self) -> str | None:
        return self.lineage.get("parent_name")

    @property
    def intervention(self) -> dict:
        return self.manifest.get("intervention") or {}

    @property
    def is_fork(self) -> bool:
        return bool(self.lineage)


class RunWriter:
    """Writes events.jsonl for a recording run and finalizes the manifest."""

    def __init__(self, run_dir: Path, manifest: dict):
        self.run_dir = run_dir
        self.manifest = manifest
        self.events_path = run_dir / "events.jsonl"
        self.blobs = BlobStore(run_dir / "blobs")
        self._f = open(self.events_path, "a", encoding="utf-8")

    def emit(self, event: dict) -> None:
        # Offload bulky payloads before they hit the line-oriented log.
        for key in ("input", "output"):
            if key in event:
                event[key] = self.blobs.maybe_offload(event[key])
        self._f.write(json.dumps(event, ensure_ascii=False, default=json_default) + "\n")
        self._f.flush()

    def add_adapter(self, name: str) -> None:
        adapters = self.manifest.setdefault("adapters", [])
        if name not in adapters:
            adapters.append(name)

    def finalize(self, *, status: str, outcome: str, duration_ms: float) -> None:
        self.close()
        self.manifest["status"] = status
        self.manifest["outcome"] = {"status": outcome}
        self.manifest["duration_ms"] = round(duration_ms, 3)
        (self.run_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


class JsonlStore:
    """Top-level store over ``.tracetape/runs/``."""

    def __init__(self, root: str | Path = ".tracetape"):
        self.root = Path(root)

    def run_dir(self, name: str) -> Path:
        return self.root / "runs" / _safe_name(name)

    def exists(self, name: str) -> bool:
        return (self.run_dir(name) / "events.jsonl").exists()

    def list_runs(self) -> list[str]:
        base = self.root / "runs"
        if not base.exists():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir())

    def create(
        self,
        name: str,
        *,
        lineage: dict | None = None,
        intervention: dict | None = None,
        execution: dict | None = None,
    ) -> RunWriter:
        rd = self.run_dir(name)
        if rd.exists():
            shutil.rmtree(rd)
        (rd / "blobs").mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": _ulid(),
            "name": name,
            "status": "running",
            "started_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
            "duration_ms": None,
            "command": list(sys.argv),
            "runtime": {"python": platform.python_version(), "platform": platform.system()},
            "git": git_info(),
            "tracetape": {"version": _pkg_version()},
            "adapters": [],
            "outcome": {"status": "unknown"},
        }
        if lineage:
            manifest["lineage"] = lineage
        if intervention:
            manifest["intervention"] = intervention
        if execution:
            manifest["execution"] = execution
        (rd / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return RunWriter(rd, manifest)

    def attach(self, name: str) -> tuple[RunWriter, dict[str, int]]:
        """Append to an existing run (``tt run`` proxy + in-process ``VCR`` tools)."""
        rd = self.run_dir(name)
        events_path = rd / "events.jsonl"
        if not events_path.exists():
            raise FileNotFoundError(f"No TraceTape run named {name!r} under {self.root}")
        manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = _events_checkpoint(events_path)
        return RunWriter(rd, manifest), checkpoint

    def load(self, name: str) -> Run:
        rd = self.run_dir(name)
        if not (rd / "events.jsonl").exists():
            raise FileNotFoundError(f"No TraceTape run named {name!r} under {self.root}")
        manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        spans = _reconstruct_spans(rd / "events.jsonl", BlobStore(rd / "blobs"))
        return Run(name=name, manifest=manifest, spans=spans)

    def import_run(
        self,
        name: str,
        *,
        events: list[dict],
        provenance: dict,
        outcome: str = "unknown",
        duration_ms: float = 0.0,
        force: bool = False,
    ) -> Path:
        """Write a run from pre-built events (external import; not replay-safe unless native)."""
        if self.exists(name) and not force:
            raise FileExistsError(f"Run {name!r} already exists under {self.root}")
        rd = self.run_dir(name)
        if rd.exists():
            shutil.rmtree(rd)
        (rd / "blobs").mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": _ulid(),
            "name": name,
            "status": "completed",
            "started_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
            "duration_ms": round(duration_ms, 3),
            "command": [],
            "runtime": {"python": platform.python_version(), "platform": platform.system()},
            "git": None,
            "tracetape": {"version": _pkg_version()},
            "adapters": ["import"],
            "outcome": {"status": outcome},
            "imported": True,
            "provenance": provenance,
        }
        writer = RunWriter(rd, manifest)
        for ev in events:
            if "schema_version" not in ev:
                ev = {**ev, "schema_version": SCHEMA_VERSION}
            writer.emit(ev)
        writer.finalize(status="completed", outcome=outcome, duration_ms=duration_ms)
        return rd


def _span_counter_from_id(span_id: Any) -> tuple[str, int] | None:
    """Parse ``s{n}`` (in-process VCR) or ``p{n}`` (``tt run`` proxy) span ids."""
    if not isinstance(span_id, str) or len(span_id) < 2:
        return None
    prefix = span_id[0]
    if prefix not in ("s", "p") or not span_id[1:].isdigit():
        return None
    return prefix, int(span_id[1:])


def _events_checkpoint(path: Path) -> dict[str, int]:
    """Return seq/s/p high-water marks already present in *path*."""
    max_seq = 0
    max_s = 0
    max_p = 0
    if not path.exists():
        return {"max_seq": 0, "max_s_span_counter": 0, "max_p_span_counter": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ev = json.loads(line)
        max_seq = max(max_seq, int(ev.get("seq") or 0))
        parsed = _span_counter_from_id(ev.get("span_id"))
        if parsed is None:
            continue
        prefix, num = parsed
        if prefix == "s":
            max_s = max(max_s, num)
        else:
            max_p = max(max_p, num)
    return {
        "max_seq": max_seq,
        "max_s_span_counter": max_s,
        "max_p_span_counter": max_p,
    }


def _reconstruct_spans(path: Path, blobs: BlobStore) -> list[Span]:
    """Merge span.start + span.end events back into Span objects.

    A span that started but never ended (process crashed mid-call) is still
    returned, as a partial span -- this is what makes the log crash-safe.
    """
    started: dict[str, Span] = {}
    finished: list[Span] = []
    if not path.exists():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ev = json.loads(line)
        if ev.get("event") == "span.start":
            sid = ev["span_id"]
            started[sid] = Span(
                id=sid,
                kind=Kind(ev["kind"]),
                name=ev["name"],
                parent_id=ev.get("parent_span_id"),
                input=blobs.resolve(ev.get("input")),
                match_key=ev.get("match_key"),
                started_at_ns=ev.get("timestamp_ns", 0),
                seq_start=ev.get("seq", 0),
            )
        elif ev.get("event") == "span.end":
            sid = ev["span_id"]
            span = started.pop(sid, None)
            if span is None:
                continue
            span.output = blobs.resolve(ev.get("output"))
            span.error = ev.get("error")
            span.duration_ms = ev.get("duration_ms")
            span.ended_at_ns = ev.get("timestamp_ns")
            span.seq_end = ev.get("seq")
            span.state_after = ev.get("state")
            finished.append(span)
    # Anything still "started" here was never ended -> include as partial.
    finished.extend(started.values())
    finished.sort(key=lambda s: s.seq_start)
    return finished


def events_highwater(events_path: Path) -> tuple[int, int, int]:
    """Return ``(max_seq, max_s_span_num, max_p_span_num)`` from ``events.jsonl``."""
    ckpt = _events_checkpoint(events_path)
    return (
        ckpt["max_seq"],
        ckpt["max_s_span_counter"],
        ckpt["max_p_span_counter"],
    )


def append_writer(store: JsonlStore, name: str) -> RunWriter:
    """Open an existing run for append (does not delete prior events)."""
    rd = store.run_dir(name)
    if not (rd / "events.jsonl").exists():
        raise FileNotFoundError(f"No TraceTape run named {name!r} under {store.root}")
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    return RunWriter(rd, manifest)


def prune_runs(
    root: str | Path,
    keep: int,
    *,
    exclude: frozenset[str] | None = None,
) -> int:
    """Drop oldest run directories under ``root/runs/``, keeping at most *keep* newest.

    Names in *exclude* (filesystem-safe run dir names) are never removed.
    """
    if keep < 1:
        raise ValueError("keep must be >= 1")
    exclude = exclude or frozenset()
    base = Path(root) / "runs"
    if not base.is_dir():
        return 0
    dirs = [p for p in base.iterdir() if p.is_dir()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    keep_names: set[str] = set(exclude)
    for p in dirs:
        if p.name in keep_names:
            continue
        if len(keep_names) < keep:
            keep_names.add(p.name)
    removed = 0
    for p in dirs:
        if p.name not in keep_names:
            shutil.rmtree(p)
            removed += 1
    return removed

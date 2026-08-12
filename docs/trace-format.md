# Trace format specification

`schema_version: "0.1"`. This document is the authoritative description of the
on-disk cassette format.

## Layout

```
.tracetape/
└── runs/
    └── <name>/                 # friendly run name (filesystem-safe)
        ├── manifest.json       # run metadata + outcome
        ├── events.jsonl        # append-only event log, one JSON object per line
        └── blobs/
            └── sha256:<hex>    # content-addressed payloads > 32KB
```

A run directory is the unit of record/replay/diff. `tt record NAME` writes one;
`tt replay NAME` and `tt diff A B` read them.

## `manifest.json`

```json
{
  "schema_version": "0.1",
  "run_id": "01K2A8C...",            // ULID-like, time-prefixed
  "name": "research-demo",
  "status": "completed",             // running | completed | failed
  "started_at": "2026-08-13T00:22:41+08:00",
  "duration_ms": 8421.0,
  "command": ["python", "agent.py"], // sys.argv of the recorded process
  "runtime": { "python": "3.12.4", "platform": "Linux" },
  "git": { "commit": "8fa135...", "dirty": false },   // null if not a repo
  "tracetape": { "version": "0.1.0" },
  "adapters": ["tool", "openai"],
  "outcome": { "status": "pass" }    // pass | fail | unknown
}
```

`git.commit` / `git.dirty` are recorded because the primary use of diff is
comparing behavior across code or prompt changes.

## `events.jsonl`

One JSON object per line. Two event types form a span; a third may cap a run.

### `span.start`

```json
{
  "schema_version": "0.1",
  "seq": 7,
  "event": "span.start",
  "span_id": "s7",
  "parent_span_id": "s1",        // null for top-level spans
  "kind": "tool",                // "llm" | "tool" | "run"
  "name": "search_repo",
  "timestamp_ns": 1765553200123456789,
  "input": { "query": "KV cache" },
  "match_key": "sha256:a37f..."
}
```

### `span.end`

```json
{
  "schema_version": "0.1",
  "seq": 8,
  "event": "span.end",
  "span_id": "s7",
  "timestamp_ns": 1765553200123680000,
  "output": { "files": ["src/cache.py"] },
  "duration_ms": 23.81,
  "error": null
}
```

`error`, when present:

```json
{ "type": "builtins.ValueError", "message": "kaboom" }
```

### Crash safety

A span is written as two events so that a process killed mid-call still leaves
its `span.start` on disk. On load, a span without a matching `span.end` is
returned as a **partial span** (`output`/`duration_ms`/`seq_end` are `null`).

## Blob references

Any `input` / `output` value whose JSON serialization exceeds 32KB is offloaded
to `blobs/sha256:<hex>` and replaced in the event with:

```json
{ "$blob": "sha256:ae8148...", "size": 182731 }
```

On load, blob references are transparently dereferenced, so consumers (replay,
diff) always see the full value. This keeps `events.jsonl` line-oriented and
git-diff-friendly, and enables future dedup.

## `match_key`

`sha256:<hex>` of the canonical JSON of `{"kind", "name", "input"}`, where
canonicalization sorts keys and normalizes containers (and base64-encodes bytes),
and `input` has already been **redacted**. Volatile/request-scoped fields are not
part of the body for LLM calls, so two equivalent calls always hash identically.

The match key is the replay identity: a replayed call must match the next
recorded span's `match_key` exactly.

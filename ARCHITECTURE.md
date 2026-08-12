# Architecture

TraceTape is local-first, file-first, and backend-free. Everything is a file under
`.tracetape/`. There is no server, no database, and (for the core) no runtime
dependency.

## Data flow

```
Agent code
   │  explicit instrumentation (@vcr.tool, vcr.openai)
   ▼
Runtime  ──redact──▶  canonical  ──▶  match_key (sha256)
   │                                       │
   ▼                                       ▼
span.start / span.end events  ──▶  .tracetape/runs/<name>/
   │                                 ├─ manifest.json   (git commit, env, outcome)
   │                                 ├─ events.jsonl    (append-only)
   │                                 └─ blobs/sha256:*  (>32KB payloads)
   ▼
        ┌─────────────────┬──────────────────┐
        ▼                 ▼                  ▼
   Replay (strict)   Diff (align+field)   Inspect
```

## Modules

| module | responsibility |
|---|---|
| `schema.py` | `Span`, `Event`, `Kind`/`Mode`/`Outcome` enums, `SCHEMA_VERSION` |
| `canonical.py` | stable JSON + `match_key = sha256(canonical(...))` |
| `redact.py` | recursive secret redaction (applied before hashing/storing) |
| `storage.py` | `JsonlStore`, `RunWriter`, `BlobStore`, `Run` (load/save cassettes) |
| `replay.py` | `ReplayEngine` (strict sequential matcher), `ReplayMismatch` |
| `session.py` | `VCR`, `Runtime`, `Reporter`, span lifecycle (`begin_span`/`end_span`) |
| `adapters/tool.py` | `@vcr.tool` (sync + async) |
| `adapters/openai.py` | httpx `TapeTransport` / `AsyncTapeTransport`, `wrap_openai` |
| `diff/` | `align` (LCS), `classify` (taxonomy), `report` (render + JSON) |
| `cli/` | `tt record / replay / inspect / diff / list` |

## The replay contract

For any program `P` whose nondeterministic boundaries are all TraceTape-instrumented:

> **`Replay(Record(P, x)) == P(x)`**

— identical call sequence, argument values, return values, and raised exceptions.

This is enforced by a **strict global-sequential matcher**: recorded spans form a
single ordered list; each replayed call must consume the *next* expected span and
match its `kind`, `name`, and `match_key` exactly. Any deviation raises
`ReplayMismatch` with a rendered expected-vs-actual diagnostic. There is
intentionally **no fuzzy matching**.

Precision note: the contract holds for spans whose payloads contain no
redacted-secret fields. Secrets are replaced with `"<redacted>"` at record time,
so a replay returns the redacted form for those fields (by design — replay must
never leak or require secrets).

## Modes

| mode | behavior | vcrpy analogue |
|---|---|---|
| `RECORD` | always call live, record every span | `all` |
| `REPLAY` | strict offline replay; divergences raise | `none` |
| `AUTO` (default) | record if no cassette exists, else replay | `once` |

Mode is taken from `TRACETAPE_MODE` (set by the CLI) or `VCR(mode=...)`. `AUTO`
resolves to RECORD or REPLAY once, at run start, so the runtime is always one or
the other — no per-call branching.

## Why httpx transport for the LLM adapter?

Intercepting at the httpx transport layer (rather than wrapping each SDK method)
means **both** `responses.create` and `chat.completions.create` flow through one
code path, replay short-circuits before any socket use, and the adapter depends
only on `httpx`, not on `openai`'s typed model graph. The "operation" name is
parsed from the request URL (`/v1/responses` → `responses.create`).

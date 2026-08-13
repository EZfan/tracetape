# TraceTape

> **Record agent traces once. Replay them offline. Diff behavior across runs.**

![TraceTape demo](demo/demo.gif)

TraceTape is a tiny, local-first toolkit for taming nondeterministic LLM agents.
Record the LLM/tool boundaries of a run **once**; replay it later with **zero
upstream calls** (no API key, no network); and **diff** two runs to find the
*first* behavioral divergence.

```bash
$ tt record demo -- python agent.py        # call live, capture the trace
$ tt replay demo -- python agent.py        # strict offline replay (0 calls)
$ tt diff before after                      # locate the first divergence
```

```
Agent behavior diff
────────────────────────────────────────────────────

A (v1)  commit 94be711    PASS
B (v2)  commit c71602a    FAIL

Aligned spans: 2 / 2

   1  tool  search                   =
   2  tool  read_file                ≠

FIRST OBSERVED DIVERGENCE
────────────────────────────────────────────────────

span #2
tool.read_file

A:
  input.path = 'src/cache.py'
B:
  input.path = 'src/cache_utils.py'

type:       INPUT_DIVERGENCE
downstream: 0 spans affected
outcome:    PASS -> FAIL
```

## Why?

Agent behavior is nondeterministic, and debugging a run should not require
reproducing the live world. TraceTape turns a flaky agent run into a
deterministic, offline, replayable artifact — and tells you exactly where two
runs started to disagree.

## Install

```bash
pip install tracetape              # core is zero-dependency
pip install "tracetape[openai]"    # + the OpenAI adapter (pulls `openai`)
```

Python 3.10+. The core library has **no runtime dependencies**; `openai` is an
optional extra so the LLM adapter stays isolated.

## Quick start

### CLI

```bash
tt record demo -- python examples/simple_agent.py
tt replay demo -- python examples/simple_agent.py
tt inspect demo
tt diff v1 v2 --format json
tt list
```

`record`/`replay` set `TRACETAPE_MODE` / `TRACETAPE_RUN` and run your command as
a subprocess. Your code just constructs `VCR(name)` — mode and name come from the
environment — so the **same code** runs live or offline.

### Library

```python
from tracetape import VCR

vcr = VCR("research-demo")  # mode from env (default: record-if-absent)


@vcr.tool  # instruments any sync/async function
def search(query: str) -> str:
    return real_search(query)


with vcr.run():  # record (or replay) inside this block
    result = my_agent(search)
```

### With the OpenAI SDK

```python
from openai import OpenAI
from tracetape import VCR

vcr = VCR("llm-demo")
client = vcr.openai(OpenAI())  # intercepts at the httpx transport layer
# client.responses.create(...) / client.chat.completions.create(...) are recorded/replayed
```

Replay makes **zero** upstream calls — the API key isn't even used (pass a dummy
string when replaying keyless).

## Architecture

```
                     ┌─────────────────┐
                     │   Agent Code    │
                     └────────┬────────┘
                              │  explicit instrumentation
              ┌───────────────┴───────────────┐
        ┌─────▼──────┐                 ┌──────▼─────┐
        │ @vcr.tool  │                 │ vcr.openai │  (httpx transport)
        └─────┬──────┘                 └──────┬─────┘
              └──────────────┬────────────────┘
                             ▼
                    ┌────────────────┐   redact  →  canonical  →  match_key
                    │ Span Runtime   │
                    └───────┬────────┘
                            ▼
                    ┌────────────────┐   .tracetape/runs/<name>/
                    │ Trace Store    │     manifest.json + events.jsonl + blobs/
                    └───────┬────────┘
                     ┌──────┴───────┐
                     ▼              ▼
              ┌────────────┐  ┌────────────┐
              │  Replay    │  │   Diff     │  LCS alignment → field diff
              │ (strict)   │  │            │  → first divergence
              └────────────┘  └────────────┘
```

* **One abstraction** — a `Span` (LLM or tool call), written as an append-only
  `span.start` / `span.end` event log (crash-safe).
* **One interception point for LLMs** — the httpx transport, so both
  `responses.create` and `chat.completions.create` flow through one path.
* **Strict replay** — a global-sequential matcher; any divergence raises with a
  rendered expected-vs-actual diagnostic. No fuzzy matching.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the replay contract, and
[`docs/`](docs/) for the trace-format spec and the diff algorithm.

## The replay contract

For any program `P` whose nondeterministic boundaries are all TraceTape-instrumented:

> **`Replay(Record(P, x)) == P(x)`** — same calls, same order, same args, same
> returns (or same exception). [Verified by the benchmark at 100%.](benchmark/results.md)

(Precisely: this holds for spans whose payloads contain no redacted-secret
fields. Secrets are stripped at record time by design.)

## Benchmark

`python benchmark/bench.py` — 100 synthetic traces, pure CPU:

| metric | value |
|---|---|
| replay fidelity | **100%** |
| first-divergence accuracy | **100%** |
| upstream calls (replay) | **0** |

## What TraceTape is (and isn't)

TraceTape captures **instrumented boundaries only** — LLM calls and tool calls.
It is *not* whole-process deterministic replay (no syscall/socket/scheduler
replay), so we say exactly that: *deterministic replay of instrumented agent
boundaries*.

The diff is **structural and exact**, not causal: it reports the *first observed
behavioral divergence*, never a root-cause attribution. Alignment uses classic
LCS (no embeddings, no LLM judge) — deterministic and CPU-only.

### Honest novelty

Record/replay for agents is a crowded space (vcrpy, agent-vcr variants,
LangGraph time-travel, agrepl). TraceTape's specific contribution is the
**clean composition** of three old ideas into one tiny, dependency-free tool:

1. **Pairwise structural alignment** of two independent agent trajectories (LCS
   over `(kind, name)` tokens) — existing tools align per-call, diff a schema
   contract, or fork a *single* run.
2. **Recursive field-level diff** on aligned pairs, with a small divergence
   taxonomy.
3. **First-divergence localization** with a readable terminal report.

The algorithms (LCS, JSON diff) are decades old; single-trace analyzers
(TraceSIR, FALAT, CHIEF) and replay-fidelity diffs (agrepl) already exist.
TraceTape is an **engineering/composition** contribution, not a new algorithm —
and it stays out of your way: zero-dependency core, no monkeypatching, no
backend.

## Project layout

```
src/tracetape/     core: schema, storage, canonical, redact, replay, session, fork
  adapters/        tool decorator + OpenAI httpx transport (sync + async)
  diff/            LCS align, field diff, classify, report, trajectory distance
  cli/             `tt` (record / replay / fork / inspect / diff / log / list)
tests/             80+ tests incl. the replay-contract property test + fork suite
examples/          simple_agent (tools), release_agent (LLM, offline via a stub)
benchmark/         bench.py + results.md
docs/              trace-format spec, diff algorithm, v0.2 fork spec
```

## v0.2 — Forkable Replay

> Replay the past, intervene at one boundary, then let the future unfold live.

```bash
$ tt fork demo --at 2 --replace-output fix.json -- python examples/simple_agent.py
↻ tool search                       REPLAY     # prefix replays strictly
⇄ tool read_file                    FORK       # intervention at the fork point
✓ fork created: demo_fork1
  parent: demo   prefix replayed: 1   live suffix: 1
  outcome: PASS
```

`tt fork SOURCE --at N` re-runs the agent program with a `HybridRuntime`: it
strictly **replays** spans `1..N-1`, applies an **intervention** at span `N`,
then continues **live**. The result is a new self-contained run whose lineage
points at its parent — so a recorded failure becomes a controlled what-if without
re-running the whole agent. (Motivated by *The Replay Gap*: naively swapping one
step but keeping the rest of the trajectory is invalid — the suffix must
re-execute, and here it does.)

Interventions ship as a protocol with two built-ins:
**`--replace-output`** (replace a tool's observation at the fork — needs no live
LLM, fully offline) and **`--model`** (swap the fork-point LLM model, called
live). `tt log --graph` renders the run lineage DAG; `tt diff --outcome` separates
**structural change** from **outcome regression** (a different trajectory is not
necessarily a regression).

See [`docs/v0.2-fork-spec.md`](docs/v0.2-fork-spec.md) for the state machine,
intervention/verifier protocols, lineage model, and exception boundaries.

## Status & non-goals

Done (v0.1): tool + OpenAI adapters (sync/async), JSONL trace store +
content-addressed blobs, secret redaction, strict replay + diagnostics,
structural diff, CLI, benchmark, CI.

Done (v0.2): forkable replay (`HybridRuntime`), `tt fork`, observation-replace +
model-swap interventions, run lineage DAG + `tt log --graph`, outcome diff axis,
trajectory distance, 90+ tests. Spec at `docs/v0.2-fork-spec.md`.

Done (v0.2.1): **workspace checkpoint** capture/restore (content-addressed,
dedup'd) + **isolated stateful forks** (temp workspace, never touches user's
repo); `VerificationContext(run, workspace)`; **`tt experiment`** — control ×n /
treatment ×n fresh live rollouts from the same prefix state, with Δ_success,
bootstrap 95% CI, trajectory distance (D_excess), and persistent experiment
artifacts (`.tracetape/experiments/`).

Done (v0.3): **behavioral invariants** — `PrecedenceInvariant` / `ForbiddenInvariant`
/ `MaxCallsInvariant` / `PredicateInvariant` + `tt check RUN --invariants FILE`.
Turn recorded traces into regression tests: define what your agent must always do
(search before read, never `rm_rf`, max N LLM calls), then check any run — live,
replayed, or forked.

**Deferred:** streaming, web UI, database backend, Anthropic/MCP/LangGraph
adapters, OpenTelemetry export, pytest plugin, causal/semantic analysis.

## License

MIT.

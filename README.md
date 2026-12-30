<p align="center">
  <h1 align="center">🎯 TraceTape</h1>
  <p align="center">
    <strong>Record agent traces once. Replay offline. Diff behavior. Diagnose failures.</strong>
  </p>
  <p align="center">
    Local-first execution & regression infrastructure for stochastic AI agents.
  </p>
  <p align="center">
    <a href="https://github.com/EZfan/tracetape/actions"><img src="https://github.com/EZfan/tracetape/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
    <a href="https://github.com/EZfan/tracetape/actions"><img src="https://github.com/EZfan/tracetape/actions/workflows/lint.yml/badge.svg" alt="Lint"></a>
    <a href="https://pypi.org/project/tracetape/"><img src="https://img.shields.io/pypi/v/tracetape" alt="PyPI"></a>
    <img src="https://img.shields.io/pypi/pyversions/tracetape" alt="Python">
    <img src="https://img.shields.io/pypi/l/tracetape" alt="License">
    <a href="README.zh-CN.md">中文</a>
  </p>
</p>

---

## Why?

Agent behavior is **nondeterministic**. Debugging a run shouldn't require reproducing the live world. TraceTape turns a flaky agent run into a **deterministic, offline, replayable artifact** — and tells you exactly where two runs diverged, whether a code change caused a behavioral regression, and which recorded observation was outcome-sensitive.

## Quick Start

```bash
pip install tracetape              # zero-dependency core
pip install "tracetape[openai]"    # + OpenAI adapter (streaming; httpx + httpx2)
pip install "tracetape[anthropic]" # + Anthropic adapter (messages.create + stream)
pip install "tracetape[pydantic-ai]" # + Pydantic AI Agent tool record/replay
```

```bash
# 1. Record a live run
tt record demo -- python agent.py

# 2. Replay offline (no API key, no network, 0 upstream calls)
tt replay demo -- python agent.py

# 3. Diff two runs to find the first behavioral divergence
tt diff v1 v2
```

### Zero-code LLM record/replay (`tt run`)

Point any OpenAI- or Anthropic-compatible client at a local proxy — no `VCR` or adapter changes in your app:

```bash
# First run records LLM HTTP to .tracetape/runs/demo/events.jsonl; second run replays offline
tt run demo -- python my_agent.py
tt run demo -- python my_agent.py

# Tool side-effects still need @vcr.tool or vcr.pydantic_ai(...) in code
```

`tt run` injects `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` at the proxy and writes standard `Kind.LLM` spans, so `tt inspect`, `tt diff`, and `tt regress` work unchanged.

Use `--keep-on-fail` (or `TRACETAPE_KEEP_ON_FAIL=1`) to drop successful record-mode cassettes automatically and keep disk clean; failed runs are retained and the save path is printed on stderr. `--max-runs N` (or `TRACETAPE_MAX_RUNS=N`) caps how many run directories are kept under `.tracetape/runs/` after each `tt run` / `tt proxy`. Run `tt gc --keep N` to prune oldest runs manually.

<details>
<summary>📖 Full CLI reference</summary>

```bash
tt record     NAME -- CMD           # record a live run
tt replay     NAME -- CMD           # strict offline replay
tt run        NAME [opts] -- CMD     # zero-code LLM proxy record/replay (auto mode)
tt proxy      NAME [opts]           # stand-alone proxy; prints BASE_URL lines
tt gc         --keep N [--dir PATH] # prune oldest runs (ring buffer)
tt fork       SRC --at N -- CMD     # replay prefix → intervene → live suffix
tt experiment SRC --at N -- CMD     # control ×n / treatment ×n fresh rollouts
tt inspect    NAME                  # span table for a run
tt diff       A B [--outcome]       # structural + outcome diff
tt check      RUN --invariants F    # behavioral invariant check
tt baseline   create NAME ...       # freeze a distribution baseline
tt regress    BASELINE ...          # distributional regression detection
tt log        [--graph]             # run lineage tree
tt list                              # list all runs
tt import     PATH [--name NAME]     # import external JSONL / ATIF trajectory
tt diagnose   FAIL --reference PASS # counterfactual sensitivity scan
```
</details>

## The 9-Primitive Pipeline

```
record → replay → diff → fork → experiment → check → baseline → regress → diagnose
```

Each primitive is a thin, composable layer. You can use any subset.

| Primitive | What it answers |
|---|---|
| `record` / `replay` | Can I re-run this offline, with 0 upstream calls? |
| `diff` | Where did two runs first diverge? |
| `fork` | What if I change one thing at step N — does the suffix unfold differently? |
| `experiment` | Is the difference real, or just stochastic noise? (control ×n vs treatment ×n, bootstrap CI) |
| `check` | Does this run satisfy my behavioral invariants? |
| `baseline` / `regress` | Did my agent regress across a code change? (distributional, with CI + exit codes for CI) |
| `diagnose` | Which recorded observation was outcome-sensitive? (counterfactual transplant scan) |

## How It Works

```
                     ┌─────────────────┐
                     │   Agent Code    │
                     └────────┬────────┘
                              │ explicit instrumentation
              ┌───────────────┴───────────────┐
        ┌─────▼──────┐                 ┌──────▼─────┐
        │ @vcr.tool  │                 │ vcr.openai │  (httpx transport)
        └─────┬──────┘                 └──────┬─────┘
              └──────────────┬────────────────┘
                             ▼
                    ┌────────────────┐  redact → canonical → match_key
                    │ Span Runtime   │
                    └───────┬────────┘
                            ▼
                    ┌────────────────┐  .tracetape/runs/<name>/
                    │ Trace Store    │    manifest.json + events.jsonl + blobs/
                    └───────┬────────┘
              ┌─────────────┼──────────────┐
              ▼             ▼              ▼
        ┌──────────┐  ┌──────────┐  ┌───────────┐
        │  Replay  │  │   Diff   │  │   Fork    │
        │ (strict) │  │ (LCS)    │  │ (hybrid)  │
        └──────────┘  └──────────┘  └─────┬─────┘
                                           ▼
                                    ┌─────────────┐
                                    │ Experiment  │  control/treatment
                                    │ + Diagnose  │  + bootstrap CI
                                    └─────────────┘
```

## Key Design Decisions

- **Zero-dependency core.** The library runtime has no third-party dependencies. `openai` is an optional extra.
- **Explicit instrumentation, no monkeypatching.** `@vcr.tool`, `vcr.openai(client)`, and
  `vcr.anthropic(client)` — you opt in. LLM adapters record `stream=True` SSE for offline replay.
- **File-first.** JSONL event log + content-addressed blobs. No database, no server. Git-diff friendly.
- **Strict replay.** Any divergence raises `ReplayMismatch` with a rendered expected-vs-actual diagnostic. No fuzzy matching.
- **Isolated forks.** `tt fork` restores the workspace state into a **temp directory** — your real checkout is never touched.
- **Conservative statistics.** Bootstrap CI, not p-value worship. Engineering thresholds + uncertainty estimates.

## Library API

```python
from tracetape import VCR

vcr = VCR("research-demo")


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
client = vcr.openai(OpenAI())  # intercepts at the HTTP transport layer (httpx / httpx2)

with vcr.run():
    r = client.chat.completions.create(model="gpt-4o", messages=[...])
    stream = client.chat.completions.create(model="gpt-4o", messages=[...], stream=True)
    for chunk in stream:
        ...
```

Replay makes **zero** upstream calls — the API key isn't even used.

### With Pydantic AI

```python
import asyncio
from pydantic_ai import Agent
from tracetape import VCR

vcr = VCR("agent-run")
cap = vcr.pydantic_ai(read_only_tools={"lookup_price"})

agent = Agent("openai:gpt-4o", capabilities=[cap])


async def main():
    with vcr.run():
        return await agent.run("buy a widget")


asyncio.run(main())  # replay pass: same call, zero live tool execution
```

Replay serves every tool from the cassette — read-only and side-effect tools alike run offline.

### With the Anthropic SDK

```python
from anthropic import Anthropic
from tracetape import VCR

vcr = VCR("claude-demo")
client = vcr.anthropic(Anthropic())
with vcr.run():
    msg = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=256, messages=[...])
```

## Project Layout

```
src/tracetape/
  schema.py          # Span, Event, Kind/Mode/Outcome enums
  session.py         # VCR, Runtime, Reporter
  storage.py         # JsonlStore, BlobStore, RunWriter, Run
  replay.py          # ReplayEngine, ReplayMismatch
  canonical.py       # canonical_json + match_key
  redact.py          # secret redaction
  diff/              # LCS alignment, divergence taxonomy, trajectory distance
  fork.py            # HybridRuntime + interventions (ObservationReplace, ModelSwap)
  experiment.py      # controlled experiments (control ×n / treatment ×n)
  state.py           # WorkspaceBackend (checkpoint capture/restore)
  invariant.py       # behavioral invariants (Precedence, Forbidden, MaxCalls, KeyPrecedence)
  metric.py          # BehaviorMetric, BehavioralContract, RegressionPolicy
  baseline.py        # distributional baselines + regression detection
  diagnose/          # counterfactual sensitivity scan
  cli/               # `tt` command (record/replay/fork/experiment/diff/check/baseline/regress/diagnose)
tests/               # 139 tests
examples/            # simple_agent, release_agent, stateful_agent
benchmark/           # replay fidelity + first-divergence accuracy
```

## Benchmark

`python benchmark/bench.py` — 100 synthetic traces, pure CPU:

| metric | value |
|---|---|
| replay fidelity | **100%** |
| first-divergence accuracy | **100%** |
| upstream calls (replay) | **0** |

## Honest Novelty

Record/replay for agents is a crowded space (vcrpy, agent-vcr variants, agrepl). TraceTape's contribution is the **clean composition** of:

1. **Pairwise structural alignment** of two agent trajectories (LCS over `(kind, name)` tokens)
2. **State-isolated forkable execution** (replay prefix → intervene → live suffix, workspace checkpointed)
3. **Controlled experiments** with bootstrap CI (control ×n vs treatment ×n, same prefix state)
4. **Distributional behavioral regression** (baseline + contracts + CI + exit codes)
5. **Counterfactual sensitivity diagnosis** (observation transplant scan)

The algorithms (LCS, bootstrap) are decades old. The value is in the **narrow, correct, composable** engineering — not a new algorithm.

## Status

| Version | Feature |
|---|---|
| v0.1 | record / replay / diff (70 tests) |
| v0.2 | forkable replay + hardening (90 tests) |
| v0.2.1 | workspace checkpoint + isolated forks + experiments (94 tests) |
| v0.3 | behavioral invariants + `tt check` (97 tests) |
| v0.4 | distributional regression (baselines, contracts, scoped invariants) (105 tests) |
| v0.4.2 | correctness closure (deep fingerprint, render fix, MaxValue CI) (125 tests) |
| **v0.5** | **counterfactual sensitivity diagnosis** (139 tests) |

## Pytest (CI)

```bash
pip install -e ".[dev]"
pytest --tracetape-run=ci --tracetape-mode=record --tracetape-store=.tracetape
# per-test: @pytest.mark.tracetape(name="case", mode="replay")
# fixture:  def test_agent(tracetape): ... with tracetape.run(): ...
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `pip install -e ".[dev]"` then `pytest -q`.

## License

MIT.

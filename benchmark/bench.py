#!/usr/bin/env python3
"""TraceTape micro-benchmark.

Measures four things over many synthetic agent traces:

  * **Replay fidelity**   -- does Replay(Record(P, x)) reproduce P(x) exactly?
  * **First-divergence accuracy** -- does `tt diff` localize an injected change?
  * **Runtime**           -- live (record) vs replay wall time.
  * **Cost**              -- live upstream calls vs replay upstream calls (= 0).

Pure CPU, no network, no API key. Exits non-zero if fidelity or accuracy drop
below 100%, so it can gate CI.

    python benchmark/bench.py [--traces 100]
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from random import Random

# Allow running from repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracetape import VCR, Kind  # noqa: E402
from tracetape.diff import compare  # noqa: E402
from tracetape.schema import Span  # noqa: E402
from tracetape.storage import Run  # noqa: E402

TOOL_NAMES = ["search", "read", "fetch", "compute"]
LLM_NAMES = ["responses.create", "chat.completions.create"]
QUERIES = ["cache", "index", "retry", "queue", "token", "shard"]


def _build_agent(vcr: VCR):
    @vcr.tool
    def search(q):
        return "S:" + q

    @vcr.tool
    def read(p):
        return "R:" + p

    @vcr.tool
    def fetch(u):
        return "F:" + u

    @vcr.tool
    def compute(a, b):
        return a + b

    fns = {"search": search, "read": read, "fetch": fetch, "compute": compute}

    def run(program):
        return [fns[name](*args) for name, args in program]

    return run


def _random_program(rng: Random):
    n = rng.randint(3, 8)
    prog = []
    for _ in range(n):
        name = rng.choice(TOOL_NAMES)
        if name == "compute":
            args = (rng.randint(1, 99), rng.randint(1, 99))
        elif name == "search":
            args = (rng.choice(QUERIES),)
        elif name == "read":
            args = (f"src/f{rng.randint(0, 4)}.py",)
        else:
            args = (f"http://x/{rng.randint(0, 4)}",)
        prog.append((name, args))
    return prog


def bench_fidelity(n_traces: int, seed: int, tmp: Path):
    ok = 0
    rec_total = rep_total = 0.0
    upstream_live = 0
    for i in range(n_traces):
        root = tmp / f"f{i}"
        rng = Random(seed + i)
        prog = _random_program(rng)
        v = VCR("r", mode="record", store_root=root, report=False)
        agent = _build_agent(v)
        t0 = time.perf_counter()
        with v.run():
            expected = agent(prog)
        rec_total += time.perf_counter() - t0
        upstream_live += len(prog)

        v2 = VCR("r", mode="replay", store_root=root, report=False)
        agent2 = _build_agent(v2)
        t0 = time.perf_counter()
        with v2.run():
            actual = agent2(prog)
        rep_total += time.perf_counter() - t0
        if actual == expected:
            ok += 1
    return ok, rec_total, rep_total, upstream_live


def _rand_span(rng: Random, i: int) -> Span:
    kind = Kind.TOOL if rng.random() < 0.6 else Kind.LLM
    name = rng.choice(TOOL_NAMES if kind == Kind.TOOL else LLM_NAMES)
    inp = {"q": rng.choice(QUERIES)} if rng.random() < 0.5 else {"x": rng.randint(0, 99)}
    return Span(id=f"s{i}", kind=kind, name=name, input=inp, output="ok" + str(rng.randint(0, 999)))


def _run_of(spans: list[Span]) -> Run:
    return Run(name="bench", manifest={"outcome": {"status": "pass"}}, spans=spans)


def bench_accuracy(n: int, seed: int):
    """Inject a content mutation at a known index; check diff localizes it."""
    rng = Random(seed)
    correct = 0
    for _ in range(n):
        length = rng.randint(4, 9)
        base = [_rand_span(rng, i) for i in range(length)]
        m = rng.randint(0, length - 1)
        mutated = list(base)
        # arg or output mutation (keeps the token identical -> exact alignment)
        if rng.random() < 0.5:
            mutated[m] = replace(base[m], input={"x": "__mutated__"})
        else:
            mutated[m] = replace(base[m], output="__mutated__")
        report = compare("a", _run_of(base), "b", _run_of(mutated))
        fd = report.first_divergence
        if fd is not None and fd.step_index == m:
            correct += 1
    return correct, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tmp", type=Path, default=Path(".bench-tmp"))
    args = ap.parse_args()

    args.tmp.mkdir(parents=True, exist_ok=True)
    ok, rec_t, rep_t, upstream = bench_fidelity(args.traces, args.seed, args.tmp)
    fidelity = ok / args.traces
    corr, total = bench_accuracy(args.traces, args.seed + 1)
    accuracy = corr / total

    speedup = (rec_t / rep_t) if rep_t > 0 else float("inf")
    print("TraceTape benchmark")
    print("=" * 48)
    print(f"traces:                   {args.traces}")
    print(f"replay fidelity:          {ok}/{args.traces}  ({fidelity * 100:.1f}%)")
    print(f"first-divergence accuracy:{corr}/{total}  ({accuracy * 100:.1f}%)")
    print(f"record wall time:         {rec_t * 1000:.1f} ms")
    print(f"replay wall time:         {rep_t * 1000:.1f} ms")
    print(f"replay speedup:           {speedup:.1f}x")
    print(f"upstream calls live:      {upstream}")
    print("upstream calls replay:    0  (always)")

    md = args.tmp.parent / "benchmark" / "results.md"
    if md.parent.exists():
        md.write_text(
            _md(fidelity, accuracy, rec_t, rep_t, speedup, upstream, args.traces), encoding="utf-8"
        )

    if fidelity < 1.0 or accuracy < 1.0:
        print("\nFAIL: fidelity or accuracy below 100%", file=sys.stderr)
        return 1
    print("\nOK")
    return 0


def _md(fidelity, accuracy, rec_t, rep_t, speedup, upstream, traces):
    return f"""# TraceTape benchmark

Synthetic {traces}-trace run (pure CPU, no network, no API key).

| metric                    | value |
|---------------------------|-------|
| replay fidelity           | {fidelity * 100:.1f}% |
| first-divergence accuracy | {accuracy * 100:.1f}% |
| record wall time          | {rec_t * 1000:.1f} ms |
| replay wall time          | {rep_t * 1000:.1f} ms |
| replay speedup            | {speedup:.1f}x |
| upstream calls (live)     | {upstream} |
| upstream calls (replay)   | 0 |

## Method

* **Replay fidelity**: generate a random tool-only program, record it, then
  replay and assert the agent's output list is byte-identical to the live run.
  Expected 100% (the replay contract).
* **First-divergence accuracy**: take a random span sequence, mutate *one* span's
  input or output in place (token unchanged -> exact LCS alignment), and check
  `compare(...).first_divergence.step_index` equals the mutated index. Expected 100%.
* **Cost**: replay never calls a live boundary, so upstream calls are always 0.
"""


if __name__ == "__main__":
    sys.exit(main())

"""``tt`` — the TraceTape CLI.

The CLI is a thin wrapper: ``record``/``replay`` set ``TRACETAPE_MODE`` and
``TRACETAPE_RUN`` in the environment, then spawn your command as a subprocess.
Your program constructs ``VCR(name)`` (mode + name come from the env), so the
same code runs live under ``record`` and offline under ``replay``.

    tt record demo -- python agent.py
    tt replay demo -- python agent.py
    tt inspect demo
    tt diff before after        # (behavioral diff — see diff engine)
    tt list
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from .. import __version__
from ..schema import Kind
from ..storage import JsonlStore, _safe_name

HELP = """\
TraceTape — record agent traces once, replay offline, diff behavior.

usage:
  tt record  NAME -- CMD [args...]     record a live run
  tt replay  NAME -- CMD [args...]     strict offline replay (0 upstream calls)
  tt fork    SOURCE --at N [opts] -- CMD [args...]   v0.2: replay prefix, intervene, live suffix
  tt inspect NAME                      show the span table for a run
  tt diff    A B [--outcome]           structural (+outcome) diff of two runs
  tt log     [--graph]                 list runs / show the run lineage tree
  tt list                              list recorded runs
  tt --version

examples:
  tt record demo -- python agent.py
  tt replay demo -- python agent.py
  tt fork demo --at 4 --replace-output fix.json -- python agent.py
  tt diff v1 v2
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        sys.stdout.write(HELP)
        return 0
    if argv[0] in ("-v", "--version", "version"):
        print(f"tracetape {__version__}")
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd == "record":
        return _cmd_record(rest)
    if cmd == "replay":
        return _cmd_replay(rest)
    if cmd == "fork":
        return _cmd_fork(rest)
    if cmd == "inspect":
        return _cmd_inspect(rest)
    if cmd == "log":
        return _cmd_log(rest)
    if cmd == "list":
        return _cmd_list(rest)
    if cmd == "diff":
        return _cmd_diff(rest)
    sys.stderr.write(f"tt: unknown command {cmd!r}\n\n")
    sys.stdout.write(HELP)
    return 2


def _split_name_cmd(rest: list[str]) -> tuple[str, list[str]]:
    if not rest:
        raise SystemExit("tt: missing run NAME")
    name = rest[0]
    tail = rest[1:]
    if tail and tail[0] == "--":
        cmd = tail[1:]
    else:
        cmd = tail
    return name, list(cmd)


def _load_summary(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _run_with_env(env: dict, cmd: list[str]) -> tuple[int, dict | None]:
    if not cmd:
        raise SystemExit("tt: no command given (use -- CMD ...)")
    fd, summary_path = tempfile.mkstemp(suffix=".json", prefix="tracetape_")
    os.close(fd)
    env["TRACETAPE_SUMMARY_FILE"] = summary_path
    try:
        proc = subprocess.run(cmd, env=env)
        return proc.returncode, _load_summary(summary_path)
    finally:
        try:
            os.unlink(summary_path)
        except OSError:
            pass


def _run_with_mode(mode: str, name: str, cmd: list[str]) -> tuple[int, dict | None]:
    if not cmd:
        raise SystemExit(f"tt {mode}: no command given (use: tt {mode} {name} -- CMD ...)")
    env = os.environ.copy()
    env["TRACETAPE_MODE"] = mode
    env["TRACETAPE_RUN"] = name
    return _run_with_env(env, cmd)


def _cmd_record(rest: list[str]) -> int:
    name, cmd = _split_name_cmd(rest)
    print(f"TraceTape record \u2192 {name}")
    rc, s = _run_with_mode("record", name, cmd)
    s = s or {}
    mark = "\u2713" if s.get("ok") else "\u2717"
    print(
        f"{mark} recorded {s.get('span_count', 0)} span(s)  ->  .tracetape/runs/{_safe_name(name)}"
    )
    return rc


def _cmd_replay(rest: list[str]) -> int:
    name, cmd = _split_name_cmd(rest)
    print(f"TraceTape replay \u2192 {name}")
    rc, s = _run_with_mode("replay", name, cmd)
    s = s or {}
    matched = s.get("matched", 0)
    total = s.get("total", 0)
    upstream = s.get("upstream_calls", 0)
    ok = bool(s.get("ok")) and rc == 0
    mark = "\u2713" if ok else "\u2717"
    print(f"{mark} {matched}/{total} interactions matched")
    print(f"  upstream calls: {upstream}")
    print(f"  {'PASS' if ok else 'FAIL'}")
    return rc


def _cmd_inspect(rest: list[str]) -> int:
    if not rest:
        raise SystemExit("tt inspect NAME")
    name = rest[0]
    store = JsonlStore(".tracetape")
    try:
        run = store.load(name)
    except FileNotFoundError:
        sys.stderr.write(f"tt: no run named {name!r}\n")
        return 1
    git = run.manifest.get("git") or {}
    print(f"Run: {name}")
    if git.get("commit"):
        dirty = " (dirty)" if git.get("dirty") else ""
        print(f"Commit: {git['commit'][:7]}{dirty}")
    print(f"Status: {run.outcome.upper()}")
    print()
    print(f" {'#':>2}   {'Type':<5} {'Name':<22} {'Duration':>10}")
    print("\u2500" * 48)
    n_llm = n_tool = 0
    total_ms = 0.0
    for i, sp in enumerate(run.spans, 1):
        dur = f"{sp.duration_ms:.0f} ms" if sp.duration_ms is not None else "-"
        print(f" {i:>2}   {sp.kind.value:<5} {sp.name[:22]:<22} {dur:>10}")
        if sp.kind == Kind.LLM:
            n_llm += 1
        elif sp.kind == Kind.TOOL:
            n_tool += 1
        if sp.duration_ms:
            total_ms += sp.duration_ms
    print()
    print(f"LLM calls:       {n_llm}")
    print(f"Tool calls:      {n_tool}")
    print(f"Total duration:  {total_ms / 1000:.2f} s")
    return 0


def _cmd_list(rest: list[str]) -> int:
    store = JsonlStore(".tracetape")
    runs = store.list_runs()
    if not runs:
        print("(no runs in .tracetape/runs/)")
        return 0
    for n in runs:
        try:
            r = store.load(n)
            dur = r.manifest.get("duration_ms")
            durs = f"{dur:.0f} ms" if isinstance(dur, (int, float)) else "-"
            print(f"  {n:<24} {r.outcome:<6} {len(r.spans)} spans  {durs}")
        except Exception as e:  # noqa: BLE001
            print(f"  {n:<24} (unreadable: {e})")
    return 0


def _next_fork_name(store: JsonlStore, source: str) -> str:
    existing = set(store.list_runs())
    k = 1
    while f"{source}_fork{k}" in existing:
        k += 1
    return f"{source}_fork{k}"


def _cmd_fork(rest: list[str]) -> int:
    source = None
    at = None
    model = None
    replace = None
    name = None
    if "--" in rest:
        idx = rest.index("--")
        opts, cmd = rest[:idx], rest[idx + 1 :]
    else:
        opts, cmd = rest, []
    i = 0
    while i < len(opts):
        a = opts[i]
        if a == "--at":
            at = int(opts[i + 1])
            i += 2
        elif a == "--model":
            model = opts[i + 1]
            i += 2
        elif a == "--replace-output":
            replace = opts[i + 1]
            i += 2
        elif a == "--name":
            name = opts[i + 1]
            i += 2
        elif source is None:
            source = a
            i += 1
        else:
            i += 1
    if not source:
        raise SystemExit("tt fork: missing SOURCE run")
    if at is None:
        raise SystemExit("tt fork: --at N is required")
    if not cmd:
        raise SystemExit("tt fork: no command (use: tt fork SOURCE --at N ... -- CMD ...)")
    if model and replace:
        raise SystemExit("tt fork: --model and --replace-output are mutually exclusive")

    store = JsonlStore(".tracetape")
    fork_name = name or _next_fork_name(store, source)
    env = os.environ.copy()
    env["TRACETAPE_MODE"] = "fork"
    env["TRACETAPE_RUN"] = fork_name
    env["TRACETAPE_FORK_SOURCE"] = source
    env["TRACETAPE_FORK_AT"] = str(at)
    if model:
        env["TRACETAPE_FORK_MODEL"] = model
    if replace:
        env["TRACETAPE_FORK_REPLACE_OUTPUT"] = replace

    interv = "model swap -> " + model if model else ("observation replace" if replace else "none")
    print(f"TraceTape fork {source} --at {at}  [{interv}]")
    rc, summary = _run_with_env(env, cmd)
    summary = summary or {}
    mark = "\u2713" if summary.get("ok") and rc == 0 else "\u2717"
    print(f"{mark} fork created: {fork_name}")
    print(f"  parent: {source}")
    print(
        f"  prefix replayed: {summary.get('matched', 0)}   live suffix: {summary.get('span_count', 0)}"
    )
    print(f"  outcome: {summary.get('outcome', '?').upper()}")
    return rc


def _cmd_log(rest: list[str]) -> int:
    store = JsonlStore(".tracetape")
    names = store.list_runs()
    if not names:
        print("(no runs in .tracetape/runs/)")
        return 0
    runs = {}
    for n in names:
        try:
            runs[n] = store.load(n)
        except Exception:  # noqa: BLE001
            continue
    children: dict[str, list[str]] = {}
    roots = []
    for n, r in runs.items():
        p = r.parent_name
        if p and p in runs:
            children.setdefault(p, []).append(n)
        else:
            roots.append(n)

    if "--graph" not in rest:
        for n in sorted(runs):
            r = runs[n]
            tag = f"  (fork of {r.parent_name})" if r.is_fork else ""
            print(f"  {n:<24} {r.outcome:<6}{tag}")
        return 0

    def render(node: str, prefix: str, last: bool, is_root: bool) -> None:
        r = runs[node]
        branch = "" if is_root else ("\u2514\u2500\u2500 " if last else "\u251c\u2500\u2500 ")
        interv = ""
        if r.is_fork and r.intervention:
            interv = f"  [{r.intervention.get('type', '?')}]"
        print(f"{prefix}{branch}\u25cf {node}  {r.outcome.upper()}{interv}")
        child_prefix = prefix + ("    " if (last or is_root) else "\u2502   ")
        ch = sorted(children.get(node, []))
        for i, c in enumerate(ch):
            render(c, child_prefix, i == len(ch) - 1, False)

    for r0 in sorted(roots):
        render(r0, "", True, True)
    return 0


def _cmd_diff(rest: list[str]) -> int:
    # Diff engine lives in its own module; imported lazily so the core CLI works
    # even if the (heavier) diff rendering path isn't needed.
    from .diff import run_diff_cli

    return run_diff_cli(rest)


if __name__ == "__main__":
    sys.exit(main())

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
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .. import __version__
from ..schema import Kind
from ..storage import BlobStore, JsonlStore, _safe_name, prune_runs

HELP = """\
TraceTape — record agent traces once, replay offline, diff behavior.

usage:
  tt record     NAME -- CMD [args...]     record a live run
  tt replay     NAME -- CMD [args...]     strict offline replay (0 upstream calls)
  tt run        NAME [opts] -- CMD        LLM proxy: record/replay via OPENAI_BASE_URL (zero code)
  tt proxy      NAME [opts]               stand-alone LLM proxy (print env URLs, serve until signal)
  tt gc         --keep N [--dir .tracetape]   prune oldest runs (ring buffer)
  tt fork       SOURCE --at N [opts] -- CMD [args...]   replay prefix, intervene, live suffix
  tt experiment SOURCE --at N [opts] --control N --treatment N -- CMD [args...]
  tt inspect    NAME                      show the span table for a run
  tt diff       A B [--outcome]           structural (+outcome) diff of two runs
  tt check      RUN [--invariants FILE]   check behavioral invariants
  tt baseline   create|show ...           distributional baselines
  tt regress    BASELINE ...              regression vs baseline (CI-friendly)
  tt diagnose   FAIL --reference PASS     counterfactual sensitivity scan
  tt import     NAME --from atif|jsonl P   import an external trajectory
  tt log        [--graph]                 list runs / show the run lineage tree
  tt list                                 list recorded runs
  tt --version

Imported runs support inspect/diff/check/baseline/regress/diagnose. Strict offline
replay requires a natively recorded cassette (match keys + redaction semantics).

examples:
  tt record demo -- python agent.py
  tt replay demo -- python agent.py
  tt fork demo --at 4 --replace-output fix.json -- python agent.py
  tt diff v1 v2
  tt run demo --keep-on-fail --max-runs 5 -- python agent.py
  tt gc --keep 10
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
    if cmd == "experiment":
        return _cmd_experiment(rest)
    if cmd == "inspect":
        return _cmd_inspect(rest)
    if cmd == "log":
        return _cmd_log(rest)
    if cmd == "list":
        return _cmd_list(rest)
    if cmd == "diff":
        return _cmd_diff(rest)
    if cmd == "check":
        return _cmd_check(rest)
    if cmd == "baseline":
        return _cmd_baseline(rest)
    if cmd == "regress":
        return _cmd_regress(rest)
    if cmd == "diagnose":
        return _cmd_diagnose(rest)
    if cmd == "import":
        return _cmd_import(rest)
    if cmd == "run":
        return _cmd_run(rest)
    if cmd == "proxy":
        return _cmd_proxy(rest)
    if cmd == "gc":
        return _cmd_gc(rest)
    sys.stderr.write(f"tt: unknown command {cmd!r}\n\n")
    sys.stdout.write(HELP)
    return 2


def _parse_proxy_opts(rest: list[str]) -> tuple[str, list[str], list[str]]:
    """Parse ``NAME [proxy flags] -- CMD`` into ``(name, opts_before_dash, cmd)``."""
    if not rest:
        raise SystemExit("tt: missing run NAME")
    name = rest[0]
    opts: list[str] = []
    cmd: list[str] = []
    i = 1
    while i < len(rest):
        if rest[i] == "--":
            cmd = rest[i + 1 :]
            break
        opts.append(rest[i])
        i += 1
    return name, opts, list(cmd)


def _env_truthy(key: str) -> bool:
    v = os.environ.get(key)
    return v is not None and v.strip().lower() in ("1", "true", "yes", "on")


def _upstream_from_env(env_key: str, default: str) -> str:
    """Inherit *env_key* when set, unless it points at an active TraceTape proxy."""
    raw = os.environ.get(env_key)
    if not raw or not str(raw).strip():
        return default
    url = str(raw).strip().rstrip("/")
    proxy = (os.environ.get("TRACETAPE_PROXY_URL") or "").strip().rstrip("/")
    if proxy and (url == proxy or url == f"{proxy}/v1" or url.startswith(f"{proxy}/")):
        return default
    return url


def _proxy_kwargs(opts: list[str]) -> dict:
    mode = "auto"
    store_dir = ".tracetape"
    host = "127.0.0.1"
    port = 0
    openai_upstream = "https://api.openai.com"
    anthropic_upstream = "https://api.anthropic.com"
    keep_on_fail = False
    max_runs: int | None = None
    keep_on_fail_flag = False
    max_runs_flag = False
    openai_upstream_flag = False
    anthropic_upstream_flag = False
    i = 0
    while i < len(opts):
        a = opts[i]
        if a == "--mode" and i + 1 < len(opts):
            mode = opts[i + 1]
            i += 2
        elif a == "--dir" and i + 1 < len(opts):
            store_dir = opts[i + 1]
            i += 2
        elif a == "--host" and i + 1 < len(opts):
            host = opts[i + 1]
            i += 2
        elif a == "--port" and i + 1 < len(opts):
            port = int(opts[i + 1])
            i += 2
        elif a == "--openai-upstream" and i + 1 < len(opts):
            openai_upstream = opts[i + 1]
            openai_upstream_flag = True
            i += 2
        elif a == "--anthropic-upstream" and i + 1 < len(opts):
            anthropic_upstream = opts[i + 1]
            anthropic_upstream_flag = True
            i += 2
        elif a == "--keep-on-fail":
            keep_on_fail = True
            keep_on_fail_flag = True
            i += 1
        elif a == "--max-runs" and i + 1 < len(opts):
            max_runs = int(opts[i + 1])
            if max_runs < 1:
                raise SystemExit("tt: --max-runs must be >= 1")
            max_runs_flag = True
            i += 2
        else:
            i += 1
    if not openai_upstream_flag:
        openai_upstream = _upstream_from_env("OPENAI_BASE_URL", "https://api.openai.com")
    if not anthropic_upstream_flag:
        anthropic_upstream = _upstream_from_env("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    if mode not in ("auto", "record", "replay"):
        raise SystemExit(f"tt: invalid --mode {mode!r} (use auto, record, or replay)")
    if not keep_on_fail_flag:
        keep_on_fail = _env_truthy("TRACETAPE_KEEP_ON_FAIL")
    if not max_runs_flag:
        env_mr = os.environ.get("TRACETAPE_MAX_RUNS")
        if env_mr:
            max_runs = int(env_mr)
            if max_runs < 1:
                raise SystemExit("tt: TRACETAPE_MAX_RUNS must be >= 1")
    return {
        "mode": mode,
        "store_dir": store_dir,
        "host": host,
        "port": port,
        "openai_upstream": openai_upstream,
        "anthropic_upstream": anthropic_upstream,
        "keep_on_fail": keep_on_fail,
        "max_runs": max_runs,
    }


def _apply_run_retention(
    *,
    store: JsonlStore,
    run_name: str,
    effective_mode: str,
    child_rc: int,
    session_ok: bool,
    keep_on_fail: bool,
    max_runs: int | None,
) -> None:
    rd = store.run_dir(run_name)
    exclude = frozenset({_safe_name(run_name)})

    if keep_on_fail and effective_mode == "record":
        success = child_rc == 0 and session_ok
        if success and rd.exists():
            shutil.rmtree(rd)
        elif not success and rd.exists():
            sys.stderr.write(f"tt: kept failed run at {rd.resolve()}\n")

    if max_runs is not None:
        prune_runs(store.root, max_runs, exclude=exclude)


def _cmd_run(rest: list[str]) -> int:
    from ..proxy.server import resolve_mode, start_proxy_server
    from ..storage import JsonlStore

    name, opts, cmd = _parse_proxy_opts(rest)
    if not cmd:
        raise SystemExit("tt run: no command given (use: tt run NAME [opts] -- CMD ...)")
    kw = _proxy_kwargs(opts)
    store = JsonlStore(kw["store_dir"])
    effective = resolve_mode(kw["mode"], store, name)
    session_kw = {
        "store": store,
        "run_name": name,
        "mode": effective,
        "openai_upstream": kw["openai_upstream"],
        "anthropic_upstream": kw["anthropic_upstream"],
    }
    from ..proxy.server import ProxySession

    session = ProxySession(**session_kw)
    server = start_proxy_server(session, host=kw["host"], port=kw["port"])
    host_out, port_out = server.server_address
    base = f"http://{host_out}:{port_out}"

    env = os.environ.copy()
    env["TRACETAPE_PROXY_URL"] = base
    env["OPENAI_BASE_URL"] = f"{base}/v1"
    env["ANTHROPIC_BASE_URL"] = base
    env["TRACETAPE_RUN"] = name
    env["TRACETAPE_MODE"] = effective
    if effective == "replay":
        env.setdefault("OPENAI_API_KEY", "tt-replay")
        env.setdefault("ANTHROPIC_API_KEY", "tt-replay")

    rc = 1
    session_ok = True
    try:
        proc = subprocess.run(cmd, env=env)
        rc = proc.returncode
    finally:
        server.shutdown()
        session.finalize(outcome_ok=rc == 0)
        session_ok = session.finalize_replay_completeness()
        _apply_run_retention(
            store=store,
            run_name=name,
            effective_mode=effective,
            child_rc=rc,
            session_ok=session_ok,
            keep_on_fail=kw["keep_on_fail"],
            max_runs=kw["max_runs"],
        )

    if session.replay_miss:
        return rc if rc != 0 else 1
    return rc


def _cmd_proxy(rest: list[str]) -> int:
    from ..proxy.server import ProxySession, resolve_mode, serve_proxy
    from ..storage import JsonlStore

    name, opts, _cmd = _parse_proxy_opts(rest)
    if _cmd:
        raise SystemExit("tt proxy: unexpected command after -- (proxy has no subprocess)")
    kw = _proxy_kwargs(opts)
    store = JsonlStore(kw["store_dir"])
    effective = resolve_mode(kw["mode"], store, name)
    session = ProxySession(
        store=store,
        run_name=name,
        mode=effective,
        openai_upstream=kw["openai_upstream"],
        anthropic_upstream=kw["anthropic_upstream"],
    )
    rc = serve_proxy(session, host=kw["host"], port=kw["port"])
    if kw["max_runs"] is not None:
        prune_runs(store.root, kw["max_runs"], exclude=frozenset({_safe_name(name)}))
    return rc


def _cmd_gc(rest: list[str]) -> int:
    keep: int | None = None
    store_dir = ".tracetape"
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--keep" and i + 1 < len(rest):
            keep = int(rest[i + 1])
            if keep < 1:
                raise SystemExit("tt gc: --keep must be >= 1")
            i += 2
        elif a == "--dir" and i + 1 < len(rest):
            store_dir = rest[i + 1]
            i += 2
        else:
            i += 1
    if keep is None:
        raise SystemExit("tt gc: --keep N is required")
    removed = prune_runs(store_dir, keep)
    print(f"removed {removed} run(s)")
    return 0


def _split_name_cmd(rest: list[str]) -> tuple[str, str | None, list[str]]:
    """Split 'NAME [--workspace P] -- CMD ...' into (name, workspace, cmd)."""
    if not rest:
        raise SystemExit("tt: missing run NAME")
    name = rest[0]
    workspace = None
    cmd: list[str] = []
    i = 1
    while i < len(rest):
        a = rest[i]
        if a == "--":
            cmd = rest[i + 1 :]
            break
        if a == "--workspace":
            workspace = rest[i + 1]
            i += 2
            continue
        i += 1  # ignore unknown pre-command tokens
    return name, workspace, list(cmd)


def _load_summary(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _run_with_env(env: dict, cmd: list[str], *, cwd: str | None = None) -> tuple[int, dict | None]:
    if not cmd:
        raise SystemExit("tt: no command given (use -- CMD ...)")
    fd, summary_path = tempfile.mkstemp(suffix=".json", prefix="tracetape_")
    os.close(fd)
    env["TRACETAPE_SUMMARY_FILE"] = summary_path
    try:
        proc = subprocess.run(cmd, env=env, cwd=cwd)
        return proc.returncode, _load_summary(summary_path)
    finally:
        try:
            os.unlink(summary_path)
        except OSError:
            pass


def _run_with_mode(
    mode: str, name: str, cmd: list[str], *, workspace: str | None = None
) -> tuple[int, dict | None]:
    if not cmd:
        raise SystemExit(f"tt {mode}: no command given (use: tt {mode} {name} -- CMD ...)")
    env = os.environ.copy()
    env["TRACETAPE_MODE"] = mode
    env["TRACETAPE_RUN"] = name
    if workspace:
        env["TRACETAPE_WORKSPACE"] = workspace
    return _run_with_env(env, cmd)


def _cmd_record(rest: list[str]) -> int:
    name, workspace, cmd = _split_name_cmd(rest)
    print(f"TraceTape record \u2192 {name}")
    rc, s = _run_with_mode("record", name, cmd, workspace=workspace)
    s = s or {}
    mark = "\u2713" if s.get("ok") else "\u2717"
    print(
        f"{mark} recorded {s.get('span_count', 0)} span(s)  ->  .tracetape/runs/{_safe_name(name)}"
    )
    return rc


def _cmd_replay(rest: list[str]) -> int:
    name, _workspace, cmd = _split_name_cmd(rest)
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


def _run_blobs(store: JsonlStore, name: str) -> BlobStore:
    return BlobStore(store.run_dir(name) / "blobs")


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
    # forward the per-replica seed (set by the experiment runner) so stochastic
    # agents see the same seed in CLI forks as in the experiment orchestrator
    env.setdefault("TRACETAPE_REPLICA", os.environ.get("TRACETAPE_REPLICA", "0"))
    # Isolated, stateful fork: if the source was recorded with a workspace,
    # restore the boundary state into a temp workspace and run the agent there
    # (cwd=temp) so the fork never touches the user's real checkout. The fork's
    # own cassette still goes to the real store via an absolute TRACETAPE_STORE_ROOT.
    cwd = None
    try:
        source_run = store.load(source)
    except FileNotFoundError as e:
        sys.stderr.write(f"tt fork: {e}\n")
        return 1
    from ..fork import boundary_state

    boundary = boundary_state(source_run, at)
    if boundary is not None:
        from ..state import WorkspaceBackend

        blobs = _run_blobs(store, source)
        workdir = tempfile.mkdtemp(prefix="tracetape_ws_")
        WorkspaceBackend(workdir, blobs).restore(boundary, Path(workdir))
        env["TRACETAPE_STORE_ROOT"] = str(Path(".tracetape").resolve())
        # forward the experiment runner's replica seed so stochastic agents vary
        env["TRACETAPE_REPLICA"] = env.get("TRACETAPE_REPLICA", "0")
        cwd = workdir

    if model:
        env["TRACETAPE_FORK_MODEL"] = model
    if replace:
        env["TRACETAPE_FORK_REPLACE_OUTPUT"] = replace

    interv = "model swap -> " + model if model else ("observation replace" if replace else "none")
    isolated = "  (isolated workspace)" if cwd else ""
    print(f"TraceTape fork {source} --at {at}  [{interv}]{isolated}")
    rc, summary = _run_with_env(env, cmd, cwd=cwd)
    summary = summary or {}
    mark = "\u2713" if summary.get("ok") and rc == 0 else "\u2717"
    print(f"{mark} fork created: {fork_name}")
    print(f"  parent: {source}")
    print(
        f"  prefix replayed: {summary.get('matched', 0)}   live suffix: {summary.get('span_count', 0)}"
    )
    print(f"  outcome: {summary.get('outcome', '?').upper()}")
    return rc


def _cmd_experiment(rest: list[str]) -> int:
    source = at = None
    model = replace = name = verify = None
    n_control = n_treatment = 5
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
        elif a == "--control":
            n_control = int(opts[i + 1])
            i += 2
        elif a == "--treatment":
            n_treatment = int(opts[i + 1])
            i += 2
        elif a == "--verify":
            verify = opts[i + 1]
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
        raise SystemExit("tt experiment: missing SOURCE run")
    if at is None:
        raise SystemExit("tt experiment: --at N is required")
    if not cmd:
        raise SystemExit("tt experiment: missing agent command (use -- CMD ...)")
    if model and replace:
        raise SystemExit("tt experiment: --model and --replace-output are mutually exclusive")

    from ..experiment import render_text, run_experiment
    from ..verifier import CommandVerifier

    intervention_env: dict = {}
    intervention_desc: dict | None = None
    if model:
        intervention_env["TRACETAPE_FORK_MODEL"] = model
        intervention_desc = {"type": "model_swap", "detail": {"model": model}}
    elif replace:
        intervention_env["TRACETAPE_FORK_REPLACE_OUTPUT"] = replace
        intervention_desc = {"type": "observation_replace", "detail": {"file": replace}}

    verifier = CommandVerifier(command=shlex.split(verify)) if verify else None
    store_root = str(Path(".tracetape").resolve())

    store = JsonlStore(".tracetape")
    result = run_experiment(
        store,
        source,
        at,
        cmd,
        n_control=n_control,
        n_treatment=n_treatment,
        intervention_env=intervention_env,
        intervention_desc=intervention_desc,
        verifier=verifier,
        name=name,
        store_root=store_root,
    )
    print(render_text(result), end="")
    return 0 if (result.control and result.treatment) else 1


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
    from .diff import run_diff_cli

    return run_diff_cli(rest)


def _cmd_check(rest: list[str]) -> int:
    """Check a run against behavioral invariants."""
    import importlib.util

    from ..invariant import check_all

    run_name = None
    inv_file = None
    for a in rest:
        if a == "--invariants":
            idx = rest.index(a) + 1
            inv_file = rest[idx] if idx < len(rest) else None
        elif a not in ("--invariants",) and run_name is None:
            run_name = a
    if not run_name:
        raise SystemExit("tt check: needs a run name (tt check RUN [--invariants FILE])")

    store = JsonlStore(".tracetape")
    try:
        run = store.load(run_name)
    except FileNotFoundError as e:
        sys.stderr.write(f"tt check: {e}\n")
        return 1

    if inv_file:
        spec = importlib.util.spec_from_file_location("invariants", inv_file)
        if spec is None or spec.loader is None:
            sys.stderr.write(f"tt check: cannot load {inv_file}\n")
            return 1
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        invariants = getattr(mod, "INVARIANTS", [])
    else:
        invariants = []

    if not invariants:
        print(f"(no invariants defined for {run_name})")
        return 0

    results = check_all(run, invariants)
    print(f"Checking {run_name} against {len(results)} invariant(s)")
    print("\u2500" * 48)
    all_ok = True
    for r in results:
        mark = "\u2713" if r.passed else "\u2717"
        print(f"  {mark} {r.name}")
        if not r.passed:
            print(f"      {r.detail}")
            all_ok = False
    print()
    print("ALL PASS" if all_ok else "INVARIANT VIOLATION(S)")
    return 0 if all_ok else 1


def _load_contracts(path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("contracts", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"tt: cannot load contracts from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "CONTRACTS", [])


def _cmd_baseline(rest: list[str]) -> int:
    import json as _json

    sub = rest[0] if rest else ""
    if sub == "create":
        name = None
        contracts_file = None
        force = False
        run_names: list[str] = []
        i = 1
        while i < len(rest):
            a = rest[i]
            if a == "--contracts":
                contracts_file = rest[i + 1]
                i += 2
            elif a == "--force":
                force = True
                i += 1
            elif name is None:
                name = a
                i += 1
            else:
                run_names.append(a)
                i += 1
        if not name:
            raise SystemExit("tt baseline create NAME --contracts FILE run1 run2 ...")
        if not contracts_file:
            raise SystemExit("tt baseline create: --contracts FILE is required")
        if not run_names:
            raise SystemExit("tt baseline create: at least one run is required")
        contracts = _load_contracts(contracts_file)
        from ..baseline import create_baseline

        try:
            d = create_baseline(JsonlStore(".tracetape"), name, run_names, contracts, force=force)
        except (FileExistsError, ValueError) as e:
            sys.stderr.write(f"tt baseline: {e}\n")
            return 2
        print(f"baseline created: {name} ({len(run_names)} runs, {len(contracts)} contracts)")
        print(f"  {d / 'metrics.json'}")
        return 0

    if sub == "show":
        name = rest[1] if len(rest) > 1 else None
        if not name:
            raise SystemExit("tt baseline show NAME")
        bpath = Path(".tracetape") / "baselines" / name / "metrics.json"
        if not bpath.exists():
            sys.stderr.write(f"tt baseline: no baseline named {name!r}\n")
            return 2
        data = _json.loads(bpath.read_text(encoding="utf-8"))
        print(f"Baseline: {data['name']}")
        print(f"Runs: {data['n']}   Created: {data.get('created_at', '?')[:10]}")
        print()
        print(f"{'CONTRACT':<28} {'SUMMARY':>10}")
        print("\u2500" * 40)
        for c in data["contracts"]:
            if c["id"] == "__outcome__":
                continue
            v = c["mean"]
            kind = c.get("kind", "scalar")
            s = (
                f"{v * 100:.1f}%"
                if kind == "rate"
                else f"{v:.0f}"
                if kind == "count"
                else f"{v:.2f}"
            )
            print(f"{c['id']:<28} {s:>10}")
        # outcome
        oc = next((c for c in data["contracts"] if c["id"] == "__outcome__"), None)
        if oc:
            print(f"{'outcome':<28} {oc['mean'] * 100:>9.1f}%")
        return 0

    raise SystemExit("tt baseline: subcommand required (create | show)")


def _cmd_regress(rest: list[str]) -> int:
    name = None
    contracts_file = None
    fail_on = "regression"
    fmt = "text"
    run_names: list[str] = []
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--contracts":
            contracts_file = rest[i + 1]
            i += 2
        elif a == "--fail-on":
            fail_on = rest[i + 1]
            i += 2
        elif a == "--format":
            fmt = rest[i + 1]
            i += 2
        elif name is None:
            name = a
            i += 1
        else:
            run_names.append(a)
            i += 1
    if not name:
        raise SystemExit("tt regress BASELINE --contracts FILE run1 run2 ...")
    if not contracts_file:
        raise SystemExit("tt regress: --contracts FILE is required")
    if not run_names:
        raise SystemExit("tt regress: at least one candidate run is required")
    contracts = _load_contracts(contracts_file)
    from ..baseline import exit_code, regress, render_text

    try:
        report = regress(JsonlStore(".tracetape"), name, run_names, contracts)
    except (FileNotFoundError, ValueError) as e:
        sys.stderr.write(f"tt regress: {e}\n")
        return 2

    if fmt == "json":
        import json as _json

        print(
            _json.dumps(
                {
                    "baseline": report.baseline_name,
                    "n_baseline": report.n_baseline,
                    "n_candidate": report.n_candidate,
                    "contracts": [
                        {
                            "id": c.id,
                            "status": c.status,
                            "delta": c.delta,
                            "ci": [c.ci_low, c.ci_high],
                            "fingerprint_match": c.fingerprint_match,
                        }
                        for c in report.contracts
                    ],
                    "outcome_delta": report.outcome_delta,
                    "outcome_ci": list(report.outcome_ci),
                },
                indent=2,
            )
        )
    else:
        print(render_text(report), end="")

    return exit_code(report, fail_on=fail_on)


def _cmd_diagnose(rest: list[str]) -> int:
    failure = None
    reference = None
    budget = 30
    top_k = 3
    fmt = "text"
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--reference" and i + 1 < len(rest):
            reference = rest[i + 1]
            i += 2
        elif a == "--budget" and i + 1 < len(rest):
            budget = int(rest[i + 1])
            i += 2
        elif a == "--top-k" and i + 1 < len(rest):
            top_k = int(rest[i + 1])
            i += 2
        elif a == "--format" and i + 1 < len(rest):
            fmt = rest[i + 1]
            i += 2
        elif failure is None:
            failure = a
            i += 1
        else:
            i += 1
    if not failure or not reference:
        raise SystemExit("tt diagnose: usage tt diagnose FAIL --reference PASS")

    from ..diagnose import render, run_diagnosis

    store = JsonlStore(".tracetape")
    try:
        result = run_diagnosis(
            store,
            failure,
            reference,
            budget=budget,
            top_k=top_k,
        )
    except FileNotFoundError as e:
        sys.stderr.write(f"tt diagnose: {e}\n")
        return 2

    if fmt == "json":
        import json as _json

        print(
            _json.dumps(
                {
                    "failure": result.failure_name,
                    "reference": result.reference_name,
                    "n_candidates": result.n_candidates,
                    "n_selected": result.n_selected,
                    "confirmed": [
                        {
                            "id": r.candidate.id,
                            "tool": r.candidate.tool_name,
                            "delta": r.delta,
                            "ci": [r.ci_low, r.ci_high],
                        }
                        for r in result.confirmed
                    ],
                },
                indent=2,
            )
        )
    else:
        print(render(result), end="")
    return 0


def _cmd_import(rest: list[str]) -> int:
    name = None
    src = None
    path = None
    store_root = ".tracetape"
    force = False
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--from" and i + 2 < len(rest):
            src = rest[i + 1]
            path = rest[i + 2]
            i += 3
        elif a == "--store" and i + 1 < len(rest):
            store_root = rest[i + 1]
            i += 2
        elif a == "--force":
            force = True
            i += 1
        elif name is None:
            name = a
            i += 1
        else:
            i += 1
    if not name:
        raise SystemExit("tt import: usage tt import NAME --from atif|jsonl PATH [--store DIR]")
    if not src or not path:
        raise SystemExit("tt import: --from atif|jsonl PATH is required")

    from ..importers import import_atif, import_jsonl

    try:
        if src == "atif":
            events, outcome, duration_ms, provenance = import_atif(path)
        elif src == "jsonl":
            events, outcome, duration_ms, provenance = import_jsonl(path)
        else:
            raise SystemExit(f"tt import: unknown format {src!r} (use atif or jsonl)")
    except (OSError, ValueError) as e:
        sys.stderr.write(f"tt import: {e}\n")
        return 2

    store = JsonlStore(store_root)
    try:
        rd = store.import_run(
            name,
            events=events,
            provenance=provenance,
            outcome=outcome,
            duration_ms=duration_ms,
            force=force,
        )
    except FileExistsError as e:
        sys.stderr.write(f"tt import: {e} (use --force)\n")
        return 2

    n_spans = sum(1 for e in events if e.get("event") == "span.start")
    print(f"imported {n_spans} span(s) -> {rd}")
    print("  (analysis/diff/regression OK; strict replay needs native record)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

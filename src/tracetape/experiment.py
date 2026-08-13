"""Controlled fork experiments (v0.2.1).

``run_experiment`` re-runs a recorded source run as many **control** forks (no
intervention) and **treatment** forks (with an intervention), each from the same
recorded prefix state and each with a FRESH live suffix. It then compares the two
groups: success rates (Δ_success with a bootstrap CI), trajectory distance
(D_control / D_treatment / D_excess), and first-divergence depth.

Both control and treatment re-execute the suffix live -- the control is NOT the
recorded suffix, so sampling/temporal noise is measured rather than conflated
with the intervention effect. Honest framing: this is a same-prefix
control-vs-treatment comparison, not a general causal claim.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .diff import compare, distance
from .fork import boundary_state
from .state import WorkspaceBackend
from .storage import BlobStore, JsonlStore, Run
from .verifier import OutcomeVerifier, VerificationContext, Verifier

_RULE = "\u2500" * 44


@dataclass
class ReplicaResult:
    name: str
    success: bool
    distance: float
    first_divergence: int | None


@dataclass
class ExperimentResult:
    source: str
    at: int
    intervention: dict | None
    n_control: int
    n_treatment: int
    control: list[ReplicaResult] = field(default_factory=list)
    treatment: list[ReplicaResult] = field(default_factory=list)
    delta_success: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    d_control: float = 0.0
    d_treatment: float = 0.0
    d_excess: float = 0.0
    artifact_dir: Path | None = None

    @property
    def control_success(self) -> float:
        return _rate(self.control)

    @property
    def treatment_success(self) -> float:
        return _rate(self.treatment)


def _rate(replicas: list[ReplicaResult]) -> float:
    if not replicas:
        return 0.0
    return sum(1 for r in replicas if r.success) / len(replicas)


def _bootstrap_ci(
    control_succ: list[int], treat_succ: list[int], *, b: int = 2000, alpha: float = 0.05
) -> tuple[float, float]:
    """Bootstrap CI for Δ = p_T - p_C (returns (low, high)). 0 if a group is empty."""
    rng = random.Random(2026)
    if not control_succ or not treat_succ:
        return (0.0, 0.0)
    deltas = []
    for _ in range(b):
        c = statistics.fmean(rng.choice(control_succ) for _ in control_succ)
        t = statistics.fmean(rng.choice(treat_succ) for _ in treat_succ)
        deltas.append(t - c)
    deltas.sort()
    lo = deltas[int(alpha / 2 * b)]
    hi = deltas[int((1 - alpha / 2) * b)]
    return (lo, hi)


def _eval_replica(
    source_run: Run, fork_run: Run, verifier: Verifier, workspace: Path | None
) -> ReplicaResult:
    ctx = VerificationContext(run=fork_run, workspace=workspace)
    success = verifier.evaluate(ctx).passed
    dist = distance(source_run.spans, fork_run.spans)
    report = compare("src", source_run, "rep", fork_run)
    fd = report.first_divergence.step_index + 1 if report.first_divergence is not None else None
    return ReplicaResult(name=fork_run.name, success=success, distance=dist, first_divergence=fd)


def _spawn_replica(
    store: JsonlStore,
    source: str,
    at: int,
    agent_cmd: list[str],
    *,
    fork_name: str,
    intervention_env: dict,
    replica: int,
    store_root: str,
    quiet: bool = True,
) -> tuple[str, Path | None]:
    """Run one fork replica (isolated workspace if the source is stateful). Returns (name, workspace)."""
    del quiet  # output now streams directly to the caller's tty
    source_run = store.load(source)
    boundary = boundary_state(source_run, at)
    env = os.environ.copy()
    env.update(
        TRACETAPE_MODE="fork",
        TRACETAPE_RUN=fork_name,
        TRACETAPE_FORK_SOURCE=source,
        TRACETAPE_FORK_AT=str(at),
        TRACETAPE_REPLICA=str(replica),
        TRACETAPE_STORE_ROOT=store_root,
    )
    env.update(intervention_env)
    # forward the per-replica seed to the *agent subprocess* via env
    env["TRACETAPE_REPLICA"] = str(replica)
    # reset the summary path env so each replica gets its own
    env.pop("TRACETAPE_SUMMARY_FILE", None)
    cwd = None
    ws: Path | None = None
    if boundary is not None:
        blobs = BlobStore(store.run_dir(source) / "blobs")
        ws = Path(tempfile.mkdtemp(prefix="tt_exp_"))
        WorkspaceBackend(ws, blobs).restore(boundary, ws)
        cwd = str(ws)
    fd, summary_path = tempfile.mkstemp(suffix=".json", prefix="tracetape_")
    os.close(fd)
    # Use a per-replica summary file so concurrent/temp paths don't collide.
    env["TRACETAPE_SUMMARY_FILE"] = f"{summary_path}.{fork_name}"
    try:
        subprocess.run(
            agent_cmd,
            env=env,
            cwd=cwd,
        )
    finally:
        for p in (summary_path, env.get("TRACETAPE_SUMMARY_FILE", summary_path)):
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
    return fork_name, ws


def run_experiment(
    store: JsonlStore,
    source: str,
    at: int,
    agent_cmd: list[str],
    *,
    n_control: int = 5,
    n_treatment: int = 5,
    intervention_env: dict | None = None,
    intervention_desc: dict | None = None,
    verifier: Verifier | None = None,
    name: str | None = None,
    store_root: str = ".tracetape",
    keep_workspaces: bool = False,
) -> ExperimentResult:
    del keep_workspaces  # currently not retained (CI diskspace)
    verifier = verifier or OutcomeVerifier()
    intervention_env = intervention_env or {}
    source_run = store.load(source)

    exp_name = name or _next_exp_name(store)
    control_names = [f"{exp_name}_c{i + 1}" for i in range(n_control)]
    treat_names = [f"{exp_name}_t{i + 1}" for i in range(n_treatment)]

    control: list[ReplicaResult] = []
    for i, fn in enumerate(control_names):
        _spawn_replica(
            store,
            source,
            at,
            agent_cmd,
            fork_name=fn,
            intervention_env={},
            replica=i,
            store_root=store_root,
        )
        control.append(_eval_replica(source_run, store.load(fn), verifier, None))

    treatment: list[ReplicaResult] = []
    for i, fn in enumerate(treat_names):
        _spawn_replica(
            store,
            source,
            at,
            agent_cmd,
            fork_name=fn,
            intervention_env=intervention_env,
            replica=i,
            store_root=store_root,
        )
        treatment.append(_eval_replica(source_run, store.load(fn), verifier, None))

    c_succ = [int(r.success) for r in control]
    t_succ = [int(r.success) for r in treatment]
    ci_low, ci_high = _bootstrap_ci(c_succ, t_succ)
    d_control = statistics.fmean(r.distance for r in control) if control else 0.0
    d_treatment = statistics.fmean(r.distance for r in treatment) if treatment else 0.0

    result = ExperimentResult(
        source=source,
        at=at,
        intervention=intervention_desc,
        n_control=n_control,
        n_treatment=n_treatment,
        control=control,
        treatment=treatment,
        delta_success=_rate(treatment) - _rate(control),
        ci_low=ci_low,
        ci_high=ci_high,
        d_control=d_control,
        d_treatment=d_treatment,
        d_excess=d_treatment - d_control,
    )
    result.artifact_dir = _persist(store, exp_name, result, control_names, treat_names)
    return result


def _next_exp_name(store: JsonlStore) -> str:
    base = Path(store.root) / "experiments"
    existing = {p.name for p in base.iterdir()} if base.exists() else set()
    k = 1
    while f"exp_{k:03d}" in existing:
        k += 1
    return f"exp_{k:03d}"


def _persist(
    store: JsonlStore, exp_name: str, result: ExperimentResult, control_names, treat_names
) -> Path:
    d = Path(store.root) / "experiments" / exp_name
    d.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_run": result.source,
        "fork_index": result.at,
        "intervention": result.intervention,
        "control": {"n": result.n_control, "runs": control_names},
        "treatment": {"n": result.n_treatment, "runs": treat_names},
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results = {
        "control_success": result.control_success,
        "treatment_success": result.treatment_success,
        "delta_success": result.delta_success,
        "ci_95": [result.ci_low, result.ci_high],
        "d_control": result.d_control,
        "d_treatment": result.d_treatment,
        "d_excess": result.d_excess,
        "control": [r.__dict__ for r in result.control],
        "treatment": [r.__dict__ for r in result.treatment],
    }
    (d / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return d


def render_text(r: ExperimentResult) -> str:
    interv = (r.intervention or {}).get("type", "none")
    lines = ["TraceTape Experiment", _RULE, ""]
    lines.append(f"source        {r.source}")
    lines.append(f"fork          span #{r.at}")
    lines.append(f"intervention  {interv}")
    lines.append("")
    lines.append("Outcome")
    lines.append(_RULE)
    lines.append(
        f"  control     {r.control_success * 100:5.1f}%   ({sum(x.success for x in r.control)}/{r.n_control})"
    )
    lines.append(
        f"  treatment   {r.treatment_success * 100:5.1f}%   ({sum(x.success for x in r.treatment)}/{r.n_treatment})"
    )
    lines.append(f"  \u0394 success   {r.delta_success * 100:+.1f}%")
    lines.append(f"  95% CI      [{r.ci_low * 100:+.1f}%, {r.ci_high * 100:+.1f}%]")
    lines.append("")
    lines.append("Behavior")
    lines.append(_RULE)
    lines.append(
        f"  trajectory distance   control {r.d_control:.2f}   treatment {r.d_treatment:.2f}"
    )
    lines.append(f"  excess (D_T - D_C)    {r.d_excess:+.2f}")
    lines.append("")
    lines.append("Interpretation")
    lines.append(_RULE)
    if r.d_excess > 0.01 or abs(r.delta_success) > 0.01:
        lines.append("Treatment differs substantially from the observed control distribution.")
    else:
        lines.append("Treatment is within the observed control variability.")
    lines.append("(Same-prefix control/treatment comparison; not a general causal claim.)")
    if r.artifact_dir:
        lines.append("")
        lines.append(f"artifact: {r.artifact_dir / 'results.json'}")
    return "\n".join(lines) + "\n"


__all__ = [
    "ExperimentResult",
    "ReplicaResult",
    "run_experiment",
    "render_text",
]

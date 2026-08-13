"""v0.2.0 correctness hardening: the invariants GPT's review flagged.

Locks down: fork prefix completeness (no silent early-exit), span-id uniqueness
(no collision between copied prefix and live suffix), copy-on-match (mismatch
does not write unconsumed spans), parent-id validity, exact reconstruction, and
version single-source-of-truth.
"""

import pytest

from tracetape import VCR, ReplayMismatch


def _record_steps(store_root, name, k):
    v = VCR(name, mode="record", store_root=store_root, report=False)

    @v.tool
    def step(i):
        return f"step{i}"

    with v.run():
        return [step(i) for i in range(k)]


def test_fork_prefix_early_exit_raises(store_root):
    """A clean block that stops before the fork point is NOT a success."""
    _record_steps(store_root, "src", 5)
    vf = VCR("f", mode="record", store_root=store_root, report=False)

    @vf.tool
    def step(i):
        return "x"

    ctx = vf.fork("src", 4, name="f")  # prefix = 3 spans
    with pytest.raises(ReplayMismatch) as ei:
        with ctx:
            step(0)
            step(1)  # exits before reaching the fork point
    assert ei.value.reason == "fork_prefix_incomplete"


def test_fork_child_span_ids_unique(store_root):
    """Copied prefix ids and live-suffix ids must never collide (regresses B)."""
    _record_steps(store_root, "src", 5)
    vf = VCR("f", mode="record", store_root=store_root, report=False)

    @vf.tool
    def step(i):
        return f"live{i}"

    ctx = vf.fork("src", 4, name="f")  # prefix=3, fork span #3, suffix span #4
    with ctx:
        [step(i) for i in range(5)]

    run = vf.store.load("f")
    ids = [s.id for s in run.spans]
    assert len(ids) == len(set(ids)), f"span id collision: {ids}"


def test_fork_prefix_and_live_reconstruct_exactly(store_root):
    _record_steps(store_root, "src", 5)
    vf = VCR("f", mode="record", store_root=store_root, report=False)

    @vf.tool
    def step(i):
        return f"live{i}"

    ctx = vf.fork("src", 4, name="f")
    with ctx:
        out = [step(i) for i in range(5)]

    run = vf.store.load("f")
    # 3 replayed prefix + fork-point live + suffix live; child trace == executed trace
    assert [s.output for s in run.spans] == ["step0", "step1", "step2", "live3", "live4"]
    assert out == ["step0", "step1", "step2", "live3", "live4"]


def test_fork_parent_ids_resolve(store_root):
    _record_steps(store_root, "src", 5)
    vf = VCR("f", mode="record", store_root=store_root, report=False)

    @vf.tool
    def step(i):
        return f"live{i}"

    ctx = vf.fork("src", 4, name="f")
    with ctx:
        [step(i) for i in range(5)]

    run = vf.store.load("f")
    idset = {s.id for s in run.spans}
    for s in run.spans:
        assert s.parent_id is None or s.parent_id in idset


def test_fork_mismatch_does_not_copy_unconsumed_spans(store_root):
    """Copy-on-match: a prefix mismatch must not leave unreplayed spans behind."""
    _record_steps(store_root, "src", 4)
    vf = VCR("f", mode="record", store_root=store_root, report=False)

    @vf.tool
    def step(i):
        return "x"

    ctx = vf.fork("src", 3, name="f")  # prefix = spans 0,1
    with pytest.raises(ReplayMismatch):
        with ctx:
            step(0)  # matches span 0 -> copied
            step("WRONG")  # span 1 mismatch -> raise before copying

    run = vf.store.load("f")
    assert len(run.spans) == 1  # only span 0; span 1/2 never written
    assert run.spans[0].input == {"i": 0}


def test_version_single_source(store_root):
    """package == runtime == manifest provenance version (regresses D)."""
    from importlib.metadata import version

    import tracetape

    assert version("tracetape") == tracetape.__version__

    v = VCR("v", mode="record", store_root=store_root, report=False)

    @v.tool
    def noop():
        return None

    with v.run():
        noop()

    run = v.store.load("v")
    assert run.manifest["tracetape"]["version"] == tracetape.__version__

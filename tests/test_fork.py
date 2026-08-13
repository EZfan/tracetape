"""v0.2 fork tests: HybridRuntime, interventions, lineage, distance."""

import pytest

from tracetape import VCR, Kind, ModelSwap, ObservationReplace, ReplayMismatch, Span
from tracetape.diff import distance


def _record_source(store_root, name="src"):
    v = VCR(name, mode="record", store_root=store_root, report=False)

    @v.tool
    def search(q):
        return "S:wrong"

    @v.tool
    def read(p):
        return "R:data"

    with v.run():
        return [search("query"), read("path")]


def test_fork_observation_replace_at_middle(store_root):
    _record_source(store_root)

    vf = VCR("fork1", mode="record", store_root=store_root, report=False)

    @vf.tool
    def search(q):
        return "S:SHOULD_NOT_CALL"

    @vf.tool
    def read(p):
        return "R:SHOULD_NOT_CALL"

    ctx = vf.fork(
        "src",
        2,
        intervention=ObservationReplace(output="R:fixed", name="read"),
        name="fork1",
    )
    with ctx:
        result = [search("query"), read("path")]

    # prefix (search) replayed; fork point (read) observation replaced; no live tool ran
    assert result == ["S:wrong", "R:fixed"]

    run = vf.store.load("fork1")
    assert len(run.spans) == 2  # self-contained: copied prefix + fork span
    assert run.spans[0].output == "S:wrong"
    assert run.spans[1].output == "R:fixed"
    assert run.parent_name == "src"
    assert run.lineage["fork_index"] == 2
    assert run.is_fork


def test_fork_no_prefix_live_suffix(store_root):
    _record_source(store_root)

    vf = VCR("fork2", mode="record", store_root=store_root, report=False)

    @vf.tool
    def search(q):
        return "S:SHOULD_NOT_CALL"

    @vf.tool
    def read(p):
        return "R:live"  # suffix runs live

    ctx = vf.fork("src", 1, intervention=ObservationReplace(output="S:fixed"), name="fork2")
    with ctx:
        result = [search("query"), read("path")]

    assert result == ["S:fixed", "R:live"]


def test_fork_prefix_divergence_raises(store_root):
    _record_source(store_root)

    vf = VCR("fork3", mode="record", store_root=store_root, report=False)

    @vf.tool
    def search(q):
        return "x"

    @vf.tool
    def read(p):
        return "y"

    ctx = vf.fork("src", 2, intervention=ObservationReplace(output="R:fixed"), name="fork3")
    with pytest.raises(ReplayMismatch):
        with ctx:
            search("DIFFERENT")  # prefix replay divergence


def test_fork_point_kind_mismatch_raises(store_root):
    _record_source(store_root)

    vf = VCR("fork4", mode="record", store_root=store_root, report=False)

    @vf.tool
    def search(q):
        return "x"

    @vf.tool
    def read(p):
        return "y"

    # fork at span 1 (source[0] = search); call read first instead -> mismatch
    ctx = vf.fork("src", 1, intervention=ObservationReplace(output="x"), name="fork4")
    with pytest.raises(ReplayMismatch) as ei:
        with ctx:
            read("path")
    assert ei.value.reason == "fork_point_mismatch"


def test_fork_without_intervention_is_live_from_fork_point(store_root):
    _record_source(store_root)

    vf = VCR("fork5", mode="record", store_root=store_root, report=False)

    @vf.tool
    def search(q):
        return "S:wrong"

    @vf.tool
    def read(p):
        return "R:live"

    ctx = vf.fork("src", 2, name="fork5")  # no intervention -> read runs live
    with ctx:
        result = [search("query"), read("path")]
    assert result == ["S:wrong", "R:live"]


def test_observation_replace_protocol():
    o = ObservationReplace(output={"hits": []}, name="search")
    sp = Span(id="1", kind=Kind.TOOL, name="search")
    llm = Span(id="2", kind=Kind.LLM, name="x")
    assert o.applies_to(sp, {}) and not o.applies_to(llm, {})
    res = o.apply(sp, {})
    assert res.skip_live and res.output == {"hits": []}


def test_model_swap_protocol():
    m = ModelSwap(model="gpt-mini")
    sp = Span(id="1", kind=Kind.LLM, name="responses.create")
    assert m.applies_to(sp, {"model": "gpt-big", "input": "x"})
    res = m.apply(sp, {"model": "gpt-big", "input": "x"})
    assert res.request["model"] == "gpt-mini"
    assert res.request["input"] == "x"
    assert not res.skip_live


def test_distance_identical_and_divergent():
    a = [Span(id="1", kind=Kind.TOOL, name="x"), Span(id="2", kind=Kind.TOOL, name="y")]
    assert distance(a, list(a)) == 0.0
    b = [Span(id="1", kind=Kind.TOOL, name="x"), Span(id="2", kind=Kind.TOOL, name="z")]
    assert distance(a, b) > 0.0
    assert distance(a, []) == 1.0

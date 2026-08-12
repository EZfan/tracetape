import pytest
from conftest import make_vcr

from tracetape import ReplayMismatch


def test_input_divergence_diagnostic(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def search(query):
        return "r:" + query

    with v.run():
        search("Qwen3")

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def search(query):
        return "x"

    with pytest.raises(ReplayMismatch) as ei:
        with v2.run():
            search("Qwen3-VL")
    assert ei.value.reason == "input_divergence"
    assert "Qwen3" in ei.value.render()


def test_control_flow_divergence(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def search(q):
        return q

    with v.run():
        search("a")

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def different_name(q):
        return q

    with pytest.raises(ReplayMismatch) as ei:
        with v2.run():
            different_name("a")
    assert ei.value.reason == "control_flow"


def test_extra_call_detected(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def f(x):
        return x

    with v.run():
        f(1)

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def f(x):
        return x

    with pytest.raises(ReplayMismatch) as ei:
        with v2.run():
            f(1)
            f(2)
    assert ei.value.reason == "extra_call"


def test_missing_call_detected(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def f(x):
        return x

    with v.run():
        f(1)
        f(2)

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def f(x):
        return x

    with pytest.raises(ReplayMismatch) as ei:
        with v2.run():
            f(1)  # second call omitted
    assert ei.value.reason == "missing_calls"


def test_render_is_human_readable(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def search(query):
        return query

    with v.run():
        search("Qwen3")

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def search(query):
        return query

    try:
        with v2.run():
            search("Qwen3-VL")
    except ReplayMismatch as e:
        text = e.render()
        assert "expected" in text and "input" in text
    else:
        pytest.fail("expected ReplayMismatch")

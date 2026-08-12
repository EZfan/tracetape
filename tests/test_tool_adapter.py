import pytest
from conftest import make_vcr


def test_sync_record_then_replay(store_root):
    calls = []

    v = make_vcr(store_root, "t", "record")

    @v.tool
    def add(a, b):
        calls.append((a, b))
        return a + b

    with v.run():
        assert add(2, 3) == 5
    assert calls == [(2, 3)]

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def add(a, b):
        return -999  # must not be called live

    with v2.run():
        assert add(2, 3) == 5
    assert calls == [(2, 3)]  # no new live call during replay


def test_arg_style_equivalence(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def add(a, b=0):
        return a + b

    with v.run():
        assert add(2, b=3) == 5

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def add(a, b=0):
        return -1

    with v2.run():
        assert add(2, 3) == 5  # positional replay matches keyword record


def test_duplicate_identical_calls(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def who():
        return "OpenAI"

    with v.run():
        assert who() == "OpenAI"
        assert who() == "OpenAI"

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def who():
        return "nope"

    with v2.run():
        assert who() == "OpenAI"
        assert who() == "OpenAI"


def test_tool_error_recorded_and_reraised(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def boom():
        raise ValueError("kaboom")

    with pytest.raises(ValueError):
        with v.run():
            boom()

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    def boom():
        raise RuntimeError("live code must not run in replay")

    with pytest.raises(ValueError, match="kaboom"):
        with v2.run():
            boom()


@pytest.mark.asyncio
async def test_async_tool_record_replay(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    async def fetch(url):
        return "data:" + url

    with v.run():
        assert await fetch("http://x") == "data:http://x"

    v2 = make_vcr(store_root, "t", "replay")

    @v2.tool
    async def fetch(url):
        return "nope"

    with v2.run():
        assert await fetch("http://x") == "data:http://x"


def test_passthrough_outside_run(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def add(a, b):
        return a + b

    # No active run -> live passthrough, no recording.
    assert add(1, 2) == 3
    assert not (store_root / "runs" / "t").exists()


def test_auto_mode_records_then_replays(store_root):
    v = make_vcr(store_root, "t", "auto")

    @v.tool
    def add(a, b):
        return a + b

    with v.run():
        assert add(1, 2) == 3  # cassette absent -> records

    v2 = make_vcr(store_root, "t", "auto")

    @v2.tool
    def add(a, b):
        return -1

    with v2.run():
        assert add(1, 2) == 3  # cassette present -> replays


def test_nested_spans_record_parent_child(store_root):
    v = make_vcr(store_root, "t", "record")

    @v.tool
    def inner(x):
        return x * 2

    @v.tool
    def outer(x):
        return inner(x) + 1

    with v.run():
        assert outer(3) == 7  # inner(3)=6, +1 = 7

    spans = {s.name: s for s in v.store.load("t").spans}
    assert "outer" in spans and "inner" in spans
    assert spans["inner"].parent_id == spans["outer"].id
    assert spans["outer"].parent_id is None

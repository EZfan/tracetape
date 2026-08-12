"""The replay contract: Replay(Record(P, x)) == P(x).

For any fully-instrumented program P (every nondeterministic boundary is a
``@vcr.tool`` / LLM adapter call) whose spans contain no redacted-secret fields,
replaying the cassette reproduces P's behavior exactly -- including which calls
happen, in what order, with what arguments, and what they return or raise.
"""

import random

import pytest

from tracetape import VCR


def _build(store_root, mode):
    v = VCR("inv", mode=mode, store_root=store_root, report=False)

    @v.tool
    def search(q):
        return "S:" + q.upper()

    @v.tool
    def read(path):
        return "R:" + path

    return v, search, read


def _agent(search, read, seed):
    rng = random.Random(seed)
    out = [search(rng.choice(["a", "b", "c"])) for _ in range(rng.randint(1, 4))]
    out.append(read(f"f{seed % 2}"))
    return "-".join(out)


@pytest.mark.parametrize("seed", [1, 7, 42, 99, 2026])
def test_replay_reproduces_record(store_root, seed):
    v_rec, search_rec, read_rec = _build(store_root, "record")
    with v_rec.run():
        expected = _agent(search_rec, read_rec, seed)

    v_rep, search_rep, read_sp = _build(store_root, "replay")

    @v_rep.tool  # noqa: F811 - intentionally shadows to prove no live call
    def search(q):
        raise AssertionError("replay must not call live search")

    @v_rep.tool
    def read(path):
        raise AssertionError("replay must not call live read")

    with v_rep.run():
        actual = _agent(search, read, seed)

    assert actual == expected

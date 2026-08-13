"""v0.4 behavior metric + baseline + regression tests."""

from tracetape import (
    BehavioralContract,
    CountMetric,
    InvariantMetric,
    Kind,
    MinRate,
    OutcomeMetric,
    PrecedenceInvariant,
    Run,
    Span,
)
from tracetape.baseline import create_baseline, regress


def _run(spans, outcome="pass"):
    return Run(name="t", manifest={"outcome": {"status": outcome}}, spans=spans)


def _sp(kind, name, **kw):
    return Span(id=f"s{name}{id(kw)}", kind=Kind(kind), name=name, **kw)


def test_invariant_metric():
    inv = PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read"))
    m = InvariantMetric(inv)
    ok = _run([_sp("tool", "search"), _sp("tool", "read")])
    bad = _run([_sp("tool", "read")])
    assert m.measure(ok) == 1.0
    assert m.measure(bad) == 0.0


def test_count_metric():
    m = CountMetric("search")
    run = _run([_sp("tool", "search"), _sp("tool", "search"), _sp("tool", "read")])
    assert m.measure(run) == 2.0


def test_outcome_metric():
    assert OutcomeMetric().measure(_run([], "pass")) == 1.0
    assert OutcomeMetric().measure(_run([], "fail")) == 0.0


def test_minrate_policy_regression():
    p = MinRate(threshold=0.9, max_drop=0.1)
    r = p.evaluate([1, 1, 1, 0, 1], [0, 0, 1, 0, 0])
    assert r.status == "regression"
    assert r.delta < 0


def test_minrate_policy_stable():
    p = MinRate(threshold=0.5, max_drop=0.3)
    r = p.evaluate([1, 0, 1, 0, 1], [1, 1, 0, 1, 0])
    assert r.status == "stable"


def test_baseline_create_and_regress(store_root):
    from tracetape.storage import JsonlStore

    store = JsonlStore(store_root)
    # create some runs directly
    for i in range(5):
        store.create(f"pass_{i}").finalize(status="completed", outcome="pass", duration_ms=10.0)

    contracts = [
        BehavioralContract(
            id="sbr",
            metric=InvariantMetric(
                PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read"))
            ),
            policy=MinRate(threshold=0.8, max_drop=0.1),
        ),
    ]
    d = create_baseline(store, "stable-v1", [f"pass_{i}" for i in range(5)], contracts)
    assert (d / "metrics.json").exists()

    report = regress(store, "stable-v1", ["pass_0", "pass_1"], contracts)
    assert report.n_baseline == 5
    assert report.n_candidate == 2
    assert len(report.contracts) == 1
    assert report.contracts[0].status == "stable"


def test_key_precedence():
    from tracetape import KeyPrecedenceInvariant

    inv = KeyPrecedenceInvariant("rbw", ("tool", "read_file"), ("tool", "write_file"), key="path")
    ok = _run(
        [
            _sp("tool", "read_file", input={"path": "a.py"}),
            _sp("tool", "write_file", input={"path": "a.py"}),
        ]
    )
    bad = _run(
        [
            _sp("tool", "read_file", input={"path": "a.py"}),
            _sp("tool", "write_file", input={"path": "b.py"}),
        ]
    )
    assert inv.check(ok).passed
    assert not inv.check(bad).passed


def test_max_consecutive():
    from tracetape import MaxConsecutiveInvariant

    inv = MaxConsecutiveInvariant("bounded", "search", 2)
    ok = _run([_sp("tool", "search"), _sp("tool", "read"), _sp("tool", "search")])
    bad = _run([_sp("tool", "search"), _sp("tool", "search"), _sp("tool", "search")])
    assert inv.check(ok).passed
    assert not inv.check(bad).passed

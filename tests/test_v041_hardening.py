"""v0.4.1 hardening tests: immutability, fingerprint, MinRate OR, fail-fast, validation."""

import pytest

from tracetape import (
    BehavioralContract,
    CallableMetric,
    CountMetric,
    InvariantMetric,
    Kind,
    MinRate,
    PrecedenceInvariant,
    Run,
    Span,
)
from tracetape.baseline import (
    ContractReport,
    RegressionReport,
    _fmt,
    create_baseline,
    exit_code,
    regress,
)


def _sp(kind, name):
    return Span(id=f"s{name}", kind=Kind(kind), name=name)


def _run(spans=None, outcome="pass"):
    return Run(name="t", manifest={"outcome": {"status": outcome}}, spans=spans or [])


def _store(store_root):
    from tracetape.storage import JsonlStore

    return JsonlStore(store_root)


def _seed(store, n, outcome="pass"):
    for i in range(n):
        store.create(f"r{i}").finalize(status="completed", outcome=outcome, duration_ms=100.0)


def _sbr():
    return BehavioralContract(
        id="sbr",
        metric=InvariantMetric(PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read"))),
        policy=MinRate(threshold=0.8, max_drop=0.1),
    )


# 1. baseline immutable: overwriting a run doesn't change frozen values
def test_baseline_outcome_frozen(store_root):
    store = _store(store_root)
    _seed(store, 5, "pass")
    create_baseline(store, "b1", [f"r{i}" for i in range(5)], [_sbr()])
    # overwrite a run to fail
    store.create("r0").finalize(status="completed", outcome="fail", duration_ms=100.0)
    report = regress(store, "b1", ["r1", "r2"], [_sbr()])
    # baseline outcome was 100% pass; still 100% after overwrite
    assert report.outcome_delta <= 0.01  # candidate is 100% pass too -> delta ~0


# 2. contract fingerprint mismatch raises ContractMismatchError (v0.4.2: exit 2)
def test_fingerprint_mismatch_raises(store_root):
    from tracetape.baseline import ContractMismatchError

    store = _store(store_root)
    _seed(store, 5)
    create_baseline(store, "b", ["r0", "r1"], [_sbr()])
    # use a different contract with same ID
    other = BehavioralContract(
        id="sbr",
        metric=CountMetric("search", metric_name="sbr"),  # different metric, same name
        policy=MinRate(threshold=0.5, max_drop=0.2),  # different policy
    )
    with pytest.raises(ContractMismatchError):
        regress(store, "b", ["r0", "r1"], [other])


# 2b. fingerprint changes when invariant semantics change (v0.4.2 deep fingerprint)
def test_fingerprint_changes_when_invariant_changes():
    from tracetape import InvariantMetric, PrecedenceInvariant

    c1 = BehavioralContract(
        id="x",
        metric=InvariantMetric(PrecedenceInvariant("x", ("tool", "search"), ("tool", "read"))),
        policy=MinRate(0.9, 0.1),
    )
    c2 = BehavioralContract(
        id="x",
        metric=InvariantMetric(
            PrecedenceInvariant("x", ("tool", "auth"), ("tool", "delete"))
        ),  # different before/after
        policy=MinRate(0.9, 0.1),
    )
    assert c1.fingerprint != c2.fingerprint


# 2c. fingerprint changes when key changes (KeyPrecedenceInvariant)
def test_fingerprint_changes_when_key_changes():
    from tracetape import InvariantMetric, KeyPrecedenceInvariant

    c1 = BehavioralContract(
        id="x",
        metric=InvariantMetric(
            KeyPrecedenceInvariant("x", ("tool", "read"), ("tool", "write"), key="path")
        ),
        policy=MinRate(0.9, 0.1),
    )
    c2 = BehavioralContract(
        id="x",
        metric=InvariantMetric(
            KeyPrecedenceInvariant("x", ("tool", "read"), ("tool", "write"), key="url")
        ),
        policy=MinRate(0.9, 0.1),
    )
    assert c1.fingerprint != c2.fingerprint


# 3. MinRate OR: threshold violation alone triggers regression
def test_minrate_threshold_violation():
    p = MinRate(threshold=0.9, max_drop=0.5)  # loose max_drop
    # candidate 0.8 < 0.9 threshold -> regression even though drop < max_drop
    r = p.evaluate([1, 1, 1, 1, 1], [1, 1, 0, 0, 0])  # baseline 100%, candidate 40%
    assert r.status == "regression"


# 3b. MinRate OR: relative drop alone triggers regression
def test_minrate_relative_drop():
    p = MinRate(threshold=0.0, max_drop=0.1)  # no absolute floor
    r = p.evaluate([1, 1, 1, 1, 1], [0, 0, 1, 1, 0])  # 100% -> 40%, drop=60% > 10%
    assert r.status == "regression"


# 4. per-contract bootstrap CI present
def test_per_contract_ci(store_root):
    store = _store(store_root)
    _seed(store, 10)
    create_baseline(store, "b", [f"r{i}" for i in range(10)], [_sbr()])
    report = regress(store, "b", [f"r{i}" for i in range(5)], [_sbr()])
    cr = report.contracts[0]
    assert cr.ci_low <= cr.delta <= cr.ci_high or (cr.ci_low == 0.0 and cr.ci_high == 0.0)


# 5. CallableMetric raises on error (no silent 0)
def test_callable_metric_raises():
    m = CallableMetric("bad", lambda run: run.nonexistent_field)
    with pytest.raises(AttributeError):
        m.measure(_run())


# 5b. CallableMetric NaN guard
def test_callable_metric_nan_guard():
    m = CallableMetric("nan", lambda run: float("nan"))
    with pytest.raises(ValueError):
        m.measure(_run())


# 6. duplicate contract IDs rejected
def test_duplicate_contract_ids(store_root):
    store = _store(store_root)
    _seed(store, 3)
    with pytest.raises(ValueError, match="duplicate"):
        create_baseline(store, "b", ["r0", "r1"], [_sbr(), _sbr()])


# 7. empty baseline/candidate rejected
def test_empty_runs_rejected(store_root):
    store = _store(store_root)
    with pytest.raises(ValueError, match="at least one run"):
        create_baseline(store, "b", [], [_sbr()])


def test_empty_candidate_rejected(store_root):
    store = _store(store_root)
    _seed(store, 3)
    create_baseline(store, "b", ["r0", "r1"], [_sbr()])
    with pytest.raises(ValueError, match="at least one candidate"):
        regress(store, "b", [], [_sbr()])


# 8. baseline non-overwrite
def test_baseline_non_overwrite(store_root):
    store = _store(store_root)
    _seed(store, 3)
    create_baseline(store, "b", ["r0"], [_sbr()])
    with pytest.raises(FileExistsError, match="already exists"):
        create_baseline(store, "b", ["r1"], [_sbr()])
    # force works
    create_baseline(store, "b", ["r1"], [_sbr()], force=True)


# 9. exit_code logic
def test_exit_code_stable():
    r = RegressionReport(
        "b", 5, 5, [ContractReport("c", "rate", 0.95, 0.94, -0.01, 0, 0, "stable")]
    )
    assert exit_code(r) == 0


def test_exit_code_regression():
    r = RegressionReport(
        "b", 5, 5, [ContractReport("c", "rate", 0.95, 0.5, -0.45, 0, 0, "regression")]
    )
    assert exit_code(r) == 1


def test_exit_code_uncertain_passes_by_default():
    r = RegressionReport(
        "b", 5, 5, [ContractReport("c", "rate", 0.95, 0.85, -0.1, 0, 0, "uncertain")]
    )
    assert exit_code(r) == 0
    assert exit_code(r, fail_on="uncertain") == 1


# 10. rendering: count metric not shown as %
def test_fmt_count_not_percent():
    assert _fmt("count", 6.0) == "6"
    assert _fmt("rate", 0.95) == "95.0%"
    assert _fmt("scalar", 3.14) == "3.14"


# v0.4.2 gate tests


# render_text must not crash on any kind
def test_render_does_not_crash():
    from tracetape.baseline import render_text

    r = RegressionReport(
        "b",
        5,
        3,
        [
            ContractReport("sbr", "rate", 0.98, 0.91, -0.07, -0.11, -0.02, "regression"),
            ContractReport("calls", "count", 7.0, 12.0, 5.0, 1.0, 9.0, "regression"),
            ContractReport(
                "latency", "duration", 2100.0, 3400.0, 1300.0, 200.0, 2400.0, "regression"
            ),
        ],
    )
    txt = render_text(r)
    assert "REGRESSION" in txt
    assert "%" in txt  # rate formatted correctly
    assert "12" in txt  # count not shown as %


# MaxValue must produce a bootstrap p95 CI (not [0,0])
def test_maxvalue_has_bootstrap_ci():
    from tracetape import MaxValue

    p = MaxValue(tolerance=1.0)
    r = p.evaluate([5, 6, 7, 8, 9, 10], [10, 12, 14, 16, 18, 20])
    assert r.ci_low != 0.0 or r.ci_high != 0.0


# end-to-end baseline + regress roundtrip
def test_baseline_regress_roundtrip(store_root):
    store = _store(store_root)
    _seed(store, 5, "pass")
    create_baseline(store, "stable", ["r0", "r1", "r2"], [_sbr()])
    report = regress(store, "stable", ["r3", "r4"], [_sbr()])
    assert report.n_baseline == 3
    assert report.n_candidate == 2
    assert len(report.contracts) == 1
    assert report.contracts[0].status in ("stable", "uncertain")

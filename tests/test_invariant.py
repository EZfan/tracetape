"""v0.3 behavioral invariant tests."""

from tracetape import (
    ForbiddenInvariant,
    Kind,
    MaxCallsInvariant,
    PrecedenceInvariant,
    PredicateInvariant,
    Run,
    Span,
    check_all,
)


def _run(spans):
    return Run(name="t", manifest={"outcome": {"status": "pass"}}, spans=spans)


def _sp(kind, name):
    return Span(id=f"s{name}", kind=Kind(kind), name=name)


def test_precedence_ok():
    run = _run([_sp("tool", "search"), _sp("tool", "read_file")])
    inv = PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read_file"))
    assert inv.check(run).passed


def test_precedence_violated():
    run = _run([_sp("tool", "read_file")])
    inv = PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read_file"))
    r = inv.check(run)
    assert not r.passed
    assert "search" in r.detail


def test_forbidden_ok():
    run = _run([_sp("tool", "search")])
    inv = ForbiddenInvariant("no_rm", ("tool", "rm_rf"))
    assert inv.check(run).passed


def test_forbidden_violated():
    run = _run([_sp("tool", "rm_rf")])
    inv = ForbiddenInvariant("no_rm", ("tool", "rm_rf"))
    assert not inv.check(run).passed


def test_max_calls_ok():
    run = _run([_sp("tool", "search"), _sp("tool", "search")])
    inv = MaxCallsInvariant("max3", "search", 3)
    assert inv.check(run).passed


def test_max_calls_violated():
    run = _run([_sp("tool", "search")] * 5)
    inv = MaxCallsInvariant("max3", "search", 3)
    r = inv.check(run)
    assert not r.passed and "5" in r.detail


def test_predicate():
    run = _run([_sp("llm", "responses.create"), _sp("tool", "search")])
    inv = PredicateInvariant("has_llm", lambda r: any(s.kind == Kind.LLM for s in r.spans))
    assert inv.check(run).passed


def test_check_all_mixed():
    run = _run([_sp("tool", "read_file")])
    invs = [
        PrecedenceInvariant("sbr", ("tool", "search"), ("tool", "read_file")),
        ForbiddenInvariant("no_rm", ("tool", "rm_rf")),
    ]
    results = check_all(run, invs)
    assert results[0].passed is False
    assert results[1].passed is True

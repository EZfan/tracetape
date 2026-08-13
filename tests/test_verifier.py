"""Verifier tests (deterministic, no LLM judge)."""

import sys

from tracetape import Kind, Run, Span
from tracetape.verifier import CommandVerifier, OutcomeVerifier, PredicateVerifier


def _run(outcome: str) -> Run:
    return Run(name="x", manifest={"outcome": {"status": outcome}}, spans=[])


def test_outcome_verifier():
    assert OutcomeVerifier().evaluate(_run("pass")).passed is True
    assert OutcomeVerifier().evaluate(_run("fail")).passed is False


def test_command_verifier_exit_code():
    ok = CommandVerifier(command=[sys.executable, "-c", "import sys; sys.exit(0)"])
    bad = CommandVerifier(command=[sys.executable, "-c", "import sys; sys.exit(2)"])
    assert ok.evaluate(_run("pass")).passed is True
    assert bad.evaluate(_run("pass")).passed is False


def test_command_verifier_missing_command_is_safe():
    r = CommandVerifier(command=["this-command-does-not-exist-xyz"]).evaluate(_run("pass"))
    assert r.passed is False
    assert "failed" in r.detail


def test_predicate_verifier():
    has_spans = PredicateVerifier(check=lambda run: len(run.spans) > 0)
    empty = Run(name="x", manifest={"outcome": {"status": "pass"}}, spans=[])
    full = Run(
        name="y",
        manifest={"outcome": {"status": "pass"}},
        spans=[Span(id="1", kind=Kind.TOOL, name="x")],
    )
    assert has_spans.evaluate(empty).passed is False
    assert has_spans.evaluate(full).passed is True

"""Verifier tests (deterministic, no LLM judge)."""

import sys

from tracetape import Kind, Run, Span
from tracetape.verifier import (
    CommandVerifier,
    OutcomeVerifier,
    PredicateVerifier,
    VerificationContext,
)


def _ctx(outcome: str, spans=None) -> VerificationContext:
    return VerificationContext(
        run=Run(name="x", manifest={"outcome": {"status": outcome}}, spans=spans or [])
    )


def test_outcome_verifier():
    assert OutcomeVerifier().evaluate(_ctx("pass")).passed is True
    assert OutcomeVerifier().evaluate(_ctx("fail")).passed is False


def test_command_verifier_exit_code():
    ok = CommandVerifier(command=[sys.executable, "-c", "import sys; sys.exit(0)"])
    bad = CommandVerifier(command=[sys.executable, "-c", "import sys; sys.exit(2)"])
    assert ok.evaluate(_ctx("pass")).passed is True
    assert bad.evaluate(_ctx("pass")).passed is False


def test_command_verifier_missing_command_is_safe():
    r = CommandVerifier(command=["this-command-does-not-exist-xyz"]).evaluate(_ctx("pass"))
    assert r.passed is False
    assert "failed" in r.detail


def test_predicate_verifier():
    has_spans = PredicateVerifier(check=lambda ctx: len(ctx.run.spans) > 0)
    full = _ctx("pass", spans=[Span(id="1", kind=Kind.TOOL, name="x")])
    assert has_spans.evaluate(_ctx("pass")).passed is False
    assert has_spans.evaluate(full).passed is True

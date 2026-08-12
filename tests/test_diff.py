"""Unit tests for the diff engine (LCS alignment + divergence classification)."""

from tracetape.diff.align import Op, align
from tracetape.diff.classify import (
    CONTROL_FLOW,
    DECISION_DIVERGENCE,
    ERROR_DIVERGENCE,
    INPUT_DIVERGENCE,
    OBSERVATION_DIVERGENCE,
    classify,
    perf_drift,
)
from tracetape.schema import Kind, Span

_counter = [0]


def _sp(kind: str, name: str, **kw) -> Span:
    _counter[0] += 1
    return Span(id=f"s{_counter[0]}", kind=Kind(kind), name=name, **kw)


# ---------- alignment ----------


def test_identical_sequences_all_match():
    a = [_sp("tool", "x"), _sp("llm", "m")]
    steps = align(a, [_sp("tool", "x"), _sp("llm", "m")])
    assert [s.op for s in steps] == [Op.MATCH, Op.MATCH]


def test_insert_in_b():
    steps = align([_sp("tool", "x")], [_sp("tool", "x"), _sp("tool", "y")])
    assert [s.op for s in steps] == [Op.MATCH, Op.INSERT]


def test_delete_from_a():
    steps = align([_sp("tool", "x"), _sp("tool", "y")], [_sp("tool", "x")])
    assert [s.op for s in steps] == [Op.MATCH, Op.DELETE]


def test_doc_example_unequal_lengths():
    # A: L S L R L ; B: L S L S R L
    a = [_sp("llm", "m"), _sp("tool", "S"), _sp("llm", "m"), _sp("tool", "R"), _sp("llm", "m")]
    b = [
        _sp("llm", "m"),
        _sp("tool", "S"),
        _sp("llm", "m"),
        _sp("tool", "S"),
        _sp("tool", "R"),
        _sp("llm", "m"),
    ]
    ops = [s.op for s in align(a, b)]
    assert ops.count(Op.MATCH) == 5
    assert ops.count(Op.INSERT) == 1  # the extra B 'S'


def test_alignment_is_deterministic():
    a = [_sp("tool", "x"), _sp("tool", "y")]
    b = [_sp("tool", "y"), _sp("tool", "x")]

    def key():
        return [
            (s.op, (s.a.name if s.a else None), (s.b.name if s.b else None)) for s in align(a, b)
        ]

    assert key() == key()


def test_reordered_same_multiset_aligns_less():
    # Reordering reduces the LCS: [x,y] vs [y,x] share only a 1-length
    # subsequence -- reordering is itself a behavioral divergence.
    a = [_sp("tool", "x"), _sp("tool", "y")]
    b = [_sp("tool", "y"), _sp("tool", "x")]
    ops = [s.op for s in align(a, b)]
    assert ops.count(Op.MATCH) == 1
    assert ops.count(Op.INSERT) == 1
    assert ops.count(Op.DELETE) == 1


# ---------- classification ----------


def test_input_divergence_path():
    a = [_sp("tool", "read", input={"path": "a.py"}, output="x")]
    b = [_sp("tool", "read", input={"path": "b.py"}, output="x")]
    divs = classify(align(a, b))
    assert len(divs) == 1 and divs[0].kind == INPUT_DIVERGENCE
    assert divs[0].deltas[0].path == "input.path"


def test_observation_divergence():
    a = [_sp("tool", "read", input={"path": "a"}, output="o1")]
    b = [_sp("tool", "read", input={"path": "a"}, output="o2")]
    assert classify(align(a, b))[0].kind == OBSERVATION_DIVERGENCE


def test_decision_divergence_for_llm():
    a = [_sp("llm", "responses.create", input={"m": 1}, output={"choice": "A"})]
    b = [_sp("llm", "responses.create", input={"m": 1}, output={"choice": "B"})]
    assert classify(align(a, b))[0].kind == DECISION_DIVERGENCE


def test_error_divergence():
    a = [_sp("tool", "x", input={}, error=None)]
    b = [_sp("tool", "x", input={}, error={"type": "builtins.ValueError", "message": "e"})]
    assert classify(align(a, b))[0].kind == ERROR_DIVERGENCE


def test_control_flow_on_insert():
    a = [_sp("tool", "x", input={})]
    b = [_sp("tool", "x", input={}), _sp("tool", "y", input={})]
    assert any(d.kind == CONTROL_FLOW for d in classify(align(a, b)))


def test_first_divergence_is_earliest_position():
    a = [_sp("tool", "x", input={"p": 1}), _sp("tool", "y", input={"p": 1})]
    b = [_sp("tool", "x", input={"p": 2}), _sp("tool", "y", input={"p": 2})]
    divs = classify(align(a, b))
    assert divs[0].step_index == 0


def test_clean_when_identical():
    a = [_sp("tool", "x", input={"p": 1}, output="o")]
    assert classify(align(a, [_sp("tool", "x", input={"p": 1}, output="o")])) == []


def test_perf_drift_reported_separately():
    a = [_sp("llm", "m", input={}, output={}, duration_ms=100.0)]
    b = [_sp("llm", "m", input={}, output={}, duration_ms=500.0)]
    steps = align(a, b)
    assert classify(steps) == []  # behaviorally identical
    assert perf_drift(steps)  # but timing drifted

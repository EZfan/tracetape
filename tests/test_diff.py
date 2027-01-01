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


def _search(query: str, output: str = "ok") -> Span:
    return _sp("tool", "search", input={"query": query}, output=output)


def _align_inputs(steps):
    return [
        (
            s.op,
            s.a.input if s.a else None,
            s.b.input if s.b else None,
        )
        for s in steps
    ]


def test_lcs_tiebreak_trailing_append_packetbae():
    """@packetbae: append must not surface as INSERT at step 0 with spurious input diffs."""
    a = [_search("A"), _search("B")]
    b = [_search("A"), _search("B"), _search("C")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.MATCH, Op.INSERT]
    assert _align_inputs(steps) == [
        (Op.MATCH, {"query": "A"}, {"query": "A"}),
        (Op.MATCH, {"query": "B"}, {"query": "B"}),
        (Op.INSERT, None, {"query": "C"}),
    ]
    divs = classify(steps)
    assert len(divs) == 1
    assert divs[0].kind == CONTROL_FLOW
    assert divs[0].step_index == 2
    assert divs[0].b is not None and divs[0].b.input == {"query": "C"}


def test_lcs_tiebreak_prepend():
    a = [_search("A"), _search("B")]
    b = [_search("X"), _search("A"), _search("B")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.INSERT, Op.MATCH, Op.MATCH]
    assert steps[0].b is not None and steps[0].b.input == {"query": "X"}


def test_lcs_tiebreak_middle_insert():
    a = [_search("A"), _search("B")]
    b = [_search("A"), _search("X"), _search("B")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.INSERT, Op.MATCH]
    assert steps[1].b is not None and steps[1].b.input == {"query": "X"}


def test_lcs_tiebreak_trailing_delete():
    a = [_search("A"), _search("B"), _search("C")]
    b = [_search("A"), _search("B")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.MATCH, Op.DELETE]
    assert steps[2].a is not None and steps[2].a.input == {"query": "C"}


def test_lcs_tiebreak_leading_delete():
    a = [_search("X"), _search("A"), _search("B")]
    b = [_search("A"), _search("B")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.DELETE, Op.MATCH, Op.MATCH]
    assert steps[0].a is not None and steps[0].a.input == {"query": "X"}


def test_lcs_tiebreak_middle_delete():
    a = [_search("A"), _search("X"), _search("B")]
    b = [_search("A"), _search("B")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.DELETE, Op.MATCH]
    assert steps[1].a is not None and steps[1].a.input == {"query": "X"}


def test_lcs_tiebreak_modified_arg_still_matches_token():
    a = [_search("A"), _search("B")]
    b = [_search("A"), _search("B'")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.MATCH]
    divs = classify(steps)
    assert len(divs) == 1
    assert divs[0].kind == INPUT_DIVERGENCE
    assert divs[0].step_index == 1


def test_lcs_tiebreak_repeated_identical_trailing_append():
    a = [_search("A"), _search("A")]
    b = [_search("A"), _search("A"), _search("A")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.MATCH, Op.INSERT]
    assert classify(steps)[0].step_index == 2


def test_lcs_tiebreak_same_input_different_output_trailing_append():
    a = [_search("A", "out1"), _search("A", "out2")]
    b = [_search("A", "out1"), _search("A", "out2"), _search("A", "out3")]
    steps = align(a, b)
    assert [s.op for s in steps] == [Op.MATCH, Op.MATCH, Op.INSERT]
    assert steps[0].a.output == "out1" and steps[0].b.output == "out1"
    assert steps[1].a.output == "out2" and steps[1].b.output == "out2"
    assert steps[2].b is not None and steps[2].b.output == "out3"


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

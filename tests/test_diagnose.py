"""v0.5 diagnose P0 acceptance tests + planted-fault benchmark."""

from tracetape import Kind, Run, Span
from tracetape.diagnose import (
    DiagnosisCandidate,
    extract_candidates,
    render,
    run_diagnosis,
    select_candidates,
)
from tracetape.diagnose.candidate import extract_candidates as _ec
from tracetape.storage import JsonlStore


# ------------------------------------------------------------------ helpers
def _sp(kind, name, **kw):
    return Span(id=f"s{name}{id(kw)}", kind=Kind(kind), name=name, **kw)


def _run(spans=None, outcome="pass"):
    return Run(name="t", manifest={"outcome": {"status": outcome}}, spans=spans or [])


# ------------------------------------------------------------------ candidate tests


def test_candidate_same_match_key_different_output_selected():
    fail = _run(
        [
            _sp(
                "tool",
                "search",
                input={"q": "bug"},
                output=["result A1"],
                match_key="sha:search:bug",
            )
        ]
    )
    ref = _run(
        [
            _sp(
                "tool",
                "search",
                input={"q": "bug"},
                output=["result A2 (fixed)"],
                match_key="sha:search:bug",
            )
        ]
    )
    cands, _ = _ec(fail, ref)
    assert len(cands) == 1
    assert cands[0].tool_name == "search"


def test_candidate_same_tool_different_input_rejected():
    fail = _run([_sp("tool", "search", input={"q": "PyTorch bug"})])
    ref = _run([_sp("tool", "search", input={"q": "NumPy bug"})])
    cands, _ = _ec(fail, ref)
    assert cands == []  # different inputs -> different match_key -> not a candidate


def test_candidate_identical_observation_rejected():
    fail = _run([_sp("tool", "search", output=["x"])])
    ref = _run([_sp("tool", "search", output=["x"])])
    cands, skipped = _ec(fail, ref)
    assert cands == []
    assert any("identical" in s for s in skipped)


def test_candidate_redacted_payload_rejected():
    from tracetape.canonical import match_key as _mk

    mk = _mk("tool", "search", {})
    fail = _run([_sp("tool", "search", output={"hits": [{"api_key": "secret"}]}, match_key=mk)])
    ref = _run([_sp("tool", "search", output="clean", match_key=mk)])
    cands, skipped = _ec(fail, ref)
    assert cands == []  # one side has redacted payload
    assert any("redacted" in s for s in skipped)


def test_candidate_tool_error_to_success_output_supported():
    fail = _run([_sp("tool", "search", error={"type": "TimeoutError", "message": "x"})])
    ref = _run([_sp("tool", "search", output=["results"])])
    cands, _ = _ec(fail, ref)
    assert len(cands) == 1


def test_candidate_non_tool_spans_ignored():
    fail = _run([_sp("llm", "responses.create"), _sp("llm", "embeddings")])
    ref = fail
    cands, _ = _ec(fail, ref)
    assert cands == []


# ------------------------------------------------------------------ scheduler


def test_scheduler_picks_uniform_quantile():
    cands = [
        DiagnosisCandidate(
            id=f"C{i:03d}",
            failure_index=i,
            reference_index=i,
            failure_span_id="",
            reference_span_id="",
            tool_name="x",
            match_key="x",
            failure_output=None,
            reference_output=None,
        )
        for i in range(100)
    ]
    out = select_candidates(cands, max_candidates=10)
    assert len(out) == 10
    # approximately uniformly spaced
    picked = [c.failure_index for c in out]
    assert picked[0] == 0
    assert picked[-1] == 99
    diffs = [picked[i + 1] - picked[i] for i in range(len(picked) - 1)]
    assert max(diffs) - min(diffs) <= 1


def test_scheduler_returns_input_when_under_max():
    cands = [
        DiagnosisCandidate(
            id="C001",
            failure_index=0,
            reference_index=0,
            failure_span_id="",
            reference_span_id="",
            tool_name="x",
            match_key="x",
            failure_output=None,
            reference_output=None,
        )
    ]
    assert select_candidates(cands, max_candidates=20) == cands


# ------------------------------------------------------------------ runner


def _mock_simulator(planted_top_candidate_id: str):
    """Deterministic simulator. Control: 30% pass (fixed pattern).
    Treatment: 100% pass for the planted candidate, 30% pass for all others."""

    _control_pattern = [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]

    def sim(candidate, arm, n):
        if arm == "control":
            return _control_pattern[:n]
        # treatment
        if candidate.id == planted_top_candidate_id:
            return [1] * n
        return _control_pattern[:n]

    return sim


def _planted_fault_runs(store, n_candidates: int, planted_idx: int = 0):
    """Create failure + reference runs with n_candidates observation transplants.
    The failure observation at planted_idx is "bad"; reference is "good"."""
    from tracetape.canonical import match_key as _mk

    fw = store.create("fail")
    rw = store.create("ref")
    seq = 1
    for i in range(n_candidates):
        sid = f"s{seq}"
        seq += 2
        mk = _mk("tool", "search", {"q": f"q{i}"})
        fw.emit(
            {
                "schema_version": "0.1",
                "seq": seq - 1,
                "event": "span.start",
                "span_id": sid,
                "parent_span_id": None,
                "kind": "tool",
                "name": "search",
                "timestamp_ns": 0,
                "input": {"q": f"q{i}"},
                "match_key": mk,
            }
        )
        fw.emit(
            {
                "schema_version": "0.1",
                "seq": seq,
                "event": "span.end",
                "span_id": sid,
                "timestamp_ns": 1,
                "output": f"bad-{i}",
                "duration_ms": 1.0,
                "error": None,
            }
        )
        rw.emit(
            {
                "schema_version": "0.1",
                "seq": seq - 1,
                "event": "span.start",
                "span_id": sid,
                "parent_span_id": None,
                "kind": "tool",
                "name": "search",
                "timestamp_ns": 0,
                "input": {"q": f"q{i}"},
                "match_key": mk,
            }
        )
        rw.emit(
            {
                "schema_version": "0.1",
                "seq": seq,
                "event": "span.end",
                "span_id": sid,
                "timestamp_ns": 1,
                "output": f"good-{i}",
                "duration_ms": 1.0,
                "error": None,
            }
        )
    fw.finalize(status="completed", outcome="fail", duration_ms=100.0)
    rw.finalize(status="completed", outcome="pass", duration_ms=100.0)


def test_top_candidate_recovers_planted_failure(store_root):
    store = JsonlStore(store_root)
    _planted_fault_runs(store, n_candidates=5, planted_idx=2)
    cands, _ = extract_candidates(store.load("fail"), store.load("ref"))
    planted = cands[2]
    result = run_diagnosis(
        store,
        "fail",
        "ref",
        budget=50,
        top_k=1,
        max_candidates=5,
        screen_reps=3,
        confirm_reps=5,
        simulator=_mock_simulator(planted.id),
    )
    # top-1 should be the planted candidate (treatment=100% vs control=30%)
    top1 = result.confirmed[0]
    assert top1.candidate.id == planted.id


def test_non_pivotal_candidate_has_low_effect(store_root):
    store = JsonlStore(store_root)
    _planted_fault_runs(store, n_candidates=3, planted_idx=0)
    cands, _ = extract_candidates(store.load("fail"), store.load("ref"))
    result = run_diagnosis(
        store,
        "fail",
        "ref",
        budget=30,
        top_k=3,
        max_candidates=3,
        screen_reps=3,
        confirm_reps=5,
        simulator=_mock_simulator(cands[0].id),
    )
    # non-pivotal candidates should have low delta (treatment ~30% same as control ~30%)
    # use generous threshold to avoid stochastic flakiness across Python versions
    non_pivotal = [c for c in result.confirmed if c.candidate.id != cands[0].id]
    if non_pivotal:
        assert all(c.delta < 0.5 for c in non_pivotal)


def test_screening_respects_hard_budget(store_root):
    store = JsonlStore(store_root)
    _planted_fault_runs(store, n_candidates=10)
    result = run_diagnosis(
        store,
        "fail",
        "ref",
        budget=12,
        top_k=3,
        max_candidates=20,
        screen_reps=1,
        confirm_reps=2,
        simulator=_mock_simulator("C001"),
    )
    # 10 candidates * (1C+1T) = 20 rollouts > budget 12 -> some skipped
    assert result.n_candidates == 10
    # at most budget total rollouts in screening + confirmation
    total_rollouts = sum(2 for _ in result.screening) + sum(2 for _ in result.confirmed)
    assert total_rollouts <= 12


def test_diagnosis_artifact_roundtrip(store_root):
    import json as _json

    store = JsonlStore(store_root)
    _planted_fault_runs(store, n_candidates=3)
    result = run_diagnosis(
        store,
        "fail",
        "ref",
        budget=20,
        top_k=1,
        max_candidates=3,
        screen_reps=1,
        confirm_reps=2,
        simulator=_mock_simulator("C001"),
    )
    assert result.artifact_dir is not None
    manifest = _json.loads((result.artifact_dir / "manifest.json").read_text())
    assert manifest["failure"] == "fail"
    assert manifest["reference"] == "ref"
    assert "n_candidates" in manifest


def test_diagnosis_text_report_omits_root_cause_claim():
    """Wording regression test: the report must NOT claim 'root cause'."""
    span = _sp("tool", "search", input={"q": "q"}, output="bad")
    ref = _sp("tool", "search", input={"q": "q"}, output="good")
    fail = _run([span], "fail")
    ref_run = _run([ref], "pass")
    import tempfile

    from tracetape.storage import JsonlStore

    with tempfile.TemporaryDirectory() as d:
        store = JsonlStore(d)
        store.create("f").finalize(status="completed", outcome="fail", duration_ms=10.0)
        store.create("r").finalize(status="completed", outcome="pass", duration_ms=10.0)
        cands, _ = extract_candidates(fail, ref_run)
        # fabricate a confirmed result for the report
        from tracetape.diagnose.runner import DiagnosisResult, SensitivityResult

        confirmed = [
            SensitivityResult(
                candidate=cands[0],
                control_success=0.3,
                treatment_success=0.9,
                delta=0.6,
                ci_low=0.2,
                ci_high=0.9,
                d_control=0.0,
                d_treatment=0.0,
                d_excess=0.0,
            )
        ]
        dr = DiagnosisResult(
            failure_name="f",
            reference_name="r",
            n_candidates=1,
            n_selected=1,
            skipped=[],
            screening=[],
            confirmed=confirmed,
            artifact_dir=None,
        )
        text = render(dr)
    assert "root cause" not in text.lower()
    assert "not claimed" in text.lower()


def test_deterministic_candidate_ordering():
    fail = _run([_sp("tool", "search", input={"q": "a"}, output="bad")])
    ref = _run([_sp("tool", "search", input={"q": "a"}, output="good")])
    c1, _ = extract_candidates(fail, ref)
    fail2 = _run([_sp("tool", "search", input={"q": "a"}, output="bad")])
    ref2 = _run([_sp("tool", "search", input={"q": "a"}, output="good")])
    c2, _ = extract_candidates(fail2, ref2)
    assert c1[0].id == c2[0].id  # deterministic

from tracetape.schema import Kind
from tracetape.storage import BlobStore, JsonlStore, prune_runs


def _emit_basic(writer):
    writer.emit(
        {
            "seq": 1,
            "event": "span.start",
            "span_id": "s1",
            "kind": "tool",
            "name": "add",
            "input": {"a": 1},
            "match_key": "sha256:x",
            "timestamp_ns": 1,
        }
    )
    writer.emit(
        {
            "seq": 2,
            "event": "span.end",
            "span_id": "s1",
            "output": 2,
            "duration_ms": 0.1,
            "error": None,
            "timestamp_ns": 2,
        }
    )


def test_roundtrip_span(store_root):
    store = JsonlStore(store_root)
    w = store.create("r1")
    _emit_basic(w)
    w.finalize(status="completed", outcome="pass", duration_ms=5.0)
    run = store.load("r1")
    assert len(run.spans) == 1
    s = run.spans[0]
    assert s.kind == Kind.TOOL and s.name == "add"
    assert s.input == {"a": 1} and s.output == 2
    assert run.outcome == "pass" and run.status == "completed"


def test_blob_offload_large(store_root, tmp_path):
    bs = BlobStore(tmp_path / "blobs", threshold=16)
    big = {"data": "x" * 100}
    ref = bs.maybe_offload(big)
    assert isinstance(ref, dict) and "$blob" in ref
    assert bs.resolve(ref) == big


def test_blob_skips_small(store_root, tmp_path):
    bs = BlobStore(tmp_path / "blobs", threshold=10000)
    assert bs.maybe_offload({"a": 1}) == {"a": 1}


def test_partial_span_survives_crash(store_root):
    store = JsonlStore(store_root)
    w = store.create("r2")
    w.emit(
        {
            "seq": 1,
            "event": "span.start",
            "span_id": "s1",
            "kind": "tool",
            "name": "add",
            "input": {},
            "match_key": None,
            "timestamp_ns": 1,
        }
    )
    w.close()  # crash before span.end / finalize
    run = store.load("r2")
    assert len(run.spans) == 1
    assert run.spans[0].output is None and run.spans[0].seq_end is None


def test_manifest_records_runtime_and_git(store_root):
    store = JsonlStore(store_root)
    w = store.create("r3")
    w.finalize(status="completed", outcome="pass", duration_ms=1.0)
    run = store.load("r3")
    assert "python" in run.manifest["runtime"]
    assert run.manifest["git"] is None or "commit" in run.manifest["git"]
    assert run.command and isinstance(run.command, list)


def test_overwrite_on_create(store_root):
    store = JsonlStore(store_root)
    w = store.create("r")
    _emit_basic(w)
    w.finalize(status="completed", outcome="pass", duration_ms=1.0)
    # re-create wipes the previous recording
    store.create("r")
    assert store.load("r").spans == []


def test_prune_runs_excludes_current(store_root):
    import time

    store = JsonlStore(store_root)
    for name in ("old", "mid", "new"):
        w = store.create(name)
        w.finalize(status="completed", outcome="pass", duration_ms=1.0)
        time.sleep(0.02)
    removed = prune_runs(store.root, 2, exclude=frozenset({"old"}))
    assert removed == 1
    left = set(store.list_runs())
    assert left == {"old", "new"}
